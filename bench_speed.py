"""Comprehensive MatAnyone-E speed, VRAM, and matte quality (MAD/PSNR) benchmark on RTX PRO 6000 Blackwell."""

from __future__ import annotations

import copy
import gc
import json
import math
import queue
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image

from hydra.core.global_hydra import GlobalHydra
from matanyone_e.inference.inference_core import InferenceCore
from matanyone_e.utils.get_default_model import get_matanyone_e_model
from matanyone_e.utils.inference_utils import gen_dilate, gen_erosion

ROOT = Path(__file__).resolve().parent
VIDEO_PATH = ROOT / "inputs" / "video" / "test-sample2.mp4"
MASK_PATH = ROOT / "inputs" / "mask" / "test-sample2.png"
CKPT_PATH = ROOT / "pretrained_models" / "matanyone_e.pth"
DEVICE = torch.device("cuda:0")

COMPILED_MODULES = [
    "pixel_encoder", "mask_decoder", "mask_encoder",
    "pix_feat_proj", "key_proj", "object_transformer", "object_summarizer",
    "pixel_fuser", "temp_sparity",
]

_ORIG_INTERPOLATE = F.interpolate


def _interpolate_area_as_avgpool(
    input, size=None, scale_factor=None, mode="nearest",
    align_corners=None, recompute_scale_factor=None, antialias=False,
):
    if mode == "area" and input.dim() == 4 and not recompute_scale_factor:
        H, W = input.shape[-2:]
        if size is not None and scale_factor is None:
            h, w = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
        elif scale_factor is not None and size is None:
            sh, sw = (scale_factor, scale_factor) if isinstance(scale_factor, (int, float)) else scale_factor
            h, w = int(H * sh), int(W * sw)
        else:
            h = w = 0
        if 0 < h <= H and 0 < w <= W and (H > h or W > w):
            if H % h == 0 and W % w == 0:
                return F.avg_pool2d(input, kernel_size=(H // h, W // w))
            x = F.adaptive_avg_pool2d(input, (H, w)) if W != w else input
            return F.adaptive_avg_pool2d(x, (h, w)) if H != h else x
    return _ORIG_INTERPOLATE(
        input, size=size, scale_factor=scale_factor, mode=mode,
        align_corners=align_corners, recompute_scale_factor=recompute_scale_factor, antialias=antialias,
    )


def apply_compile(model, mode: str = "default"):
    F.interpolate = _interpolate_area_as_avgpool
    for name in COMPILED_MODULES:
        setattr(model, name, torch.compile(getattr(model, name), mode=mode, dynamic=False))
    return model


def _open_nvenc(out_path: Path, w: int, h: int, fps: float) -> subprocess.Popen:
    cmd = [
        get_ffmpeg_exe(), "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "pipe:0",
        "-an", "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _compute_mad_psnr(sample_alphas: dict[int, np.ndarray], ref_alphas: dict[int, np.ndarray]) -> tuple[float, float]:
    mads, psnrs = [], []
    for idx, ref in ref_alphas.items():
        cur = sample_alphas[idx]
        if cur.shape != ref.shape:
            cur = cv2.resize(cur, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_LINEAR)
        diff = np.abs(cur.astype(np.float32) - ref.astype(np.float32)) / 255.0
        mads.append(float(diff.mean() * 1000.0))  # standard video matting MAD x10^3
        mse = float(np.mean((cur.astype(np.float32) - ref.astype(np.float32)) ** 2))
        psnrs.append(99.0 if mse < 1e-10 else 10.0 * math.log10((255.0 ** 2) / mse))
    return round(float(np.mean(mads)), 2), round(float(np.mean(psnrs)), 2)


@torch.inference_mode()
def run_config(
    label: str,
    *,
    compile_mode: str | None = None,
    dtype: torch.dtype = torch.float16,
    channels_last: bool = False,
    n_warmup: int = 10,
    mem_every: int = 5,
    top_k: int = 30,
    smp_tau: float = 0.15,
    smp_rho: float = 0.15,
    max_size: int = 0,
    async_encode: bool = True,
    ref_alphas: dict[int, np.ndarray] | None = None,
) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    gc.collect()
    torch.cuda.empty_cache()

    GlobalHydra.instance().clear()
    torch._dynamo.reset()
    model = get_matanyone_e_model(str(CKPT_PATH), DEVICE)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    if compile_mode is not None:
        apply_compile(model, mode=compile_mode)

    cfg = copy.deepcopy(model.cfg)
    cfg.mem_every = mem_every
    cfg.top_k = top_k
    cfg.sparse_memory_propagation.uncertainty_threshold = smp_tau
    cfg.sparse_memory_propagation.memory_keep_ratio = smp_rho

    # Load video metadata & mask once
    cap0 = cv2.VideoCapture(str(VIDEO_PATH))
    fps = float(cap0.get(cv2.CAP_PROP_FPS) or 24.0)
    ok, first_bgr = cap0.read()
    cap0.release()
    h, w = first_bgr.shape[:2]
    new_h, new_w = h, w
    if max_size > 0 and min(h, w) > max_size:
        sc = max_size / float(min(h, w))
        new_h = int(round(h * sc / 2.0) * 2)
        new_w = int(round(w * sc / 2.0) * 2)
    new_h, new_w = (new_h // 2) * 2, (new_w // 2) * 2

    mask_np = gen_erosion(gen_dilate(np.array(Image.open(MASK_PATH).convert("L")), 10, 10), 10, 10)
    mask_t = torch.from_numpy(mask_np).float().to(DEVICE)
    if mask_t.shape[-2:] != (new_h, new_w):
        mask_t = F.interpolate(mask_t.unsqueeze(0).unsqueeze(0), size=(new_h, new_w), mode="nearest")[0, 0]

    def prep_bgr(bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != new_h or rgb.shape[1] != new_w:
            rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(rgb).pin_memory().to(DEVICE, non_blocking=True).permute(2, 0, 1).float().div_(255.0)

    # Warmup compile pass (not timed in steady run)
    t_comp0 = time.perf_counter()
    if compile_mode is not None:
        proc_w = InferenceCore(model, cfg=cfg)
        with torch.amp.autocast("cuda", dtype=dtype):
            img0 = prep_bgr(first_bgr)
            proc_w.step(img0, mask_t, objects=[1])
            for _ in range(3):
                proc_w.step(img0, first_frame_pred=True)
            for _ in range(12):
                out = proc_w.step(img0)
                _ = proc_w.output_prob_to_mask(out)
        torch.cuda.synchronize()
        del proc_w
    compile_warmup_s = round(time.perf_counter() - t_comp0, 2) if compile_mode else 0.0

    # Timed full 96-frame run with threaded frame prefetch + async NVENC alpha & green-screen
    torch.cuda.reset_peak_memory_stats(DEVICE)
    proc = InferenceCore(model, cfg=cfg)
    bgr_green = torch.tensor([120.0 / 255.0, 1.0, 155.0 / 255.0], device=DEVICE, dtype=torch.float32).view(3, 1, 1)

    tmp_dir = tempfile.TemporaryDirectory(prefix="me-bench-")
    p_alpha = _open_nvenc(Path(tmp_dir.name) / "alpha.mp4", new_w, new_h, fps)
    p_green = _open_nvenc(Path(tmp_dir.name) / "green.mp4", new_w, new_h, fps)

    read_q: queue.Queue = queue.Queue(maxsize=8)
    write_q: queue.Queue = queue.Queue(maxsize=12)

    def reader_thread():
        cap = cv2.VideoCapture(str(VIDEO_PATH))
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            read_q.put(frame)
        cap.release()
        read_q.put(None)

    def writer_thread():
        while True:
            item = write_q.get()
            if item is None:
                break
            a_bytes, g_bytes = item
            p_alpha.stdin.write(a_bytes)
            p_green.stdin.write(g_bytes)

    t_wall0 = time.perf_counter()
    rt = threading.Thread(target=reader_thread, daemon=True)
    rt.start()
    wt = threading.Thread(target=writer_thread, daemon=True) if async_encode else None
    if wt:
        wt.start()

    step_ms: list[float] = []
    sample_alphas: dict[int, np.ndarray] = {}
    sample_indices = {10, 40, 80}
    frame_idx = 0

    with torch.amp.autocast("cuda", dtype=dtype):
        f0 = read_q.get()
        img0 = prep_bgr(f0)
        proc.step(img0, mask_t, objects=[1])
        for _ in range(max(1, n_warmup)):
            out0 = proc.step(img0, first_frame_pred=True)

        pred = proc.output_prob_to_mask(out0)
        cur_img = img0
        while True:
            pha = pred.clamp_(0.0, 1.0).unsqueeze(0)
            com_u8 = (cur_img * pha + bgr_green * (1.0 - pha)).mul_(255.0).clamp_(0, 255).to(torch.uint8)
            pha_u8 = pha.mul(255.0).clamp_(0, 255).to(torch.uint8)
            alpha_rgb = pha_u8.expand(3, -1, -1)

            a_bytes = alpha_rgb.permute(1, 2, 0).contiguous().cpu().numpy().tobytes()
            g_bytes = com_u8.permute(1, 2, 0).contiguous().cpu().numpy().tobytes()
            if frame_idx in sample_indices:
                sample_alphas[frame_idx] = pha_u8[0].cpu().numpy().copy()

            if async_encode:
                write_q.put((a_bytes, g_bytes))
            else:
                p_alpha.stdin.write(a_bytes)
                p_green.stdin.write(g_bytes)

            frame_idx += 1
            nxt = read_q.get()
            if nxt is None:
                break
            cur_img = prep_bgr(nxt)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            out_prob = proc.step(cur_img)
            pred = proc.output_prob_to_mask(out_prob)
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - ts) * 1000.0)

    if async_encode:
        write_q.put(None)
        wt.join()
    rt.join()
    for p in (p_alpha, p_green):
        p.stdin.close()
        p.wait()
    wall_s = time.perf_counter() - t_wall0
    tmp_dir.cleanup()

    peak_vram = round(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 3), 2)
    steady = step_ms[10:] if len(step_ms) > 15 else step_ms
    med_ms = round(float(np.median(steady)), 2)
    mean_ms = round(float(np.mean(steady)), 2)
    model_fps = round(1000.0 / med_ms, 1)
    e2e_fps = round(frame_idx / max(wall_s, 1e-3), 1)
    mad, psnr = (0.0, 99.0) if ref_alphas is None else _compute_mad_psnr(sample_alphas, ref_alphas)

    res = {
        "label": label,
        "res": f"{new_w}x{new_h}",
        "frames": frame_idx,
        "median_ms": med_ms,
        "mean_ms": mean_ms,
        "model_fps": model_fps,
        "wall_s": round(wall_s, 2),
        "e2e_fps": e2e_fps,
        "peak_vram_gb": peak_vram,
        "compile_warmup_s": compile_warmup_s,
        "mad_x1e3": mad,
        "psnr_db": psnr,
    }
    print("BENCH:", json.dumps(res), flush=True)
    del proc, model
    F.interpolate = _ORIG_INTERPOLATE
    gc.collect()
    torch.cuda.empty_cache()
    return res, sample_alphas


def main() -> None:
    results = []
    # Phase 0: Eager FP16 baseline (sync NVENC, no WebM)
    r0, ref_alphas = run_config("P0_eager_fp16_sync", compile_mode=None, dtype=torch.float16, async_encode=False)
    results.append(r0)

    # Phase 1: Eager FP16 + Async Threaded Prefetch & Dual NVENC
    r1, _ = run_config("P1_eager_fp16_async_nvenc", compile_mode=None, dtype=torch.float16, async_encode=True, ref_alphas=ref_alphas)
    results.append(r1)

    # Phase 2A: torch.compile (default) FP16
    r2a, _ = run_config("P2A_compile_default_fp16", compile_mode="default", dtype=torch.float16, async_encode=True, ref_alphas=ref_alphas)
    results.append(r2a)

    # Phase 2B: torch.compile (default) FP16 + channels_last
    r2b, _ = run_config("P2B_compile_default_fp16_nhwc", compile_mode="default", dtype=torch.float16, channels_last=True, async_encode=True, ref_alphas=ref_alphas)
    results.append(r2b)

    # Phase 2C: torch.compile (default) BF16
    r2c, _ = run_config("P2C_compile_default_bf16", compile_mode="default", dtype=torch.bfloat16, async_encode=True, ref_alphas=ref_alphas)
    results.append(r2c)

    # Pick fastest lossless Phase 2 config
    best_p2 = min([r2a, r2b, r2c], key=lambda x: x["median_ms"])
    best_dtype = torch.bfloat16 if "bf16" in best_p2["label"] else torch.float16
    best_nhwc = "nhwc" in best_p2["label"]
    print(f"Best lossless Phase 2: {best_p2['label']} ({best_p2['model_fps']} FPS)", flush=True)

    # Phase 2D: max-autotune-no-cudagraphs
    try:
        r2d, _ = run_config("P2D_compile_max_autotune", compile_mode="max-autotune-no-cudagraphs", dtype=best_dtype, channels_last=best_nhwc, async_encode=True, ref_alphas=ref_alphas)
        results.append(r2d)
    except Exception as exc:
        print(f"P2D failed: {exc}", flush=True)

    # Phase 3A: Balanced Fast (mem_every=10, top_k=20, n_warmup=5)
    r3a, _ = run_config(
        "P3A_compiled_balanced_fast", compile_mode="default", dtype=best_dtype, channels_last=best_nhwc,
        n_warmup=5, mem_every=10, top_k=20, async_encode=True, ref_alphas=ref_alphas,
    )
    results.append(r3a)

    # Phase 3B: Turbo (mem_every=15, top_k=16, smp_tau=0.22, smp_rho=0.10, n_warmup=4)
    r3b, _ = run_config(
        "P3B_compiled_turbo_1080p", compile_mode="default", dtype=best_dtype, channels_last=best_nhwc,
        n_warmup=4, mem_every=15, top_k=16, smp_tau=0.22, smp_rho=0.10, async_encode=True, ref_alphas=ref_alphas,
    )
    results.append(r3b)

    # Phase 3C: Turbo 720p internal
    r3c, _ = run_config(
        "P3C_compiled_turbo_720p", compile_mode="default", dtype=best_dtype, channels_last=best_nhwc,
        n_warmup=4, mem_every=10, top_k=20, max_size=720, async_encode=True, ref_alphas=ref_alphas,
    )
    results.append(r3c)

    (ROOT / "results" / "speed_benchmarks.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("ALL_MATANYONE_BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
