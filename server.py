"""MatAnyone-E Custom Studio Server (FastAPI + SAM2 + Triton/Inductor Compile + Async Dual NVENC).

Personal / non-commercial local demo (NTU S-Lab License 1.0).
Winning optimization stack deployed:
  - Native Triton/Inductor torch.compile (FP16 + channels_last NHWC + avgpool area fix)
  - Threaded frame prefetch (pinned H2D) + GPU-side compositing + async dual h264_nvenc
  - On-demand transparent RGBA export (WebM VP9 Alpha / MOV ProRes 4444) so main pass finishes in ~3.5s
"""

from __future__ import annotations

import asyncio
import copy
import gc
import json
import os
import queue
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from hydra.core.global_hydra import GlobalHydra
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image
from pydantic import BaseModel
from transformers import Sam2Model, Sam2Processor

from matanyone_e.inference.inference_core import InferenceCore
from matanyone_e.utils.device import get_default_device
from matanyone_e.utils.download_util import load_file_from_url
from matanyone_e.utils.get_default_model import get_matanyone_e_model
from matanyone_e.utils.inference_utils import gen_dilate, gen_erosion

ROOT = Path(__file__).resolve().parent
UI_DIR = ROOT / "ui"
WORK_DIR = ROOT / "results" / "studio_sessions"
WORK_DIR.mkdir(parents=True, exist_ok=True)
CKPT_URL = "https://github.com/Shuyun-Wang/MatAnyone-E/releases/download/v1.0.0/matanyone_e.pth"
CKPT_PATH = ROOT / "pretrained_models" / "matanyone_e.pth"
SAM2_REPO = "facebook/sam2.1-hiera-small"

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


DEVICE = get_default_device()
_GPU_LOCK = threading.Lock()
_MODELS: dict[str, Any] = {
    "matanyone": None,
    "compiled": False,
    "sam2_model": None,
    "sam2_proc": None,
}
_SESSIONS: dict[str, dict[str, Any]] = {}
_JOBS: dict[str, dict[str, Any]] = {}
_MATTE_QUEUE: queue.Queue = queue.Queue()
_MATTE_WORKER_STARTED = False
_MATTE_WORKER_LOCK = threading.Lock()


def _matte_worker_loop() -> None:
    while True:
        jid, req = _MATTE_QUEUE.get()
        try:
            _run_matting_job(jid, req)
        finally:
            _MATTE_QUEUE.task_done()


def _ensure_matte_worker() -> None:
    global _MATTE_WORKER_STARTED
    with _MATTE_WORKER_LOCK:
        if not _MATTE_WORKER_STARTED:
            threading.Thread(target=_matte_worker_loop, name="matanyone-gpu-worker", daemon=True).start()
            _MATTE_WORKER_STARTED = True

app = FastAPI(title="MatAnyone-E Studio")


def get_matanyone(use_compile: bool = True):
    if _MODELS["matanyone"] is not None and _MODELS["compiled"] == use_compile:
        return _MODELS["matanyone"]
    if _MODELS["matanyone"] is not None:
        _MODELS["matanyone"] = None
        torch._dynamo.reset()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not CKPT_PATH.is_file():
        load_file_from_url(CKPT_URL, str(CKPT_PATH.parent))
    GlobalHydra.instance().clear()
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    model = get_matanyone_e_model(str(CKPT_PATH), DEVICE)
    model = model.to(memory_format=torch.channels_last)
    if use_compile:
        F.interpolate = _interpolate_area_as_avgpool
        for name in COMPILED_MODULES:
            setattr(model, name, torch.compile(getattr(model, name), mode="default", dynamic=False))
    else:
        F.interpolate = _ORIG_INTERPOLATE
    _MODELS["matanyone"] = model
    _MODELS["compiled"] = use_compile
    return model


def get_sam2():
    if _MODELS["sam2_model"] is None:
        proc = Sam2Processor.from_pretrained(SAM2_REPO)
        model = Sam2Model.from_pretrained(SAM2_REPO).to(DEVICE).eval()
        _MODELS["sam2_proc"] = proc
        _MODELS["sam2_model"] = model
    return _MODELS["sam2_proc"], _MODELS["sam2_model"]


def _has_audio(video_path: Path) -> bool:
    try:
        r = subprocess.run([get_ffmpeg_exe(), "-i", str(video_path)], capture_output=True, text=True)
        return "Audio:" in r.stderr
    except Exception:
        return False


def _register_video(video_path: Path, display_name: str) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    ok, bgr = cap.read()
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if not ok or bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode first frame from video.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    sid = uuid.uuid4().hex[:12]
    sdir = WORK_DIR / sid
    sdir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(sdir / "frame0.jpg", quality=92)

    meta = {
        "session_id": sid,
        "name": display_name,
        "video_path": str(video_path),
        "dir": str(sdir),
        "width": w,
        "height": h,
        "fps": round(fps, 3),
        "frames": total,
        "duration": round(total / max(fps, 1e-3), 2),
        "frame0_url": f"/api/session/{sid}/frame0.jpg",
        "video_url": f"/api/session/{sid}/source",
        "mask_path": None,
        "last_alpha_path": None,
        "last_size": None,
    }
    _SESSIONS[sid] = meta
    return {k: v for k, v in meta.items() if k not in ("video_path", "dir", "mask_path", "last_alpha_path", "last_size")}


class PointItem(BaseModel):
    x: float
    y: float
    label: int


class MaskRequest(BaseModel):
    session_id: str
    points: list[PointItem]


class MatteRequest(BaseModel):
    session_id: str
    profile: str = "lossless"  # "lossless" | "turbo" | "ultra720"
    use_compile: bool = True
    max_size: int = 0
    n_warmup: int = 10
    r_erode: int = 10
    r_dilate: int = 10
    use_nvenc: bool = True


class ExportRgbaRequest(BaseModel):
    session_id: str
    rgba_format: str = "webm"  # "webm" or "prores"


@app.get("/", response_class=HTMLResponse)
def index():
    return (UI_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def status() -> dict[str, Any]:
    alloc = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    total = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1) if torch.cuda.is_available() else 0.0
    return {
        "ok": True,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "vram_allocated_gb": alloc,
        "vram_total_gb": total,
        "sam2_loaded": _MODELS["sam2_model"] is not None,
        "matanyone_loaded": _MODELS["matanyone"] is not None,
        "compiled": _MODELS["compiled"],
    }


@app.post("/api/unload")
def unload() -> dict[str, Any]:
    with _GPU_LOCK:
        for k in ("matanyone", "sam2_model", "sam2_proc"):
            _MODELS[k] = None
        _MODELS["compiled"] = False
        torch._dynamo.reset()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return status()


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    tmp_id = uuid.uuid4().hex[:10]
    dst = WORK_DIR / f"upload_{tmp_id}{suffix}"
    with open(dst, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return _register_video(dst, file.filename or dst.name)


@app.post("/api/sample")
def load_sample() -> dict[str, Any]:
    sample = ROOT / "inputs" / "video" / "test-sample2.mp4"
    if not sample.is_file():
        raise HTTPException(status_code=404, detail="Sample video not found.")
    return _register_video(sample, sample.name)


@app.get("/api/session/{sid}/frame0.jpg")
def get_frame0(sid: str):
    sess = _SESSIONS.get(sid)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    return FileResponse(Path(sess["dir"]) / "frame0.jpg", media_type="image/jpeg")


@app.get("/api/session/{sid}/source")
def get_source_video(sid: str):
    sess = _SESSIONS.get(sid)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    return FileResponse(Path(sess["video_path"]))


@app.get("/api/session/{sid}/mask_overlay.png")
def get_mask_overlay(sid: str):
    sess = _SESSIONS.get(sid)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    p = Path(sess["dir"]) / "mask_overlay.png"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Mask not generated yet")
    return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/session/{sid}/out/{filename}")
def get_output_file(sid: str, filename: str):
    sess = _SESSIONS.get(sid)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    target = (Path(sess["dir"]) / Path(filename).name).resolve()
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Output file not found")
    return FileResponse(target, filename=target.name)


@app.post("/api/mask")
def predict_mask(req: MaskRequest) -> dict[str, Any]:
    sess = _SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    if not req.points:
        sess["mask_path"] = None
        return {"ok": True, "has_mask": False, "ms": 0.0, "fg_pct": 0.0}

    frame0 = Image.open(Path(sess["dir"]) / "frame0.jpg").convert("RGB")
    t0 = time.perf_counter()
    with _GPU_LOCK, torch.inference_mode():
        proc, model = get_sam2()
        input_points = [[[[float(p.x), float(p.y)] for p in req.points]]]
        input_labels = [[[int(p.label) for p in req.points]]]
        inputs = proc(images=frame0, input_points=input_points, input_labels=input_labels, return_tensors="pt").to(DEVICE)
        outputs = model(**inputs)
        masks = proc.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
        scores = outputs.iou_scores.cpu()[0, 0]
        best_idx = int(torch.argmax(scores).item())
        mask_bin = (masks[0, best_idx].numpy() > 0.5).astype(np.uint8) * 255
    ms = (time.perf_counter() - t0) * 1000.0

    sdir = Path(sess["dir"])
    mask_path = sdir / "mask.png"
    Image.fromarray(mask_bin).save(mask_path)
    sess["mask_path"] = str(mask_path)

    h, w = mask_bin.shape
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    m = mask_bin > 127
    overlay[m] = [16, 232, 138, 115]
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (64, 255, 175, 245), 2)
    Image.fromarray(overlay, mode="RGBA").save(sdir / "mask_overlay.png")

    return {
        "ok": True,
        "has_mask": True,
        "ms": round(ms, 1),
        "fg_pct": round(float(m.mean() * 100.0), 1),
        "overlay_url": f"/api/session/{req.session_id}/mask_overlay.png?t={int(time.time()*1000)}",
    }


def _open_encoder(out_path: Path, w: int, h: int, fps: float, pix_in: str, vcodec: list[str], audio_src: Path | None) -> subprocess.Popen:
    cmd = [
        get_ffmpeg_exe(), "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", pix_in,
        "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "pipe:0",
    ]
    if audio_src is not None:
        acodec = "aac" if out_path.suffix == ".mp4" else "libopus"
        cmd += ["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", acodec, "-shortest"]
    else:
        cmd += ["-map", "0:v:0", "-an"]
    cmd += vcodec + [str(out_path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _run_matting_job(job_id: str, req: MatteRequest) -> None:
    job = _JOBS[job_id]
    sess = _SESSIONS[req.session_id]
    sdir = Path(sess["dir"])
    video_path = Path(sess["video_path"])
    mask_path = Path(sess["mask_path"])

    try:
        job.update(status="running", stage="loading", message="Loading MatAnyone-E (Inductor FP16 NHWC)...")
        with _GPU_LOCK, torch.inference_mode():
            model = get_matanyone(use_compile=req.use_compile)
            cfg = copy.deepcopy(model.cfg)
            n_warmup = req.n_warmup
            max_size = req.max_size
            if req.profile == "turbo":
                cfg.mem_every = 15
                cfg.top_k = 16
                cfg.sparse_memory_propagation.uncertainty_threshold = 0.22
                cfg.sparse_memory_propagation.memory_keep_ratio = 0.10
                n_warmup = min(n_warmup, 4)
            elif req.profile == "ultra720":
                cfg.mem_every = 10
                cfg.top_k = 20
                max_size = 720 if max_size == 0 else min(max_size, 720)
                n_warmup = min(n_warmup, 4)

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(DEVICE)
            processor = InferenceCore(model, cfg=cfg)

            cap0 = cv2.VideoCapture(str(video_path))
            fps = float(cap0.get(cv2.CAP_PROP_FPS) or 24.0)
            orig_len = int(cap0.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            ok, first_bgr = cap0.read()
            cap0.release()
            if not ok or first_bgr is None:
                raise RuntimeError("Could not read first frame")
            h, w = first_bgr.shape[:2]

            new_h, new_w = h, w
            if max_size > 0 and min(h, w) > max_size:
                scale = max_size / float(min(h, w))
                new_h = int(round(h * scale / 2.0) * 2)
                new_w = int(round(w * scale / 2.0) * 2)
            new_h, new_w = (new_h // 2) * 2, (new_w // 2) * 2

            mask_np = np.array(Image.open(mask_path).convert("L"))
            if req.r_dilate > 0:
                mask_np = gen_dilate(mask_np, req.r_dilate, req.r_dilate)
            if req.r_erode > 0:
                mask_np = gen_erosion(mask_np, req.r_erode, req.r_erode)
            mask_t = torch.from_numpy(mask_np).float().to(DEVICE)
            if mask_t.shape[-2:] != (new_h, new_w):
                mask_t = F.interpolate(mask_t.unsqueeze(0).unsqueeze(0), size=(new_h, new_w), mode="nearest")[0, 0]

            stamp = time.strftime("%H%M%S")
            alpha_path = sdir / f"alpha_{stamp}.mp4"
            green_path = sdir / f"greenscreen_{stamp}.mp4"
            audio_src = video_path if _has_audio(video_path) else None

            h264_args = (
                ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
                if req.use_nvenc
                else ["-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
            )
            p_alpha = _open_encoder(alpha_path, new_w, new_h, fps, "rgb24", h264_args, None)
            p_green = _open_encoder(green_path, new_w, new_h, fps, "rgb24", h264_args, audio_src)

            bgr_green = torch.tensor([120.0 / 255.0, 1.0, 155.0 / 255.0], device=DEVICE, dtype=torch.float32).view(3, 1, 1)
            sync = torch.cuda.synchronize if DEVICE.type == "cuda" else (lambda: None)

            read_q: queue.Queue = queue.Queue(maxsize=8)
            write_q: queue.Queue = queue.Queue(maxsize=12)

            def reader_thread():
                cap = cv2.VideoCapture(str(video_path))
                while True:
                    ok_f, frame = cap.read()
                    if not ok_f or frame is None:
                        break
                    read_q.put(frame)
                cap.release()
                read_q.put(None)

            def writer_thread():
                while True:
                    item = write_q.get()
                    if item is None:
                        break
                    a_b, g_b = item
                    p_alpha.stdin.write(a_b)
                    p_green.stdin.write(g_b)

            def prep_frame(bgr_arr: np.ndarray) -> torch.Tensor:
                rgb = cv2.cvtColor(bgr_arr, cv2.COLOR_BGR2RGB)
                if rgb.shape[0] != new_h or rgb.shape[1] != new_w:
                    rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
                return torch.from_numpy(rgb).pin_memory().to(DEVICE, non_blocking=True).permute(2, 0, 1).float().div_(255.0)

            t_all0 = time.perf_counter()
            rt = threading.Thread(target=reader_thread, daemon=True)
            wt = threading.Thread(target=writer_thread, daemon=True)
            rt.start()
            wt.start()

            step_ms: list[float] = []
            frame_idx = 0

            try:
                with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                    f0 = read_q.get()
                    img0 = prep_frame(f0)
                    job.update(stage="warmup", message=f"Warming up ({n_warmup} steps; first run compiles Triton kernels)...")
                    processor.step(img0, mask_t, objects=[1])
                    for _ in range(max(1, n_warmup)):
                        out0 = processor.step(img0, first_frame_pred=True)

                    pred = processor.output_prob_to_mask(out0)
                    cur_img = img0
                    while True:
                        pha = pred.clamp_(0.0, 1.0).unsqueeze(0)
                        com_u8 = (cur_img * pha + bgr_green * (1.0 - pha)).mul_(255.0).clamp_(0, 255).to(torch.uint8)
                        pha_u8 = pha.mul(255.0).clamp_(0, 255).to(torch.uint8)
                        alpha_rgb = pha_u8.expand(3, -1, -1)

                        write_q.put((
                            alpha_rgb.permute(1, 2, 0).contiguous().cpu().numpy().tobytes(),
                            com_u8.permute(1, 2, 0).contiguous().cpu().numpy().tobytes(),
                        ))
                        frame_idx += 1
                        if frame_idx % 4 == 0 or frame_idx == orig_len:
                            steady = step_ms[8:] if len(step_ms) > 12 else step_ms
                            med = float(np.median(steady)) if steady else 0.0
                            live_fps = (1000.0 / med) if med > 0 else 0.0
                            job.update(
                                stage="matting",
                                frame=frame_idx,
                                total_frames=max(orig_len, frame_idx),
                                progress=round(min(0.96, frame_idx / max(orig_len, 1)), 3),
                                live_fps=round(live_fps, 1),
                                ms_per_frame=round(med, 1),
                                message=f"Matting frame {frame_idx}/{max(orig_len, frame_idx)} ({live_fps:.1f} FPS)",
                            )

                        nxt = read_q.get()
                        if nxt is None:
                            break
                        cur_img = prep_frame(nxt)
                        sync()
                        ts = time.perf_counter()
                        out_prob = processor.step(cur_img)
                        pred = processor.output_prob_to_mask(out_prob)
                        sync()
                        step_ms.append((time.perf_counter() - ts) * 1000.0)
            finally:
                write_q.put(None)
                wt.join()
                rt.join()
                job.update(stage="encoding", progress=0.98, message="Finalizing NVENC streams...")
                for p in (p_alpha, p_green):
                    try:
                        if p.stdin:
                            p.stdin.close()
                        p.wait(timeout=60)
                    except Exception:
                        p.kill()

            wall_s = round(time.perf_counter() - t_all0, 2)
            steady = step_ms[8:] if len(step_ms) > 12 else step_ms
            med_ms = round(float(np.median(steady)), 2) if steady else 0.0
            fps_model = round(1000.0 / med_ms, 1) if med_ms > 0 else 0.0
            e2e_fps = round(frame_idx / max(wall_s, 1e-3), 1)
            peak_vram = round(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0

            sess["last_alpha_path"] = str(alpha_path)
            sess["last_size"] = (new_w, new_h)

            job.update(
                status="complete",
                stage="complete",
                progress=1.0,
                message=f"Done in {wall_s}s ({e2e_fps} E2E FPS · {fps_model} model FPS · {med_ms} ms/f · {peak_vram} GB VRAM)",
                metrics={
                    "frames": frame_idx,
                    "width": new_w,
                    "height": new_h,
                    "wall_s": wall_s,
                    "median_ms": med_ms,
                    "fps": fps_model,
                    "e2e_fps": e2e_fps,
                    "peak_vram_gb": peak_vram,
                    "compiled": req.use_compile,
                    "profile": req.profile,
                },
                outputs={
                    "alpha_url": f"/api/session/{req.session_id}/out/{alpha_path.name}",
                    "green_url": f"/api/session/{req.session_id}/out/{green_path.name}",
                    "alpha_name": alpha_path.name,
                    "green_name": green_path.name,
                },
            )
    except Exception as exc:
        job.update(status="failed", stage="error", error=f"{type(exc).__name__}: {exc}", message=f"Error: {exc}")


@app.post("/api/export_rgba")
def export_rgba(req: ExportRgbaRequest) -> dict[str, Any]:
    """On-demand transparent RGBA export combining source video + computed alpha matte via ffmpeg alphamerge."""
    sess = _SESSIONS.get(req.session_id)
    if not sess or not sess.get("last_alpha_path"):
        raise HTTPException(status_code=400, detail="Run MatAnyone-E first before exporting RGBA.")
    sdir = Path(sess["dir"])
    video_path = Path(sess["video_path"])
    alpha_path = Path(sess["last_alpha_path"])
    w, h = sess["last_size"]
    use_prores = req.rgba_format == "prores"
    stamp = time.strftime("%H%M%S")
    out_path = sdir / (f"rgba_{stamp}.mov" if use_prores else f"rgba_{stamp}.webm")

    t0 = time.perf_counter()
    fc = f"[0:v]scale={w}:{h}:flags=area,format=rgba[fg];[1:v]format=gray[a];[fg][a]alphamerge[out]"
    cmd = [get_ffmpeg_exe(), "-v", "error", "-y", "-i", str(video_path), "-i", str(alpha_path), "-filter_complex", fc, "-map", "[out]"]
    if _has_audio(video_path):
        cmd += ["-map", "0:a:0?", "-c:a", "aac" if use_prores else "libopus", "-shortest"]
    else:
        cmd += ["-an"]
    if use_prores:
        cmd += ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"]
    else:
        cmd += ["-c:v", "libvpx-vp9", "-auto-alt-ref", "0", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "24", "-deadline", "realtime", "-cpu-used", "6"]
    cmd.append(str(out_path))
    subprocess.run(cmd, check=True)
    return {
        "ok": True,
        "rgba_url": f"/api/session/{req.session_id}/out/{out_path.name}",
        "rgba_name": out_path.name,
        "rgba_playable": not use_prores,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


@app.post("/api/matte")
def start_matte(req: MatteRequest) -> dict[str, Any]:
    sess = _SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    if not sess.get("mask_path") or not Path(sess["mask_path"]).is_file():
        raise HTTPException(status_code=400, detail="Click on the subject on frame 1 first to generate a SAM2 mask.")
    jid = uuid.uuid4().hex[:12]
    _JOBS[jid] = {
        "job_id": jid,
        "status": "queued",
        "stage": "queued",
        "progress": 0.0,
        "frame": 0,
        "total_frames": sess["frames"],
        "message": "Starting...",
    }
    _ensure_matte_worker()
    _MATTE_QUEUE.put((jid, req))
    return _JOBS[jid]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str):
    if job_id not in _JOBS:
        raise HTTPException(status_code=404, detail="Job not found")

    async def gen():
        last = None
        while True:
            cur = dict(_JOBS[job_id])
            blob = json.dumps(cur)
            if blob != last:
                yield f"data: {blob}\n\n"
                last = blob
            if cur["status"] in ("complete", "failed"):
                break
            await asyncio.sleep(0.15)

    return StreamingResponse(gen(), media_type="text/event-stream")


if __name__ == "__main__":
    port = int(os.environ.get("MATANYONE_PORT", "7865"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
