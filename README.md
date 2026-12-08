# MatAnyone-E Fast Studio

**20.2x faster lossless 1080p video matting & 42.5x less VRAM** for [MatAnyone-E](https://github.com/Shuyun-Wang/MatAnyone-E) — powered by native Triton/Inductor `torch.compile`, FP16 NHWC, a persistent GPU worker thread, async dual `h264_nvenc`, and a custom FastAPI + HTML5 Canvas Studio UI with 49 ms SAM2.1 click-masking.

![MatAnyone-E Live 1080p Matting Demo](assets/matting_demo.gif)

*Live 1920x1088 output from our default **P2B Lossless** pipeline (**40.8 model FPS**, **1.17 GB peak VRAM**, **3.54 s** total for 96 frames).*

---

## Visual Quality & Hair / Edge Detail

Optimizing for 20.2x speedup and 42.5x lower VRAM introduces **zero visible degradation** on fast motion blur or fine backlit hair strands (74.5–89.1 dB PSNR against the original FP32 baseline):

![Visual Quality & Hair/Edge Detail Comparison](assets/quality_comparison.png)

---

## Benchmarks

![MatAnyone-E Fast Studio Benchmarks](assets/benchmark_hero.png)

Measured on `inputs/video/test-sample2.mp4` (**96 frames @ 1920x1088**) on an **NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, SM120)** with Python 3.12, PyTorch `2.11+cu128`, and `triton-windows 3.9.0`. The model itself is tiny: **31.36M parameters (59.8 MB in FP16)**.

| Configuration | Wall Time | E2E FPS | Model FPS | ms / frame | Peak VRAM | MAD x1e3 / PSNR | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Gradio Baseline** | 71.60 s | 1.3 | 23.3 | 42.9 | 49.74 GB | ref | Original FP16 + CPU encode |
| **P0 Eager Sync NVENC** | 28.12 s | 3.4 | 30.3 | 33.03 | 49.74 GB | 0.00 / 99.0 dB | No WebM, sync pipe |
| **P1 Async Dual NVENC** | 4.60 s | 20.9 | 28.0 | 35.69 | 1.67 GB | 0.00 / 99.0 dB | Threaded prefetch + GPU comp + async NVENC |
| **P2B Lossless 1080p (Default)** | **3.54 s** *(3.64 s live)* | **27.1** | **40.8** | **24.48** | **1.17 GB** *(1.38 GB live)* | **0.16 / 54.98 dB** | **20.2x faster E2E, 42.5x less VRAM** |
| **P3B Turbo 1080p** | **3.41 s** | **28.1** | **44.3–45.5** | **22.57** | **1.47 GB** | 0.51 / 44.54 dB | `mem_every=15`, `top_k=16`, `n_warmup=4` |
| **P3C Ultra 720p** | **2.58 s** | **37.2** | **58.3** | **17.16** | **0.50 GB** | 1.16 / 38.33 dB | **27.8x faster E2E, 99.5x less VRAM** |

On-demand transparent **WebM VP9 Alpha** (`yuva420p`, `-auto-alt-ref 0`) or **ProRes 4444** export runs via `POST /api/export_rgba` in **1.83 s** on the 96-frame 1080p clip.

## Key Engineering Optimizations

- **Native Triton/Inductor `torch.compile(mode="default")` on Windows**: Compiles 9 core submodules (`pixel_encoder`, `mask_decoder`, `mask_encoder`, `pix_feat_proj`, `key_proj`, `object_transformer`, `object_summarizer`, `pixel_fuser`, `temp_sparity`) with `channels_last` NHWC FP16.
- **`_interpolate_area_as_avgpool`**: Replaces Inductor-unfriendly 4D `F.interpolate(..., mode="area")` downsampling with `avg_pool2d` / `adaptive_avg_pool2d` so graphs stay fused with zero graph breaks.
- **Persistent GPU Worker Thread (Critical Fix)**: Spawning a new Python thread per HTTP job caused cuDNN/Inductor to re-benchmark and allocate ~50 GB VRAM (+20 s stall) on every run. Routing all matting jobs through a single persistent worker thread drops warm live runs to **3.64 s** and **1.38 GB VRAM**.
- **Overlapped I/O & Async Dual `h264_nvenc`**: Threaded `cv2.VideoCapture` prefetch into pinned host memory (`non_blocking=True` H2D), GPU-side green-screen compositing, and an async writer thread feeding dual hardware `h264_nvenc` pipes simultaneously.
- **Custom FastAPI + HTML5 Canvas Studio UI (`server.py`, `ui/index.html`)**: Replaces Gradio with drag-and-drop video upload, left-click (+)/right-click (-) **SAM2.1-hiera-small** first-frame masking (49 ms warm), live SSE progress/FPS telemetry, 3 speed profiles (`Lossless`, `Turbo`, `Ultra 720p`), checkerboard RGBA preview, and one-click VRAM unload.

## Quickstart

Weights (`matanyone_e.pth`, ~120 MB, and `facebook/sam2.1-hiera-small`) download automatically on first launch.

```powershell
git clone https://github.com/filliptm/matanyone-e-fast-studio.git
cd matanyone-e-fast-studio

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1. Install PyTorch (CUDA 12.8) + Triton for Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install "triton-windows>=3.3.0"

# 2. Install Studio & model dependencies
pip install -r requirements.txt
pip install -e . --no-deps

# 3. Launch Studio UI on http://127.0.0.1:7865
.\start_ui.ps1
```

To stop the background server on Windows:

```powershell
.\stop_ui.ps1
```

To reproduce the full 8-configuration benchmark suite (`results/speed_benchmarks.json`):

```powershell
.\.venv\Scripts\python.exe bench_speed.py
```

## Credits & License

Built on top of **[Shuyun-Wang/MatAnyone-E](https://github.com/Shuyun-Wang/MatAnyone-E)** by Shuyun Wang, Shangchen Zhou, and Chen Change Loy (S-Lab, Nanyang Technological University).

> **License Notice:** This repository preserves the upstream **[S-Lab License 1.0](LICENSE)**, which permits redistribution and use for **non-commercial purposes only**. For commercial licensing inquiries, contact the original MatAnyone-E authors listed in `LICENSE`.
