# Real-Time CCTV Safety & Scene-Understanding Pipeline

A CPU-friendly computer vision pipeline built for **real camera feeds** (video files, webcams, or RTSP streams) using **RT-DETR (`PekingU/rtdetr_r18vd`)**, **OpenCV**, **Albumentations**, **ONNX Runtime**, **SmolVLM-256M**, and **Docker**.

> Benchmarked locally on a CPU-only **Intel Core i5-12450H / 16 GB RAM** laptop.

---

## Architecture

```text
CCTV Video / Webcam / RTSP
   └─► OpenCV Frame Reader + NumPy Preprocess
         └─► RT-DETR (PekingU/rtdetr_r18vd: PyTorch ──► exported to ONNX Runtime)
               └─► Restricted-Zone Polygon (Footpoint) + Temporal Persistence Filter
                     ├─► Alert Logger (alerts_log.csv + Snapshots + TP/FP Analysis)
                     └─► SmolVLM-256M-Instruct (runs ONLY on alert frames for scene verification)
```

---

## Status / Roadmap

- [x] **Phase 1:** Repo setup, config, CCTV frame extraction & Albumentations augmentation
- [x] **Phase 2:** RT-DETR object detection + OpenCV restricted-zone video pipeline
- [x] **Phase 3:** Temporal persistence filter, cooldown, CSV alert logging & `analyze_alerts.py`
- [x] **Phase 4:** ONNX export (`640×640` & `320×320`) + PyTorch vs ONNX CPU benchmark
- [x] **Phase 5:** Alert-triggered VLM scene understanding (`SmolVLM-256M-Instruct`)
- [x] **Phase 6:** CPU-ready `Dockerfile` + Google Colab T4 fine-tuning notebook

---

## Measured CPU Benchmarks (Intel i5-12450H, 8 Threads)

Source: `outputs/benchmark_results.csv` (measured on a real warehouse CCTV frame):

| Backend | Input Size | Avg Latency (ms) | P50 (ms) | P95 (ms) | FPS | Model Size (MB) | Avg Detections |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch (CPU)** | `640×640` | 700.24 | 695.15 | 743.17 | 1.43 | 76.96 | **15.0** |
| **ONNX Runtime (CPU)** | `640×640` | **335.11** | 314.29 | 445.81 | **2.98** | 77.31 | **15.0** |
| **ONNX Runtime (CPU)** | `320×320` | **138.90** | 129.89 | 182.95 | **7.20** | 77.25 | 3.0 |

### Key Takeaways
- **`ONNX_640` achieved a 2.09× speedup over `PyTorch_640`** (700 ms → 335 ms) with **zero detection loss** (15.0 vs 15.0 detections).
- **`ONNX_320` achieved a 5.04× speedup (7.20 FPS)**, but **missed 80% of detections** (15.0 → 3.0) — demonstrating the classic latency vs. small-object recall tradeoff on wide-angle CCTV footage.

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
```

### Phase 1 — Extract & Augment CCTV Frames
```powershell
python scripts/extract_and_augment.py --video data/sample_videos/warehouse1.mp4
```

### Phase 2 & 3 — Run Live Detection & Zone Alert Pipeline
```powershell
# PyTorch baseline
python -m src.pipeline --source data/sample_videos/warehouse1.mp4 --img-size 640 --frame-skip 2

# Faster ONNX Runtime backend
python -m src.pipeline --backend onnx --onnx-path models/rtdetr_r18vd_640.onnx --img-size 640 --source data/sample_videos/warehouse1.mp4 --frame-skip 2

# Webcam test
python -m src.pipeline --source 0 --no-save --frame-skip 2

# Summarize false alerts (after marking TP/FP in outputs/alerts/alerts_log.csv)
python scripts/analyze_alerts.py
```

### Phase 4 — Export ONNX & Benchmark
```powershell
python scripts/export_onnx.py --img-size 640
python scripts/export_onnx.py --img-size 320
python scripts/benchmark.py --runs 20 --warmup 5 --image data/augmented_samples/raw/frame_00000.jpg
```

### Phase 5 — VLM Scene Understanding on Alert Snapshots
```powershell
python scripts/verify_alerts_vlm.py --max-alerts 3
```
Caches descriptions per snapshot so duplicate alert frames are only analyzed once, then writes results into the `vlm_description` column of `outputs/alerts/alerts_log.csv`.

### Phase 6 — Docker & Colab Fine-Tuning
```powershell
# Build & run CPU container
docker build -t toplens-cctv-pipeline .
docker run --rm toplens-cctv-pipeline
```
- Fine-tuning notebook for custom Roboflow Universe datasets (T4 GPU): [`notebooks/train_rtdetr_colab.ipynb`](notebooks/train_rtdetr_colab.ipynb)
