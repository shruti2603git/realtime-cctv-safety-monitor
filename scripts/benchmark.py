"""Benchmark PyTorch vs ONNX Runtime (CPU) for RT-DETR across resolutions.

Measures:
  - Average, P50, and P95 latency (ms/frame)
  - Throughput (FPS)
  - Model size (MB)
  - Detection count on a sample frame (optional consistency check)

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --runs 30 --warmup 5 --image data/augmented_samples/raw/frame_00000.jpg
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import RTDETRDetector


def get_onnx_size_mb(onnx_path: Path) -> float:
    return round(onnx_path.stat().st_size / (1024 * 1024), 2) if onnx_path.exists() else 0.0


def get_pytorch_size_mb(detector: RTDETRDetector) -> float:
    total_bytes = sum(p.numel() * p.element_size() for p in detector.model.parameters())
    return round(total_bytes / (1024 * 1024), 2)


def benchmark_config(
    label: str,
    backend: str,
    img_size: int,
    model_name: str,
    onnx_path: Path | None,
    frame_bgr: np.ndarray,
    warmup: int,
    runs: int,
    num_threads: int,
    conf: float,
) -> dict[str, object] | None:
    if backend == "onnx" and (onnx_path is None or not onnx_path.exists()):
        print(f"[SKIP] {label}: ONNX file not found ({onnx_path})")
        return None

    print(f"\n[BENCH] Running {label} (warmup={warmup}, runs={runs}) ...")
    detector = RTDETRDetector(
        model_name=model_name,
        backend=backend,
        device="cpu",
        num_threads=num_threads,
        img_size=img_size,
        conf_threshold=conf,
        target_classes=["person"],
        onnx_path=str(onnx_path) if onnx_path else None,
    )

    for _ in range(warmup):
        _ = detector.predict(frame_bgr)

    latencies_ms: list[float] = []
    det_counts: list[int] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        dets = detector.predict(frame_bgr)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        det_counts.append(len(dets))

    arr = np.array(latencies_ms, dtype=np.float64)
    avg_ms = float(np.mean(arr))
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / max(1e-6, avg_ms)
    size_mb = (
        get_pytorch_size_mb(detector)
        if backend == "pytorch"
        else get_onnx_size_mb(onnx_path)  # type: ignore[arg-type]
    )

    result = {
        "config": label,
        "backend": backend,
        "img_size": f"{img_size}x{img_size}",
        "avg_latency_ms": round(avg_ms, 2),
        "p50_latency_ms": round(p50_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "fps": round(fps, 2),
        "model_size_mb": size_mb,
        "avg_detections": round(float(np.mean(det_counts)), 2),
    }
    print(
        f"  -> Avg: {result['avg_latency_ms']} ms | P95: {result['p95_latency_ms']} ms | "
        f"FPS: {result['fps']} | Size: {result['model_size_mb']} MB | "
        f"Dets: {result['avg_detections']}"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX RT-DETR on CPU.")
    parser.add_argument("--model-name", type=str, default="PekingU/rtdetr_r18vd")
    parser.add_argument("--image", type=Path, default=None, help="Optional test image path.")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/benchmark_results.csv"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.image and args.image.exists():
        frame_bgr = cv2.imread(str(args.image))
        print(f"[INFO] Using benchmark image: {args.image}")
    else:
        rng = np.random.default_rng(42)
        frame_bgr = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
        print("[INFO] Using synthetic 1280x720 frame (pass --image for real detection counts).")

    candidates = [
        ("PyTorch_640", "pytorch", 640, None),
        ("ONNX_640", "onnx", 640, Path("models/rtdetr_r18vd_640.onnx")),
        ("ONNX_320", "onnx", 320, Path("models/rtdetr_r18vd_320.onnx")),
    ]

    results: list[dict[str, object]] = []
    for label, backend, img_size, onnx_path in candidates:
        row = benchmark_config(
            label=label,
            backend=backend,
            img_size=img_size,
            model_name=args.model_name,
            onnx_path=onnx_path,
            frame_bgr=frame_bgr,
            warmup=args.warmup,
            runs=args.runs,
            num_threads=args.num_threads,
            conf=args.conf,
        )
        if row is not None:
            results.append(row)

    if not results:
        print("[WARN] No benchmarks ran.")
        return

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0].keys())
    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\n[DONE] Saved benchmark table to {args.output_csv}")


if __name__ == "__main__":
    main()
