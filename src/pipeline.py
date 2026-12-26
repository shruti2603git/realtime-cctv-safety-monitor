"""Main OpenCV CCTV detection & restricted-zone alerting pipeline.

Usage:
    python -m src.pipeline
    python -m src.pipeline --source data/sample_videos/warehouse.mp4 --img-size 320 --frame-skip 2
    python -m src.pipeline --source 0 --no-save
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.detector import Detection, RTDETRDetector
from src.zone_alert import ZoneAlertMonitor


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_source(raw_source: str | int) -> str | int:
    """Interpret '0' (or digit string) as webcam index; otherwise path/RTSP URL."""
    s = str(raw_source).strip()
    if s.isdigit():
        return int(s)
    return s


def draw_overlay(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    intruders: list[Detection],
    zone_monitor: ZoneAlertMonitor,
    fps: float,
    latency_ms: float,
    img_size: int,
    alert_flash: bool,
) -> np.ndarray:
    """Draw restricted zone polygon, bounding boxes, footpoints, and HUD metrics."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    intruder_set = set(intruders)

    if zone_monitor.enabled:
        polygon = zone_monitor.get_polygon_px(w, h)
        zone_color = (0, 0, 255) if intruders else (0, 215, 255)

        overlay = vis.copy()
        cv2.fillPoly(overlay, [polygon], zone_color)
        cv2.addWeighted(overlay, 0.14, vis, 0.86, 0, vis)
        cv2.polylines(vis, [polygon], isClosed=True, color=zone_color, thickness=2)

        top_pt = tuple(polygon[0])
        cv2.putText(
            vis,
            zone_monitor.zone_name,
            (top_pt[0], max(24, top_pt[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            zone_color,
            2,
            cv2.LINE_AA,
        )

    for det in detections:
        is_intruder = det in intruder_set
        color = (0, 0, 255) if is_intruder else (0, 200, 0)
        cv2.rectangle(vis, (det.x1, det.y1), (det.x2, det.y2), color, 2)
        cv2.circle(vis, det.footpoint, 4, color, -1)

        tag = f"{det.label} {det.score:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(
            vis,
            (det.x1, max(0, det.y1 - th - 8)),
            (det.x1 + tw + 6, det.y1),
            color,
            -1,
        )
        cv2.putText(
            vis,
            tag,
            (det.x1 + 3, max(th + 2, det.y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Top-left HUD
    hud_lines = [
        f"RT-DETR ({img_size}x{img_size}) | Latency: {latency_ms:.1f} ms | FPS: {fps:.2f}",
        (
            f"Detections: {len(detections)} | Zone Hits: {zone_monitor.raw_zone_hits} | "
            f"Alerts: {zone_monitor.total_alerts} | Streak: {zone_monitor.active_streak}/"
            f"{zone_monitor.min_consecutive_frames}"
        ),
    ]
    cv2.rectangle(vis, (10, 10), (540, 62), (20, 20, 20), -1)
    for idx, line in enumerate(hud_lines):
        cv2.putText(
            vis,
            line,
            (18, 30 + idx * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    if alert_flash:
        cv2.putText(
            vis,
            "ALERT LOGGED",
            (w - 190, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return vis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RT-DETR CCTV safety pipeline.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--source", type=str, default=None, help="Video path, '0', or RTSP URL.")
    parser.add_argument("--backend", type=str, default=None, choices=["pytorch", "onnx"], help="Inference backend.")
    parser.add_argument("--onnx-path", type=str, default=None, help="Path to exported .onnx model.")
    parser.add_argument("--img-size", type=int, default=None, help="Detector input size (320 or 640).")
    parser.add_argument("--frame-skip", type=int, default=None, help="Process every Nth frame.")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold override.")
    parser.add_argument("--min-frames", type=int, default=None, help="Temporal alert persistence.")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N processed frames.")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV preview window.")
    parser.add_argument("--no-save", action="store_true", help="Disable saving output video.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    model_cfg = cfg["model"]
    video_cfg = cfg["video"]
    zone_cfg = cfg["zone"]
    alert_cfg = cfg["alerts"]

    source = resolve_source(args.source if args.source is not None else video_cfg["source"])
    img_size = args.img_size if args.img_size is not None else model_cfg["img_size"]
    frame_skip = max(1, args.frame_skip if args.frame_skip is not None else video_cfg["frame_skip"])
    conf = args.conf if args.conf is not None else model_cfg["conf_threshold"]
    min_frames = (
        args.min_frames if args.min_frames is not None else alert_cfg["min_consecutive_frames"]
    )
    max_frames = args.max_frames if args.max_frames is not None else video_cfg.get("max_frames", 0)
    display = False if args.no_display else bool(video_cfg.get("display", True))
    save_output = False if args.no_save else bool(video_cfg.get("save_output", True))
    output_path = Path(video_cfg.get("output_path", "outputs/annotated_demo.mp4"))

    backend = args.backend if args.backend is not None else model_cfg.get("backend", "pytorch")
    onnx_path = args.onnx_path if args.onnx_path is not None else model_cfg.get("onnx_path")

    detector = RTDETRDetector(
        model_name=model_cfg["name"],
        backend=backend,
        device=model_cfg.get("device", "cpu"),
        num_threads=model_cfg.get("num_threads", 8),
        img_size=img_size,
        conf_threshold=conf,
        target_classes=model_cfg.get("target_classes", []),
        onnx_path=onnx_path,
    )

    zone_monitor = ZoneAlertMonitor(
        polygon_normalized=zone_cfg["polygon_normalized"],
        zone_name=zone_cfg.get("name", "Restricted_Zone_A"),
        enabled=bool(zone_cfg.get("enabled", True)) and bool(alert_cfg.get("enabled", True)),
        min_consecutive_frames=min_frames,
        cooldown_seconds=alert_cfg.get("cooldown_seconds", 3.0),
        output_dir=alert_cfg.get("output_dir", "outputs/alerts"),
        log_csv=alert_cfg.get("log_csv", "outputs/alerts/alerts_log.csv"),
    )

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video source: {source}\n"
            "Drop a CCTV video into data/sample_videos/warehouse.mp4 "
            "or pass --source 0 for webcam."
        )

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if save_output:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out_fps = max(1.0, src_fps / frame_skip)
        for codec in ("avc1", "H264", "mp4v"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            candidate = cv2.VideoWriter(str(output_path), fourcc, out_fps, (width, height))
            if candidate.isOpened():
                writer = candidate
                print(f"[INFO] Saving annotated video using codec '{codec}' -> {output_path}")
                break
            candidate.release()
        if writer is None:
            print(f"[WARN] Could not initialize VideoWriter for {output_path}.")

    print(
        f"[INFO] Running pipeline on '{source}' ({width}x{height} @ {src_fps:.1f} FPS) | "
        f"img_size={img_size}, frame_skip={frame_skip}, conf={conf}, min_frames={min_frames}"
    )

    frame_id = 0
    processed = 0
    total_infer_sec = 0.0
    start_wall = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_id += 1
            if (frame_id - 1) % frame_skip != 0:
                continue

            t0 = time.perf_counter()
            detections = detector.predict(frame)
            infer_sec = time.perf_counter() - t0
            total_infer_sec += infer_sec
            processed += 1

            stream_time_sec = frame_id / src_fps
            intruders = zone_monitor.find_intruders(detections, width, height)
            event = zone_monitor.update(frame, intruders, frame_id, stream_time_sec)

            if event is not None:
                print(
                    f"[ALERT] frame={event.frame_id} zone={event.zone_name} "
                    f"label={event.label} conf={event.confidence:.2f} -> {event.snapshot_path}"
                )

            avg_latency_ms = (total_infer_sec / processed) * 1000.0
            fps = processed / max(1e-6, time.perf_counter() - start_wall)
            vis = draw_overlay(
                frame,
                detections,
                intruders,
                zone_monitor,
                fps=fps,
                latency_ms=avg_latency_ms,
                img_size=img_size,
                alert_flash=event is not None,
            )

            if writer is not None:
                writer.write(vis)

            if display:
                cv2.imshow("Toplens AI Demo - RT-DETR CCTV Pipeline", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if max_frames > 0 and processed >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    if processed > 0:
        avg_ms = (total_infer_sec / processed) * 1000.0
        infer_fps = 1000.0 / max(1e-6, avg_ms)
        print(
            f"\n[SUMMARY] Processed {processed} frames | Avg inference: {avg_ms:.1f} ms "
            f"({infer_fps:.2f} FPS) | Raw zone hits: {zone_monitor.raw_zone_hits} | "
            f"Confirmed alerts: {zone_monitor.total_alerts}"
        )
        if save_output:
            print(f"[SUMMARY] Annotated video saved to: {output_path}")
        if zone_monitor.total_alerts > 0:
            print(f"[SUMMARY] Alert log saved to: {zone_monitor.log_csv}")


if __name__ == "__main__":
    main()
