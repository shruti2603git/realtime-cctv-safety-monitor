"""Extract frames from a CCTV video and apply realistic Albumentations augmentations.

Simulates common real-world IP/CCTV camera conditions:
  - Low-light / exposure shifts (evening shifts, shadows)
  - Motion blur (moving people / forklifts / camera vibration)
  - Sensor noise & compression artifacts (low-bitrate RTSP streams)
  - Horizontal flip (mirrored camera angles)

Usage:
    python scripts/extract_and_augment.py --video data/sample_videos/warehouse.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def build_cctv_augmentations():
    """Return a dict of named Albumentations pipelines simulating CCTV artifacts."""
    try:
        import albumentations as A
    except ImportError as exc:
        raise ImportError(
            "albumentations is required for this script. "
            "Install it with: pip install albumentations"
        ) from exc

    return {
        "low_light": A.Compose(
            [
                A.RandomBrightnessContrast(
                    brightness_limit=(-0.35, -0.15),
                    contrast_limit=(-0.2, 0.1),
                    p=1.0,
                )
            ]
        ),
        "motion_blur": A.Compose([A.MotionBlur(blur_limit=(5, 9), p=1.0)]),
        "sensor_noise": A.Compose(
            [
                A.GaussNoise(p=1.0),
                A.ImageCompression(quality_range=(30, 55), p=1.0),
            ]
        ),
        "horizontal_flip": A.Compose([A.HorizontalFlip(p=1.0)]),
    }


def extract_frames(
    video_path: Path, output_dir: Path, step: int = 30, max_frames: int = 10
) -> list[Path]:
    """Extract evenly spaced frames from a video file."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    frame_idx = 0

    while len(saved_paths) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step == 0:
            out_path = raw_dir / f"frame_{frame_idx:05d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved_paths.append(out_path)

        frame_idx += 1

    cap.release()
    return saved_paths


def label_tile(image: np.ndarray, title: str, width: int = 420) -> np.ndarray:
    """Resize image to a consistent tile width and add a clean title banner."""
    h, w = image.shape[:2]
    new_h = int(h * (width / w))
    tile = cv2.resize(image, (width, new_h), interpolation=cv2.INTER_AREA)

    banner_h = 34
    canvas = np.zeros((new_h + banner_h, width, 3), dtype=np.uint8)
    canvas[banner_h:, :] = tile
    cv2.putText(
        canvas,
        title,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def create_comparison_grid(
    frame_bgr: np.ndarray,
    augmented_map: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    """Save a 2x2 or horizontal comparison grid for documentation/README."""
    tiles = [label_tile(frame_bgr, "Original Frame")]
    for name, aug_bgr in augmented_map.items():
        tiles.append(label_tile(aug_bgr, name.replace("_", " ").title()))

    # Pad to even count if needed for a 2-row grid
    while len(tiles) % 2 != 0:
        tiles.append(np.zeros_like(tiles[0]))

    half = len(tiles) // 2
    row_top = np.hstack(tiles[:half])
    row_bot = np.hstack(tiles[half:])
    grid = np.vstack([row_top, row_bot])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract CCTV frames and generate Albumentations augmentations."
    )
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Path to input CCTV video file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/augmented_samples"),
        help="Directory to save extracted frames, augmented images, and grid.",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=30,
        help="Extract 1 frame every N frames.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=10,
        help="Maximum number of raw frames to extract.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipelines = build_cctv_augmentations()

    print(f"[INFO] Extracting up to {args.max_frames} frames from {args.video} ...")
    raw_paths = extract_frames(
        video_path=args.video,
        output_dir=args.output_dir,
        step=args.step,
        max_frames=args.max_frames,
    )
    if not raw_paths:
        raise RuntimeError("No frames were extracted. Check the input video.")

    print(f"[INFO] Saved {len(raw_paths)} raw frames to {args.output_dir / 'raw'}")

    aug_dir = args.output_dir / "augmented"
    aug_dir.mkdir(parents=True, exist_ok=True)

    # Augment every extracted frame and save a comparison grid for the first frame
    for idx, frame_path in enumerate(raw_paths):
        frame_bgr = cv2.imread(str(frame_path))
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        augmented_bgr_map: dict[str, np.ndarray] = {}
        for aug_name, pipeline in pipelines.items():
            aug_rgb = pipeline(image=frame_rgb)["image"]
            aug_bgr = cv2.cvtColor(aug_rgb, cv2.COLOR_RGB2BGR)
            augmented_bgr_map[aug_name] = aug_bgr

            out_file = aug_dir / f"{frame_path.stem}_{aug_name}.jpg"
            cv2.imwrite(str(out_file), aug_bgr)

        if idx == 0:
            grid_path = args.output_dir / "comparison_grid.jpg"
            create_comparison_grid(frame_bgr, augmented_bgr_map, grid_path)
            print(f"[INFO] Saved README comparison grid to {grid_path}")

    print("[DONE] Augmentation complete.")


if __name__ == "__main__":
    main()
