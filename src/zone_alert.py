"""Restricted-zone intrusion monitor with temporal persistence & CSV alert logging."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.detector import Detection


@dataclass
class AlertEvent:
    """Confirmed intrusion alert saved for false-alert analysis and VLM verification."""

    timestamp: str
    frame_id: int
    zone_name: str
    label: str
    confidence: float
    consecutive_frames: int
    snapshot_path: str


class ZoneAlertMonitor:
    """Checks detections against a normalized polygon zone and filters transient noise."""

    CSV_HEADERS = [
        "timestamp",
        "frame_id",
        "zone_name",
        "label",
        "confidence",
        "consecutive_frames",
        "snapshot_path",
        "manual_label",     # For Phase 3 false-alert analysis: TP / FP
        "vlm_description",  # For Phase 5 SmolVLM scene understanding
    ]

    def __init__(
        self,
        polygon_normalized: Sequence[Sequence[float]],
        zone_name: str = "Restricted_Zone_A",
        enabled: bool = True,
        min_consecutive_frames: int = 5,
        cooldown_seconds: float = 3.0,
        output_dir: str | Path = "outputs/alerts",
        log_csv: str | Path = "outputs/alerts/alerts_log.csv",
    ) -> None:
        self.polygon_normalized = [tuple(map(float, pt)) for pt in polygon_normalized]
        self.zone_name = zone_name
        self.enabled = enabled
        self.min_consecutive_frames = max(1, int(min_consecutive_frames))
        self.cooldown_seconds = float(cooldown_seconds)
        self.output_dir = Path(output_dir)
        self.log_csv = Path(log_csv)

        self._consecutive_hits = 0
        self._last_alert_ts = -1e9
        self.total_alerts = 0
        self.raw_zone_hits = 0

        if self.enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.log_csv.parent.mkdir(parents=True, exist_ok=True)
            if not self.log_csv.exists():
                with self.log_csv.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(self.CSV_HEADERS)

    def get_polygon_px(self, frame_width: int, frame_height: int) -> np.ndarray:
        """Convert normalized polygon coordinates into pixel int32 array."""
        pts = [
            [int(round(x * frame_width)), int(round(y * frame_height))]
            for x, y in self.polygon_normalized
        ]
        return np.array(pts, dtype=np.int32)

    def find_intruders(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
    ) -> list[Detection]:
        """Return detections whose footpoint falls inside the restricted zone."""
        if not self.enabled or len(self.polygon_normalized) < 3:
            return []

        polygon = self.get_polygon_px(frame_width, frame_height)
        intruders: list[Detection] = []
        for det in detections:
            inside = cv2.pointPolygonTest(polygon, det.footpoint, False)
            if inside >= 0:
                intruders.append(det)
        return intruders

    def update(
        self,
        frame_bgr: np.ndarray,
        intruders: list[Detection],
        frame_id: int,
        stream_time_sec: float,
    ) -> AlertEvent | None:
        """Update temporal filter and log a confirmed alert if threshold & cooldown pass."""
        if not self.enabled:
            return None

        if intruders:
            self.raw_zone_hits += 1
            self._consecutive_hits += 1
        else:
            self._consecutive_hits = 0
            return None

        if self._consecutive_hits < self.min_consecutive_frames:
            return None

        if (stream_time_sec - self._last_alert_ts) < self.cooldown_seconds:
            return None

        best = max(intruders, key=lambda d: d.score)
        timestamp_str = datetime.now().isoformat(timespec="seconds")
        snapshot_name = f"alert_f{frame_id:06d}_{best.label}.jpg"
        snapshot_path = self.output_dir / snapshot_name
        cv2.imwrite(str(snapshot_path), frame_bgr)

        event = AlertEvent(
            timestamp=timestamp_str,
            frame_id=frame_id,
            zone_name=self.zone_name,
            label=best.label,
            confidence=round(best.score, 4),
            consecutive_frames=self._consecutive_hits,
            snapshot_path=str(snapshot_path).replace("\\", "/"),
        )

        with self.log_csv.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    event.timestamp,
                    event.frame_id,
                    event.zone_name,
                    event.label,
                    event.confidence,
                    event.consecutive_frames,
                    event.snapshot_path,
                    "",  # manual_label (to fill in Phase 3)
                    "",  # vlm_description (to fill in Phase 5)
                ]
            )

        self._last_alert_ts = stream_time_sec
        self.total_alerts += 1
        return event

    @property
    def active_streak(self) -> int:
        return self._consecutive_hits
