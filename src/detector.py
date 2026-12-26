"""Unified RT-DETR object detector wrapper (PyTorch backend; ONNX-ready for Phase 4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    """Single object detection in original frame pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    class_id: int
    label: str

    @property
    def footpoint(self) -> tuple[int, int]:
        """Bottom-center point (more accurate than box center for CCTV floor zones)."""
        return ((self.x1 + self.x2) // 2, self.y2)

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)


class RTDETRDetector:
    """Hugging Face RT-DETR detector tuned for CPU-only inference."""

    def __init__(
        self,
        model_name: str = "PekingU/rtdetr_r18vd",
        backend: str = "pytorch",
        device: str = "cpu",
        num_threads: int = 8,
        img_size: int = 640,
        conf_threshold: float = 0.45,
        target_classes: Iterable[str] | None = None,
        onnx_path: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.backend = backend.lower()
        self.device = device
        self.num_threads = num_threads
        self.img_size = int(img_size)
        self.conf_threshold = float(conf_threshold)
        self.target_classes = {c.lower() for c in target_classes} if target_classes else set()
        self.onnx_path = onnx_path

        if self.backend == "pytorch":
            self._init_pytorch()
        elif self.backend == "onnx":
            self._init_onnx()
        else:
            raise ValueError(f"Unsupported backend '{backend}'. Expected 'pytorch' or 'onnx'.")

    def _init_pytorch(self) -> None:
        import torch
        from transformers import AutoImageProcessor, RTDetrForObjectDetection

        self._torch = torch
        if self.device == "cpu" and self.num_threads > 0:
            torch.set_num_threads(self.num_threads)

        print(f"[INFO] Loading {self.model_name} (backend=pytorch, device={self.device}) ...")
        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        self.model = RTDetrForObjectDetection.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def _init_onnx(self) -> None:
        from pathlib import Path

        import onnxruntime as ort
        from transformers import AutoConfig, AutoImageProcessor

        if not self.onnx_path:
            raise ValueError("onnx_path must be provided when backend='onnx'.")
        onnx_file = Path(self.onnx_path)
        if not onnx_file.exists():
            raise FileNotFoundError(
                f"ONNX model not found: {onnx_file}\n"
                f"Export it first with: python scripts/export_onnx.py --img-size {self.img_size}"
            )

        print(f"[INFO] Loading {onnx_file} (backend=onnx, threads={self.num_threads}) ...")
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.num_threads > 0:
            sess_opts.intra_op_num_threads = self.num_threads

        self.session = ort.InferenceSession(
            str(onnx_file),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.onnx_input_name = self.session.get_inputs()[0].name
        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        config = AutoConfig.from_pretrained(self.model_name)
        self.id2label = {int(k): v for k, v in config.id2label.items()}

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Run object detection on a single BGR OpenCV frame."""
        if self.backend == "pytorch":
            return self._predict_pytorch(frame_bgr)
        if self.backend == "onnx":
            return self._predict_onnx(frame_bgr)
        raise NotImplementedError(f"Backend '{self.backend}' is not implemented.")

    def _predict_onnx(self, frame_bgr: np.ndarray) -> list[Detection]:
        height, width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        inputs = self.processor(
            images=frame_rgb,
            size={"height": self.img_size, "width": self.img_size},
            return_tensors="np",
        )
        pixel_values = inputs["pixel_values"].astype(np.float32)

        logits, pred_boxes = self.session.run(None, {self.onnx_input_name: pixel_values})
        # Remove batch dimension: (num_queries, num_classes) and (num_queries, 4)
        logits = logits[0]
        pred_boxes = pred_boxes[0]

        # Stable sigmoid for multi-label RT-DETR class logits
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
        class_ids = np.argmax(probs, axis=-1)
        scores = np.max(probs, axis=-1)

        detections: list[Detection] = []
        for box, score, class_id in zip(pred_boxes, scores, class_ids):
            if float(score) < self.conf_threshold:
                continue

            cid = int(class_id)
            label_name = self.id2label.get(cid, str(cid))
            if self.target_classes and label_name.lower() not in self.target_classes:
                continue

            cx, cy, bw, bh = box
            x1 = int(round((cx - bw / 2.0) * width))
            y1 = int(round((cy - bh / 2.0) * height))
            x2 = int(round((cx + bw / 2.0) * width))
            y2 = int(round((cy + bh / 2.0) * height))
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))

            detections.append(
                Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    score=float(score),
                    class_id=cid,
                    label=label_name,
                )
            )

        return detections

    def _predict_pytorch(self, frame_bgr: np.ndarray) -> list[Detection]:
        torch = self._torch
        height, width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        inputs = self.processor(
            images=frame_rgb,
            size={"height": self.img_size, "width": self.img_size},
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor([(height, width)], device=self.device)
        results = self.processor.post_process_object_detection(
            outputs,
            target_sizes=target_sizes,
            threshold=self.conf_threshold,
        )[0]

        detections: list[Detection] = []
        boxes = results["boxes"].cpu().numpy()
        scores = results["scores"].cpu().numpy()
        labels = results["labels"].cpu().numpy()

        for box, score, class_id in zip(boxes, scores, labels):
            cid = int(class_id)
            label_name = self.id2label.get(cid, str(cid))
            if self.target_classes and label_name.lower() not in self.target_classes:
                continue

            x1, y1, x2, y2 = (int(round(v)) for v in box)
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))

            detections.append(
                Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    score=float(score),
                    class_id=cid,
                    label=label_name,
                )
            )

        return detections
