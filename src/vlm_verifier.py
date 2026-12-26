"""Vision-Language Model (SmolVLM-256M-Instruct) scene verifier for alert frames.

Designed to run ONLY on confirmed alert snapshots (never every frame) so the
pipeline stays fast on a CPU-only 16 GB RAM laptop.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


DEFAULT_VLM_MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
DEFAULT_PROMPT = (
    "You are a warehouse CCTV safety assistant. In one concise sentence, describe "
    "what the person in this frame is doing and whether it looks like a real safety "
    "risk or a possible false alert."
)


class SmolVLMVerifier:
    """Lazy-loaded CPU-friendly VLM wrapper for alert-triggered scene understanding."""

    def __init__(
        self,
        model_name: str = DEFAULT_VLM_MODEL,
        device: str = "cpu",
        num_threads: int = 8,
        max_new_tokens: int = 64,
        prompt: str = DEFAULT_PROMPT,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.num_threads = num_threads
        self.max_new_tokens = max_new_tokens
        self.prompt = prompt

        self._loaded = False
        self._torch = None
        self.processor = None
        self.model = None

    def load(self) -> None:
        if self._loaded:
            return

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        if self.device == "cpu" and self.num_threads > 0:
            torch.set_num_threads(self.num_threads)

        print(f"[INFO] Loading VLM {self.model_name} (device={self.device}) ...")
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_name,
            dtype=torch.float32,
        )
        self.model.to(self.device)
        self.model.eval()
        self._loaded = True

    def describe_pil(self, image: Image.Image) -> tuple[str, float]:
        """Return (scene_description, inference_seconds) for a PIL image."""
        self.load()
        torch = self._torch

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]
        prompt_text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True
        )
        inputs = self.processor(
            text=prompt_text,
            images=[image],
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        t0 = time.perf_counter()
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        elapsed = time.perf_counter() - t0

        input_len = inputs["input_ids"].shape[1]
        trimmed_ids = generated_ids[:, input_len:]
        answer = self.processor.batch_decode(
            trimmed_ids, skip_special_tokens=True
        )[0].strip()
        return answer, elapsed

    def describe_frame(self, frame_bgr: np.ndarray) -> tuple[str, float]:
        """Return (scene_description, inference_seconds) for an OpenCV BGR frame."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return self.describe_pil(Image.fromarray(rgb))

    def describe_file(self, image_path: str | Path) -> tuple[str, float]:
        """Load an image file from disk and describe it."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Alert snapshot not found: {path}")
        image = Image.open(path).convert("RGB")
        return self.describe_pil(image)
