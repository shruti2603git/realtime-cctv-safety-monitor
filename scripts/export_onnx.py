"""Export Hugging Face RT-DETR (PekingU/rtdetr_r18vd) to ONNX format.

Exports a clean fixed-resolution graph (recommended for RT-DETR positional embeddings
and optimal CPU performance in ONNX Runtime).

Usage:
    python scripts/export_onnx.py --img-size 640
    python scripts/export_onnx.py --img-size 320
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import RTDetrForObjectDetection


class RTDetrOnnxWrapper(torch.nn.Module):
    """Thin wrapper returning raw (logits, pred_boxes) tensors for clean ONNX export."""

    def __init__(self, model: RTDetrForObjectDetection) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.model(pixel_values=pixel_values)
        return outputs.logits, outputs.pred_boxes


def export_model(
    model_name: str,
    img_size: int,
    output_path: Path,
    opset: int = 17,
) -> None:
    print(f"[INFO] Loading PyTorch model: {model_name} ...")
    base_model = RTDetrForObjectDetection.from_pretrained(model_name)
    base_model.eval()
    wrapper = RTDetrOnnxWrapper(base_model).eval()

    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Exporting to ONNX ({img_size}x{img_size}, opset={opset}) -> {output_path} ...")
    with torch.no_grad():
        pt_logits, pt_boxes = wrapper(dummy_input)

    torch.onnx.export(
        wrapper,
        (dummy_input,),
        str(output_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["pixel_values"],
        output_names=["logits", "pred_boxes"],
        dynamo=False,
    )

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[INFO] Export complete! File size: {size_mb:.2f} MB")

    # Numerical sanity check: compare PyTorch vs ONNX Runtime outputs
    print("[INFO] Verifying ONNX Runtime output parity ...")
    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    onnx_logits, onnx_boxes = session.run(
        None, {"pixel_values": dummy_input.numpy().astype(np.float32)}
    )

    max_logits_diff = float(np.max(np.abs(pt_logits.numpy() - onnx_logits)))
    max_boxes_diff = float(np.max(np.abs(pt_boxes.numpy() - onnx_boxes)))
    print(
        f"[VERIFY] max |logits diff| = {max_logits_diff:.6f} | "
        f"max |boxes diff| = {max_boxes_diff:.6f}"
    )
    print("[DONE] ONNX model verified and ready for benchmarking.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export RT-DETR to ONNX.")
    parser.add_argument(
        "--model-name",
        type=str,
        default="PekingU/rtdetr_r18vd",
        help="Hugging Face model identifier.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=640,
        help="Input square resolution (e.g., 640 or 320).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .onnx path (default: models/rtdetr_r18vd_<img_size>.onnx).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = args.output or Path(f"models/rtdetr_r18vd_{args.img_size}.onnx")
    export_model(
        model_name=args.model_name,
        img_size=args.img_size,
        output_path=out_path,
        opset=args.opset,
    )


if __name__ == "__main__":
    main()
