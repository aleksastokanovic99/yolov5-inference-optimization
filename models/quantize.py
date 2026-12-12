"""INT8 static post-training quantization of the YOLOv5 ONNX model with ONNX Runtime.

Usage (from repo root, venv active):
    python models/quantize.py --calib-dir data/coco128/images/train2017 \
        --output models/yolov5_int8.onnx [--num 100] [--method minmax|entropy|percentile] [--conv-only]

Steps:
  1. Pre-process: shape inference + graph optimization (recommended by ORT before quantizing)
  2. Calibration: run ~100 real images through the FP32 model, record activation ranges
  3. Quantize: insert QuantizeLinear/DequantizeLinear (QDQ) pairs with the computed scales;
     weights INT8 per output channel, activations UINT8 per tensor.
  The Detect head (/model.24/*) except its three 1x1 Convs stays FP32: its final Concat mixes
  pixel coordinates (0..640) and probabilities (0..1), which one 8-bit scale cannot represent.
"""

import argparse
import os
import random
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

INPUT_SIZE = 640


def letterbox(bgr: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """Same transform as src/inference/preprocess.cpp: calibration must see what inference sees."""
    h, w = bgr.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = size - new_w, size - new_h
    left, top = pad_w // 2, pad_h // 2
    return cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left,
                              cv2.BORDER_CONSTANT, value=(114, 114, 114))


def to_tensor(bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 HWC -> RGB float32 NCHW in [0, 1]."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return chw[np.newaxis]  # add batch dim


class YoloCalibrationReader(CalibrationDataReader):
    """Feeds preprocessed calibration images to the quantizer, one at a time."""

    def __init__(self, image_paths, input_name):
        self.paths = list(image_paths)
        self.input_name = input_name
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.paths):
            return None
        img = cv2.imread(str(self.paths[self.idx]))
        self.idx += 1
        return {self.input_name: to_tensor(letterbox(img))}

    def rewind(self):
        self.idx = 0


def detect_head_nodes_to_exclude(model: onnx.ModelProto):
    """All nodes of the Detect layer except its Convs (those are safe and worth quantizing)."""
    return [n.name for n in model.graph.node
            if n.name.startswith("/model.24/") and n.op_type != "Conv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/yolov5_fp32.onnx")
    ap.add_argument("--output", default="models/yolov5_int8.onnx")
    ap.add_argument("--calib-dir", default="data/coco128/images/train2017")
    ap.add_argument("--num", type=int, default=100, help="number of calibration images")
    ap.add_argument("--method", default="minmax", choices=["minmax", "entropy", "percentile"])
    ap.add_argument("--conv-only", action="store_true",
                    help="quantize only Conv nodes (activations stay FP32 between Convs)")
    args = ap.parse_args()

    # 1. Pre-process (symbolic shape inference + ORT graph optimizations)
    prep_path = Path(args.model).with_name(Path(args.model).stem + "_prep.onnx")
    # skip_symbolic_shape: symbolic inference fails on the dynamic H/W grid ops of the Detect head
    quant_pre_process(args.model, str(prep_path), skip_symbolic_shape=True)
    model = onnx.load(str(prep_path))
    input_name = model.graph.input[0].name

    # 2. Calibration images (fixed seed -> reproducible model)
    paths = sorted(Path(args.calib_dir).glob("*.jpg"))
    random.Random(0).shuffle(paths)
    paths = paths[: args.num]
    print(f"Calibrating on {len(paths)} images from {args.calib_dir} ({args.method})")

    method = {"minmax": CalibrationMethod.MinMax,
              "entropy": CalibrationMethod.Entropy,
              "percentile": CalibrationMethod.Percentile}[args.method]

    exclude = detect_head_nodes_to_exclude(model)
    print(f"Excluding {len(exclude)} Detect-head nodes from quantization")

    # 3. Quantize
    quantize_static(
        model_input=str(prep_path),
        model_output=args.output,
        calibration_data_reader=YoloCalibrationReader(paths, input_name),
        quant_format=QuantFormat.QDQ,           # explicit Q/DQ nodes; ORT fuses them into int8 kernels
        activation_type=QuantType.QUInt8,       # activations: asymmetric uint8 (after SiLU mostly >= 0)
        weight_type=QuantType.QInt8,            # weights: symmetric int8
        per_channel=True,                       # one scale per output channel of each Conv
        calibrate_method=method,
        op_types_to_quantize=["Conv"] if args.conv_only else None,
        nodes_to_exclude=exclude,
    )
    os.remove(prep_path)

    fp32_mb = os.path.getsize(args.model) / 1e6
    int8_mb = os.path.getsize(args.output) / 1e6
    print(f"Saved {args.output}: {int8_mb:.1f} MB (FP32: {fp32_mb:.1f} MB, {fp32_mb / int8_mb:.1f}x smaller)")


if __name__ == "__main__":
    main()
