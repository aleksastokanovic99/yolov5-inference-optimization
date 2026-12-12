#!/usr/bin/env bash
# Export YOLOv5s (COCO, 80 classes) from PyTorch to ONNX, then build the INT8 model.
#
# Usage (from repo root): models/export.sh
# Requires: third_party/yolov5 clone + venv with its requirements, onnx, onnxruntime.
#
# Output:
#   models/yolov5s.pt          PyTorch weights (downloaded by export.py on first run)
#   models/yolov5_fp32.onnx    FP32, dynamic batch/height/width, opset 17
#   models/yolov5_int8.onnx    INT8 static QDQ (needs data/coco128, see README)
set -euo pipefail
cd "$(dirname "$0")/.."
source venv/bin/activate
ROOT=$(pwd)

# 1. PyTorch -> ONNX. --dynamic: batch, H and W are symbolic, so the same file serves
#    batch 1/4/8 benchmarks. No --simplify: we keep the graph as exported.
(cd third_party/yolov5 && python export.py --weights "$ROOT/models/yolov5s.pt" \
    --include onnx --dynamic --imgsz 640 --opset 17)
mv models/yolov5s.onnx models/yolov5_fp32.onnx
echo "Exported models/yolov5_fp32.onnx"

# 2. FP32 -> INT8 (static post-training quantization, 100 calibration images)
if [ -d data/coco128/images/train2017 ]; then
    python models/quantize.py --model models/yolov5_fp32.onnx --output models/yolov5_int8.onnx
else
    echo "data/coco128 not found - skipping INT8 quantization"
fi
