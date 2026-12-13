#!/usr/bin/env bash
# mAP evaluation on COCO val2017 with the official YOLOv5 val.py (ONNX Runtime backend).
#
# Usage: scripts/eval_map.sh [num_images] model1.onnx [model2.onnx ...]
#   num_images: 0 = all 5000, otherwise the first N images of val2017 (faster, for quick checks)
#
# Uses conf 0.001 / IoU 0.6 (standard mAP settings, NOT the 0.25 / 0.45 used for drawing).
# Results: results/map_<model>.txt (full set) or results/map_<model>_n<N>.txt (subset).
# Raw val.py output with live progress: data/val_runs/<model>.log  (tail -f it)
set -euo pipefail
cd "$(dirname "$0")/.."
source venv/bin/activate

N=$1; shift
ROOT=$(pwd)
DATA=$ROOT/scripts/coco_val.yaml

if [ "$N" -gt 0 ]; then
    # Subset: list of the first N images, same yaml otherwise
    head -n "$N" data/coco/val2017.txt > data/coco/val2017_sub.txt
    sed "s/^val: val2017.txt/val: val2017_sub.txt/" "$DATA" > data/coco/coco_val_sub.yaml
    DATA=$ROOT/data/coco/coco_val_sub.yaml
fi

mkdir -p data/val_runs
for MODEL in "$@"; do
    NAME=$(basename "$MODEL" .onnx)
    OUT=results/map_${NAME}.txt
    [ "$N" -gt 0 ] && OUT=results/map_${NAME}_n${N}.txt
    echo "=== $NAME ==="
    (cd third_party/yolov5 && python val.py --weights "$ROOT/$MODEL" --data "$DATA" \
        --img 640 --batch-size 1 --conf-thres 0.001 --iou-thres 0.6 --task val \
        --project "$ROOT/data/val_runs" --name "$NAME" --exist-ok) 2>&1 \
        | tee "data/val_runs/${NAME}.log" | sed -E 's/\x1b\[K/\n/g; s/\r/\n/g' | grep -E "^ +all |^Speed" \
        | { echo "      Class  Images  Instances  P  R  mAP50  mAP50-95"; cat; } | tee "$OUT"
done
