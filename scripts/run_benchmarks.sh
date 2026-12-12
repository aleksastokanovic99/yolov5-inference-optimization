#!/usr/bin/env bash
# Run the full benchmark sweep for one model and write a CSV.
#
# Usage: scripts/run_benchmarks.sh [model.onnx] [out.csv]
#   default: models/yolov5_fp32.onnx -> results/bench_fp32.csv
#
# Close other heavy programs first: on WSL the Windows host shares the CPU.
set -euo pipefail

MODEL=${1:-models/yolov5_fp32.onnx}
CSV=${2:-results/bench_fp32.csv}
BIN=./build/yolo_benchmark

rm -f "$CSV"

echo "== Thread sweep (batch 1) =="
for t in 1 2 4 6 8 12; do
    $BIN --model "$MODEL" --batch 1 --threads "$t" --iters 100 --csv "$CSV" | grep -E "threads|inference|throughput"
done

echo "== Batch sweep (6 threads = physical cores) =="
for b in 1 4 8; do
    $BIN --model "$MODEL" --batch "$b" --threads 6 --iters 50 --csv "$CSV" | grep -E "threads|inference|throughput"
done

echo "Results written to $CSV"
