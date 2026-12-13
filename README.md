# YOLOv5 Inference Optimization on CPU (C++ / ONNX Runtime)

An end-to-end C++ inference pipeline for YOLOv5s built on ONNX Runtime, plus a study of what makes it fast or slow on a
desktop CPU: thread scaling, batching, INT8 post-training quantization with accuracy measured on the full COCO val2017
set, and a hand-optimized SGEMM kernel that walks from 0.3 to 157 GFLOPS one step at a time.

The project tries to measure before optimizing, check correctness before speed, and explain each result in terms of the hardware.

![Detections from the INT8 model](results/example_detections.jpg)

## Key results

| | FP32 | INT8 (final) |
|---|---|---|
| Model size | 29.0 MB | **8.3 MB** (3.5x smaller) |
| mAP@0.5 / mAP@0.5:0.95 (COCO val2017, 5000 images) | 0.565 / 0.371 | **0.557 / 0.360** (-0.8 / -1.1) |
| Inference latency p50, batch 1, 6 threads | 132 ms | **109 ms** (~1.2x faster) |
| Peak RSS, batch 1 | 198 MB | 166 MB |

- **The C++ pipeline is checked against the reference.** It produces the same detections and scores as the official YOLOv5 `detect.py`.
  Separately, the exported FP32 ONNX model reproduces the published yolov5s COCO mAP (0.565 / 0.371 against
  0.568 / 0.374), measured with the official `val.py` on ONNX Runtime.
- **INT8 accuracy: the first attempt lost 4.9 mAP points; the final model loses 0.8.** The cause was int16 saturation in the AVX2
  int8 kernel on a CPU without VNNI, fixed with `reduce_range`. The two most sensitive Convs stay in FP32.
  [Details below.](#int8-quantization-the-accuracy-bug-and-its-fix)
- **Batching does not raise throughput on this CPU.** Batch 1 already saturates the cores.
  [Details below.](#batching)
- **Hand-written SGEMM reaches 52 GFLOPS on one core**, about 87% of the theoretical FP32 peak. The biggest single gain
  (2x) came from fixing L1 cache-set aliasing with B-matrix packing. [Part 2](#part-2--hand-optimized-sgemm)

## Test setup

| | |
|---|---|
| CPU | AMD Ryzen 5 1600X (Zen 1): 6 cores / 12 threads, 2 CCX of 3 cores, AVX2 + FMA, **no AVX-512 / VNNI** |
| L1D / L2 / L3 | 32 KiB per core / 512 KiB per core / 8 MiB per CCX |
| OS | Ubuntu 24.04 on WSL2 (Windows host), ~7.6 GB RAM available to Linux |
| Toolchain | GCC 13.3, CMake, C++17, `-O3` (Release) |
| Libraries | ONNX Runtime 1.32.0 (prebuilt, CPU execution provider), OpenCV 4.6 |
| Model | YOLOv5s, COCO 80 classes, 640x640, ONNX opset 17, dynamic batch / height / width |

---

## Part 1 — Inference pipeline

### Architecture

```
image ──► preprocess ───────────────► ONNX Runtime session ──► postprocess ─────────────────► detections
          letterbox 640x640            YoloDetector::infer()     decode 25200 candidates
          BGR->RGB, /255, HWC->CHW     [N,3,640,640] -> [N,25200,85]   confidence filter
          (swap + transpose in one pass)                         undo letterbox, clip
                                                                 per-class greedy NMS
```

| Component | File | Notes |
|---|---|---|
| Preprocess | [`src/inference/preprocess.cpp`](src/inference/preprocess.cpp) | Aspect-preserving letterbox with gray (114) padding, as in YOLOv5 training. `convertTo` makes one float copy of the image. Then three `cv::Mat` headers point straight into the input tensor in {B,G,R} order, so a single `cv::split` does the channel swap and the HWC->CHW transpose in one pass, writing directly into the tensor. |
| Session wrapper | [`src/inference/detector.cpp`](src/inference/detector.cpp) | Owns `Ort::Env` and `Ort::Session`, wraps the caller's buffer as a tensor without copying. `ORT_ENABLE_ALL` graph optimizations (constant folding, Conv+activation fusion, QDQ fusion), intra-op threads configurable, inter-op = 1 because the graph has no useful parallel branches. |
| Postprocess | [`src/inference/postprocess.cpp`](src/inference/postprocess.cpp) | Each of the 25200 rows is `cx, cy, w, h, objectness, 80 class scores`. Early reject on objectness: since `score = obj * cls <= obj`, this skips the 80-class scan for over 99% of rows (measured: 99.0–99.97% on 22 images). Then argmax, undo the letterbox, clip, and per-class greedy NMS (own implementation, IoU 0.45). |
| Apps | [`src/inference/main.cpp`](src/inference/main.cpp), [`src/benchmark/benchmark.cpp`](src/benchmark/benchmark.cpp) | `yolo_detect` (one image to annotated image) and `yolo_benchmark`. Both link the same `yolo_core` static library, so the benchmark measures exactly the code that produces the detections. |

**Correctness check.** On `bus.jpg` and `zidane.jpg` the C++ pipeline gives the same detections, class IDs, scores
(to 2 decimals) and box coordinates as `detect.py` running the same ONNX model.

### Benchmark methodology

`yolo_benchmark` times each stage separately for every iteration:
- **Measured:** preprocess, inference and postprocess, reported as mean / p50 / p95 / p99 latency, throughput, and peak RSS
  (`getrusage`).
- **Run setup:** 10 warm-up iterations are discarded, then 100 timed iterations at batch 1 (50 for batch 4 / 8).
- **Excluded:** image decoding (`imread`), because it is I/O and not part of the inference pipeline.
- **Reference configuration:** 6 threads (one per physical core). On WSL the Windows host shares the CPU, and 6 threads
  gave the most stable timings.
- **FP32 vs INT8 comparisons:** the two models were run **interleaved**, so both saw the same system state.

### Where the time goes

FP32, batch 1, 6 threads, p50 per image:

| Stage | Time | Share |
|---|---|---|
| Preprocess (letterbox + tensor) | 2.3 ms | 1.7% |
| **Inference** | **132 ms** | **98%** |
| Postprocess (decode + NMS) | 0.46 ms | 0.3% |

The model is the bottleneck. Optimizing pre- or postprocessing further would not change end-to-end latency in a
measurable way, so the work below targets the model itself.

### Thread scaling

![Latency vs threads](results/latency_vs_threads.png)

| Threads | 1 | 2 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|
| FP32 p50 (ms) | 355 | 192 | 162 | 132 | 106 | 111 |
| INT8 p50 (ms) | 339 | 191 | 140 | 109 | 94 | 104 |

Scaling is far from linear: 6 threads give 2.7x, not 6x. There are three reasons:
- ONNX Runtime parallelizes *inside* each operator, so all threads synchronize after every one of ~200 nodes.
- The deeper layers work on 40x40 and 20x20 feature maps, which is too little work to split 6 ways.
- The large early convolutions are limited by memory bandwidth, not FLOPs.

Going beyond 6 threads uses SMT (two threads per core). The median sometimes improves a little, but tail latency gets
much worse (FP32 p95 at 12 threads: 179 ms against 144 ms at 6), because the threads compete with each other and with
the Windows host.

### Batching

![Throughput vs batch](results/throughput_vs_batch.png)

| Batch (6 threads) | 1 | 4 | 8 |
|---|---|---|---|
| FP32 throughput (img/s) | 7.4 | 7.4 | 7.5 |
| INT8 throughput (img/s) | 8.5 | 9.0 | 8.7 |
| FP32 batch latency p50 (ms) | 133 | 531 | 1036 |
| FP32 peak RSS (MB) | 197 | 375 | 602 |

**On this CPU batching costs latency and memory and gives no throughput.** A 640x640 image already holds enough work
per layer to keep 6 cores busy. The first convolution alone has 320x320 output positions. A larger batch only queues
more of the same work. The trade-off is different on a GPU: one image cannot fill thousands of cores, and batching also
spreads the fixed per-kernel launch cost over more images. For a real-time CPU deployment, batch 1 is the right choice.

### INT8 quantization: the accuracy bug and its fix

Script: [`models/quantize.py`](models/quantize.py). The settings:
- **Method:** static post-training quantization with ORT `quantize_static`, in QDQ format. ORT fuses the
  `DequantizeLinear -> Conv -> QuantizeLinear` patterns into int8 kernels when it loads the model.
- **Weights:** int8, per output channel.
- **Activations:** uint8, per tensor.
- **Calibration:** 100 COCO *train* images (coco128) with MinMax ranges, preprocessed exactly like the C++ pipeline.
  Accuracy is measured on the separate val2017 set.
- **Detect head:** kept in FP32. Its final `Concat` mixes pixel coordinates (0–640) and probabilities (0–1) in one
  tensor. A single 8-bit scale over 0–640 has a step of ~2.5, which would round every probability to 0.

Accuracy on the first 500 val2017 images:

| INT8 variant | mAP@0.5 | mAP@0.5:0.95 | Drop vs FP32 (mAP@0.5) |
|---|---|---|---|
| FP32 reference | 0.597 | 0.406 | — |
| MinMax (first attempt) | 0.534 | 0.346 | -6.3 |
| + `reduce_range` (7-bit weights) | 0.578 | 0.378 | -1.9 |
| **+ first Conv and Detect Convs in FP32 (final)** | **0.586** | **0.390** | **-1.1** |

The first attempt lost about 5 mAP points on the full set, much more than the usual 1–2 points for PTQ on a CNN. Ryzen
Zen 1 has no VNNI, so for u8 x s8 convolutions ORT's MLAS backend uses AVX2 `vpmaddubsw`. That instruction adds pairs
of u8 x s8 products into a **saturating int16**. With full-range operands a pair can reach 255 x 127 x 2 = 64770, well
above 32767, so the result is silently clipped. `reduce_range` limits the weights to 7 bits so the pair sum cannot
overflow. On its own it recovered two thirds of the lost accuracy, which supports the saturation explanation. Keeping
the most rounding-sensitive layers in FP32 recovered most of what was left: the first Conv, which sees raw pixels, and
the three Detect Convs, which produce the output logits. This cost about 1–2 ms.

Full val2017 (5000 images): FP32 **0.565 / 0.371**, MinMax INT8 0.516 / 0.323, final INT8 **0.557 / 0.360**.

**Why INT8 is only ~1.1–1.2x faster, not ~4x.**
- **Measured:** 1 thread gives FP32 ~370 ms against INT8 ~338 ms (1.1x). 6 threads give ~133 ms against ~109 ms (1.2x),
  measured interleaved.
- **Compute limit without VNNI:** the int8 multiply-add takes three AVX2 instructions (`vpmaddubsw`, `vpmaddwd`,
  `vpaddd`) for 32 products, while one FP32 FMA handles 8. That is only ~1.33x more multiply-adds per instruction.
  Quantize / dequantize steps and the layers that stay in FP32 then reduce the gain further.
- **Why the gain grows with threads:** all cores share memory bandwidth, so memory becomes the bottleneck as threads are
  added. INT8 activations are 4x smaller, which helps exactly there.
- **On other hardware:** a VNNI-capable CPU (Intel Cascade Lake+, AMD Zen 4+) does the multiply-add in one `vpdpbusd`,
  and a GPU with Tensor Cores goes further. The same model would gain much more on either.

Two smaller findings:
- **Quantizing only the Convs made the model slower than FP32** (151 ms against 132 ms). The SiLU activations between
  them stayed in FP32, so every layer paid a dequantize-requantize round trip over the whole activation tensor.
  Quantization pays off only when data stays int8 across long chains of operators.
- **Percentile and entropy calibration could not be tested.** ORT keeps every activation of all 100 calibration images
  in memory, the process exceeded ~6 GB, and it was OOM-killed on this machine.

---

## Part 2 — Hand-optimized SGEMM

GEMM is the core operation of CNN inference: ONNX Runtime lowers convolutions to matrix multiplies (im2col + GEMM).
[`src/gemm/gemm.cpp`](src/gemm/gemm.cpp) implements `C = A x B` for square row-major FP32 matrices, with one function per
optimization step. Every variant is checked against a double-precision reference (max relative error 1.5e-6). All
variants are compiled with `-O3 -march=native`, so each hand-written step has to beat the compiler's own
auto-vectorization, not an unoptimized build.

The theoretical FP32 peak of one Zen 1 core is 2 FMA pipes x 4 floats (128-bit) x 2 FLOP x ~3.7 GHz ≈ **59 GFLOPS**,
or ~350 GFLOPS on 6 cores.

![SGEMM GFLOPS per step](results/gemm_gflops.png)

| Step | GFLOPS (N=1024) | vs naive | What changed |
|---|---|---|---|
| naive (i-j-k) | 0.31 | 1x | Inner loop walks B down a column. |
| loop reorder (i-k-j) | 16.7 | 55x | Inner loop walks rows of B and C contiguously, so the compiler auto-vectorizes it with AVX2. |
| tiling 64x64 | 16.6 | 54x | Blocking for cache: no gain at this size (see below). |
| AVX2 + FMA 4x16 micro-kernel | 32.8 | 107x | 4x16 tile of C held in 8 YMM registers. Each B vector loaded is reused for 4 rows of A. |
| **+ packed B** | **51.9** | **169x** | Each 256x256 block of B is copied into contiguous 256x16 panels. **~87% of single-core peak.** |
| + OpenMP, 6 threads | 157 | 512x | Rows of C split across threads. Each thread packs its own B copy, so there are no barriers. |

What the numbers show:
- **Memory access order matters more than operation count.** The reorder step does exactly the same arithmetic as
  naive and runs 55x faster. The naive version is especially bad at N=1024: it runs at 0.31 GFLOPS here, against 2.3
  at N=256.
- **Powers of two hurt.** With N=1024 a row is exactly 4 KiB, so all the B rows the kernel reads map to the *same* L1
  cache set. The 32 KiB 8-way L1 can then hold only 8 of the 256 rows the kernel streams. Packing the B block into a
  contiguous buffer removes the aliasing and makes the kernel's reads sequential, and it doubled the throughput of the
  AVX2 kernel. BLIS, OpenBLAS and ORT's MLAS pack their operands for the same reason.
- **Tiling alone gave nothing at N=1024.** Matrix B is 4 MiB and fits in L3, so the reordered loop was already
  cache-friendly enough. Blocking pays off at larger sizes, and as the outer level of the AVX2 kernel.
- **Sharing data between threads has a cost.** The first OpenMP version shared one packed buffer. That needed two
  barriers per block and moved cache lines between the CPU's two CCX clusters, and it reached 130 GFLOPS. Giving each
  thread its own packed copy is more total work but needs no synchronization, and it reached 157 GFLOPS.
- **Multi-threaded results vary by ±30% between runs under WSL**, so no thread-scaling chart is published for GEMM.
  Single-thread results repeat within ~2%.

---

## Measurement notes

- **Run-to-run noise.** All measurements ran on WSL2, so the Windows host shares the CPU. Medians repeat within a few
  percent at ≤6 threads, while p95/p99 and SMT configurations are noisy.
- **Comparing variants.** FP32 and INT8 were benchmarked back to back in alternating order, and the conclusions are
  based on repeated runs rather than a single sweep.
- **Accuracy.** All accuracy numbers come from the official YOLOv5 `val.py` with the ONNX Runtime backend, conf 0.001,
  IoU 0.6, and 640x640 square letterbox.

## Build and reproduce

Requirements: CMake ≥ 3.16, a C++17 compiler, OpenCV (`libopencv-dev`), and the
[ONNX Runtime 1.32.0 Linux x64 release](https://github.com/microsoft/onnxruntime/releases) unpacked into
`third_party/onnxruntime/`. For the Python steps: a clone of [ultralytics/yolov5](https://github.com/ultralytics/yolov5)
in `third_party/yolov5` and a venv with its requirements plus `onnx` and `onnxruntime`.

```bash
# Build (Release by default)
cmake -S . -B build && cmake --build build -j

# Models: PyTorch -> ONNX FP32 -> INT8 (needs data/coco128 for calibration)
models/export.sh

# Run detection on one image
./build/yolo_detect models/yolov5_int8.onnx third_party/yolov5/data/images/bus.jpg out.jpg 6

# Benchmarks
./build/yolo_benchmark --model models/yolov5_fp32.onnx --batch 1 --threads 6 --iters 100
scripts/run_benchmarks.sh models/yolov5_fp32.onnx results/bench_fp32.csv
scripts/run_benchmarks.sh models/yolov5_int8.onnx results/bench_int8.csv

# Accuracy (COCO val2017 in data/coco, YOLO label format); 0 = all 5000 images
scripts/eval_map.sh 0 models/yolov5_fp32.onnx models/yolov5_int8.onnx

# GEMM
OMP_NUM_THREADS=6 ./build/gemm_bench 1024 5 --csv results/gemm.csv

# Plots
python scripts/plot_results.py
```

## Repository layout

```
├── CMakeLists.txt         yolo_core lib + yolo_detect, yolo_benchmark, ort_smoke_test, gemm_bench
├── models/                export.sh (PyTorch -> ONNX), quantize.py (INT8 PTQ); model files gitignored
├── src/inference/         preprocess, YoloDetector (ORT session), postprocess (decode + NMS), detect app
├── src/benchmark/         per-stage latency / throughput / memory benchmark
├── src/gemm/              SGEMM optimization steps + benchmark
├── scripts/               benchmark sweep, mAP evaluation, plotting
└── results/               CSV results, mAP outputs, plots
```

## Next steps

- **Per-operator profiling.** ORT's built-in profiler would break the INT8 runtime down into int8 convolutions, QDQ
  overhead and FP32 operators, and turn the explanation above into a direct measurement.
- **GPU path.** Run the same ONNX model through TensorRT (FP16 / INT8 with Tensor Cores) and compare batching
  behaviour, which should be the opposite of what this CPU shows.
- **GEMM baselines.** Add OpenBLAS as a library reference point, and write a CUDA version (naive, then shared-memory
  tiling).
- **Pipeline engineering.** Use ORT IO binding to reuse output buffers, try a static-shape export (constant-folded grid,
  simpler graph), and overlap preprocessing of frame *n+1* with inference of frame *n*.
- **Quantization.** Test percentile / entropy calibration on a machine with more RAM, and try quantization-aware
  training if the remaining 0.8 mAP gap matters for the application.
