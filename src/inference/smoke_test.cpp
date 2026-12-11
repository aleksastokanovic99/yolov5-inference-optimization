// Smoke test: load an ONNX model with ONNX Runtime, print its inputs/outputs,
// run it on random data and measure latency.
//
// Usage: ./ort_smoke_test [model.onnx] [threads] [iterations]

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

std::string shapeToString(const std::vector<int64_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        s += (shape[i] < 0) ? "dyn" : std::to_string(shape[i]);  // -1 = dynamic dim
        if (i + 1 < shape.size()) s += ", ";
    }
    return s + "]";
}

double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    const size_t idx = static_cast<size_t>(p / 100.0 * (v.size() - 1));
    return v[idx];
}

}  // namespace

int main(int argc, char* argv[]) {
    const std::string modelPath = (argc > 1) ? argv[1] : "models/yolov5_fp32.onnx";
    const int threads           = (argc > 2) ? std::stoi(argv[2]) : 4;
    const int iterations        = (argc > 3) ? std::stoi(argv[3]) : 100;
    const int warmup            = 10;

    try {
        // 1. Environment + session options
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "smoke_test");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(threads);  // threads used inside one operator (e.g. a Conv)
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);  // fusions etc.

        // 2. Load the model
        Ort::Session session(env, modelPath.c_str(), opts);
        Ort::AllocatorWithDefaultOptions allocator;

        // 3. Inspect input
        auto inName = session.GetInputNameAllocated(0, allocator);
        auto inTypeInfo = session.GetInputTypeInfo(0);  // must stay alive while we use inInfo
        auto inInfo = inTypeInfo.GetTensorTypeAndShapeInfo();
        std::vector<int64_t> inShape = inInfo.GetShape();

        // 4. Inspect output
        auto outName = session.GetOutputNameAllocated(0, allocator);
        auto outTypeInfo = session.GetOutputTypeInfo(0);
        auto outInfo = outTypeInfo.GetTensorTypeAndShapeInfo();

        std::cout << "Model:   " << modelPath << "\n"
                  << "Input:   " << inName.get() << " " << shapeToString(inShape) << "\n"
                  << "Output:  " << outName.get() << " " << shapeToString(outInfo.GetShape()) << "\n"
                  << "Threads: " << threads << "\n\n";

        // 5. Replace dynamic dims with concrete values: batch=1, 640x640
        const std::vector<int64_t> fallback = {1, 3, 640, 640};
        for (size_t i = 0; i < inShape.size(); ++i)
            if (inShape[i] < 0) inShape[i] = fallback[i];

        const size_t numElements = std::accumulate(inShape.begin(), inShape.end(),
                                                   size_t{1}, std::multiplies<size_t>());

        // 6. Random input data in [0, 1) - like a normalized image
        std::vector<float> input(numElements);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        for (auto& x : input) x = dist(rng);

        // 7. Wrap our buffer as an ORT tensor (no copy - ORT reads our memory directly)
        Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
            memInfo, input.data(), input.size(), inShape.data(), inShape.size());

        const char* inputNames[]  = {inName.get()};
        const char* outputNames[] = {outName.get()};

        auto runOnce = [&]() {
            return session.Run(Ort::RunOptions{nullptr}, inputNames, &inputTensor, 1, outputNames, 1);
        };

        // 8. Warmup - first runs are slower (memory allocation, caches, lazy init)
        for (int i = 0; i < warmup; ++i) runOnce();

        // 9. Timed runs
        std::vector<double> latenciesMs;
        latenciesMs.reserve(iterations);
        std::vector<Ort::Value> outputs;
        for (int i = 0; i < iterations; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            outputs = runOnce();
            const auto t1 = std::chrono::steady_clock::now();
            latenciesMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        // 10. Results
        const auto outShape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        const double mean = std::accumulate(latenciesMs.begin(), latenciesMs.end(), 0.0) / iterations;

        std::cout << "Actual output shape: " << shapeToString(outShape) << "\n"
                  << "Iterations: " << iterations << " (+" << warmup << " warmup)\n"
                  << "Latency mean: " << mean << " ms\n"
                  << "Latency p50:  " << percentile(latenciesMs, 50) << " ms\n"
                  << "Latency p95:  " << percentile(latenciesMs, 95) << " ms\n"
                  << "Latency p99:  " << percentile(latenciesMs, 99) << " ms\n"
                  << "Throughput:   " << 1000.0 / mean << " img/s\n";

    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
