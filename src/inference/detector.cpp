#include "detector.hpp"

YoloDetector::YoloDetector(const std::string& modelPath, int intraOpThreads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "yolo"),
      memInfo_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(intraOpThreads);  // threads inside one operator (Conv, MatMul...)
    opts.SetInterOpNumThreads(1);               // YOLOv5 is a linear graph: no parallel branches to exploit
    opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);  // constant folding, fusions

    session_ = Ort::Session(env_, modelPath.c_str(), opts);

    Ort::AllocatorWithDefaultOptions allocator;
    inputName_  = session_.GetInputNameAllocated(0, allocator).get();
    outputName_ = session_.GetOutputNameAllocated(0, allocator).get();
}

Ort::Value YoloDetector::infer(float* input, int batch, int size) {
    const int64_t shape[4] = {batch, 3, size, size};
    const size_t count = static_cast<size_t>(batch) * 3 * size * size;
    Ort::Value tensor = Ort::Value::CreateTensor<float>(memInfo_, input, count, shape, 4);

    const char* inNames[]  = {inputName_.c_str()};
    const char* outNames[] = {outputName_.c_str()};
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, inNames, &tensor, 1, outNames, 1);
    return std::move(outputs[0]);
}
