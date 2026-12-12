#pragma once

#include <onnxruntime_cxx_api.h>

#include <string>
#include <vector>

// Thin wrapper around an ONNX Runtime session for a YOLOv5 model.
// Owns the Env/Session and the input/output names; the caller owns the input buffer.
class YoloDetector {
public:
    YoloDetector(const std::string& modelPath, int intraOpThreads);

    // Run the model on `batch` images stored contiguously in `input`
    // (batch x 3 x size x size floats, CHW). Returns the raw output tensor
    // [batch, numCandidates, 85]. `input` is wrapped, not copied.
    Ort::Value infer(float* input, int batch, int size);

private:
    Ort::Env env_;
    Ort::Session session_{nullptr};
    std::string inputName_;
    std::string outputName_;
    Ort::MemoryInfo memInfo_;
};
