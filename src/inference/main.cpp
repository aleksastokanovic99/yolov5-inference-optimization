// YOLOv5 inference on a single image with ONNX Runtime.
//
// Usage: ./yolo_detect [model.onnx] [image] [output.jpg] [threads]

#include "postprocess.hpp"
#include "preprocess.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgcodecs.hpp>

#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

namespace {
constexpr int kInputSize = 640;
}

int main(int argc, char* argv[]) {
    const std::string modelPath = (argc > 1) ? argv[1] : "models/yolov5_fp32.onnx";
    const std::string imagePath = (argc > 2) ? argv[2] : "third_party/yolov5/data/images/bus.jpg";
    const std::string outPath   = (argc > 3) ? argv[3] : "results/detections.jpg";
    const int threads           = (argc > 4) ? std::stoi(argv[4]) : 4;

    try {
        // --- Load image ---
        const cv::Mat image = cv::imread(imagePath);
        if (image.empty()) {
            std::cerr << "Cannot read image: " << imagePath << "\n";
            return 1;
        }

        // --- Preprocess ---
        LetterboxInfo lb{};
        const cv::Mat boxed = letterbox(image, kInputSize, lb);
        cv::imwrite("results/debug_letterbox.jpg", boxed);  // visual sanity check

        std::vector<float> input(3 * kInputSize * kInputSize);
        toChwRgbFloat(boxed, input.data());

        // --- Session (same setup as the smoke test) ---
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "yolo_detect");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(threads);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        Ort::Session session(env, modelPath.c_str(), opts);

        Ort::AllocatorWithDefaultOptions allocator;
        auto inName  = session.GetInputNameAllocated(0, allocator);
        auto outName = session.GetOutputNameAllocated(0, allocator);
        const char* inputNames[]  = {inName.get()};
        const char* outputNames[] = {outName.get()};

        // --- Run ---
        const std::vector<int64_t> inShape = {1, 3, kInputSize, kInputSize};
        auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
            memInfo, input.data(), input.size(), inShape.data(), inShape.size());

        auto outputs = session.Run(Ort::RunOptions{nullptr}, inputNames, &inputTensor, 1,
                                   outputNames, 1);

        // --- Raw output: [1, N, 85], row = cx, cy, w, h, obj, 80 class scores ---
        const auto outShape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        const int numCandidates = static_cast<int>(outShape[1]);
        const int rowSize       = static_cast<int>(outShape[2]);
        const float* out = outputs[0].GetTensorData<float>();

        const auto dets = postprocess(out, numCandidates, rowSize, lb, image.size());

        std::cout << "Image " << image.cols << "x" << image.rows << ", scale " << lb.scale
                  << ", pad (" << lb.padX << ", " << lb.padY << ")\n"
                  << dets.size() << " detections:\n";
        for (const auto& d : dets) {
            std::printf("  %-14s %.2f  [x=%.0f y=%.0f w=%.0f h=%.0f]\n", kCocoNames[d.classId],
                        d.score, d.box.x, d.box.y, d.box.width, d.box.height);
        }

        cv::Mat annotated = image.clone();
        drawDetections(annotated, dets);
        cv::imwrite(outPath, annotated);
        std::cout << "Saved " << outPath << "\n";

    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
