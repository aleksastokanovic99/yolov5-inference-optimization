// End-to-end YOLOv5 benchmark: measures preprocess / inference / postprocess separately.
//
// Usage:
//   ./yolo_benchmark --model models/yolov5_fp32.onnx --image bus.jpg
//                    --batch 1 --threads 4 --iters 100 --warmup 10 [--csv results/bench.csv]
//
// With --batch N the same image is replicated N times: the content does not matter
// for timing, only the tensor shape does.

#include "detector.hpp"
#include "postprocess.hpp"
#include "preprocess.hpp"

#include <opencv2/imgcodecs.hpp>
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr int kInputSize = 640;

using Clock = std::chrono::steady_clock;

double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Stats {
    double mean, p50, p95, p99;
};

// Nearest-rank percentile on a sorted copy
Stats computeStats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto pct = [&](double p) {
        const size_t idx = static_cast<size_t>(p / 100.0 * (v.size() - 1) + 0.5);
        return v[std::min(idx, v.size() - 1)];
    };
    const double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    return {mean, pct(50), pct(95), pct(99)};
}

// Peak resident set size of this process (Linux reports ru_maxrss in KiB)
double peakRssMb() {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss / 1024.0;
}

// Minimal "--key value" parser
std::map<std::string, std::string> parseArgs(int argc, char* argv[]) {
    std::map<std::string, std::string> args = {
        {"model", "models/yolov5_fp32.onnx"},
        {"image", "third_party/yolov5/data/images/bus.jpg"},
        {"batch", "1"}, {"threads", "4"}, {"iters", "100"}, {"warmup", "10"}, {"csv", ""},
    };
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string key = argv[i];
        if (key.rfind("--", 0) != 0 || !args.count(key.substr(2))) {
            throw std::runtime_error("Unknown argument: " + key);
        }
        args[key.substr(2)] = argv[i + 1];
    }
    return args;
}

void appendCsv(const std::string& path, const std::string& model, int batch, int threads, int iters,
               const Stats& pre, const Stats& inf, const Stats& post, const Stats& e2e,
               double throughput, double rssMb) {
    const bool exists = std::ifstream(path).good();
    std::ofstream f(path, std::ios::app);
    if (!exists) {
        f << "model,batch,threads,iters,"
             "pre_p50_ms,infer_mean_ms,infer_p50_ms,infer_p95_ms,infer_p99_ms,post_p50_ms,"
             "e2e_mean_ms,e2e_p50_ms,e2e_p95_ms,e2e_p99_ms,throughput_img_s,peak_rss_mb\n";
    }
    char line[512];
    std::snprintf(line, sizeof(line),
                  "%s,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.1f\n",
                  model.c_str(), batch, threads, iters, pre.p50, inf.mean, inf.p50, inf.p95, inf.p99,
                  post.p50, e2e.mean, e2e.p50, e2e.p95, e2e.p99, throughput, rssMb);
    f << line;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const auto args = parseArgs(argc, argv);
        const std::string modelPath = args.at("model");
        const int batch   = std::stoi(args.at("batch"));
        const int threads = std::stoi(args.at("threads"));
        const int iters   = std::stoi(args.at("iters"));
        const int warmup  = std::stoi(args.at("warmup"));

        const cv::Mat image = cv::imread(args.at("image"));
        if (image.empty()) throw std::runtime_error("Cannot read image: " + args.at("image"));

        YoloDetector detector(modelPath, threads);

        // One contiguous buffer for the whole batch: [batch, 3, 640, 640].
        // Allocated once, outside the timed loop - a real pipeline would reuse it too.
        const size_t imageFloats = 3 * kInputSize * kInputSize;
        std::vector<float> input(batch * imageFloats);
        std::vector<LetterboxInfo> lbs(batch);

        std::vector<double> tPre, tInf, tPost, tE2e;
        size_t totalDetections = 0;

        for (int it = 0; it < warmup + iters; ++it) {
            // 1. Preprocess every image of the batch into its slot of the buffer
            auto t0 = Clock::now();
            for (int b = 0; b < batch; ++b) {
                const cv::Mat boxed = letterbox(image, kInputSize, lbs[b]);
                toChwRgbFloat(boxed, input.data() + b * imageFloats);
            }
            const double pre = msSince(t0);

            // 2. Inference: one Run() call for the whole batch
            t0 = Clock::now();
            Ort::Value output = detector.infer(input.data(), batch, kInputSize);
            const double inf = msSince(t0);

            // 3. Postprocess each image's slice of the output [batch, N, 85]
            t0 = Clock::now();
            const auto shape = output.GetTensorTypeAndShapeInfo().GetShape();
            const int numCandidates = static_cast<int>(shape[1]);
            const int rowSize       = static_cast<int>(shape[2]);
            const float* out = output.GetTensorData<float>();
            size_t dets = 0;
            for (int b = 0; b < batch; ++b) {
                dets += postprocess(out + static_cast<size_t>(b) * numCandidates * rowSize,
                                    numCandidates, rowSize, lbs[b], image.size()).size();
            }
            const double post = msSince(t0);

            if (it < warmup) continue;  // first runs: allocations, cache warm-up, lazy init
            tPre.push_back(pre);
            tInf.push_back(inf);
            tPost.push_back(post);
            tE2e.push_back(pre + inf + post);
            totalDetections += dets;
        }

        const Stats pre = computeStats(tPre), inf = computeStats(tInf);
        const Stats post = computeStats(tPost), e2e = computeStats(tE2e);
        const double totalSec = std::accumulate(tE2e.begin(), tE2e.end(), 0.0) / 1000.0;
        const double throughput = static_cast<double>(batch) * iters / totalSec;
        const double rss = peakRssMb();

        std::printf("model=%s batch=%d threads=%d iters=%d (+%d warmup)\n", modelPath.c_str(), batch,
                    threads, iters, warmup);
        std::printf("detections per image: %.1f\n",
                    static_cast<double>(totalDetections) / (static_cast<double>(iters) * batch));
        std::printf("%-12s %9s %9s %9s %9s   (ms per batch)\n", "stage", "mean", "p50", "p95", "p99");
        auto row = [](const char* name, const Stats& s) {
            std::printf("%-12s %9.2f %9.2f %9.2f %9.2f\n", name, s.mean, s.p50, s.p95, s.p99);
        };
        row("preprocess", pre);
        row("inference", inf);
        row("postprocess", post);
        row("end-to-end", e2e);
        std::printf("throughput:  %.2f img/s   (%.2f ms per image)\n", throughput, 1000.0 / throughput);
        std::printf("peak RSS:    %.1f MB\n", rss);

        if (!args.at("csv").empty()) {
            appendCsv(args.at("csv"), modelPath, batch, threads, iters, pre, inf, post, e2e,
                      throughput, rss);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
