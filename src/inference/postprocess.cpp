#include "postprocess.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdio>

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    // Overlap rectangle: the max of the left/top edges, the min of the right/bottom edges
    const float x1 = std::max(a.x, b.x);
    const float y1 = std::max(a.y, b.y);
    const float x2 = std::min(a.x + a.width, b.x + b.width);
    const float y2 = std::min(a.y + a.height, b.y + b.height);

    // Negative width/height means no overlap -> clamp to 0
    const float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    const float uni   = a.area() + b.area() - inter;
    return (uni > 0.0f) ? inter / uni : 0.0f;
}

// Each row of `output` (length rowSize = 85):
//   [0] cx  [1] cy  [2] w  [3] h   -> box center + size, in 640x640 letterboxed pixels
//   [4] objectness                 -> "is there an object here?"   (already sigmoid'ed)
//   [5..84] class scores           -> "which class is it?"         (already sigmoid'ed)
std::vector<Detection> postprocess(const float* output, int numCandidates, int rowSize,
                                   const LetterboxInfo& lb, const cv::Size& originalSize,
                                   float confThreshold, float iouThreshold) {
    const float imgW = static_cast<float>(originalSize.width);
    const float imgH = static_cast<float>(originalSize.height);

    // ---- 1. Decode + confidence filter --------------------------------------
    std::vector<Detection> candidates;
    for (int i = 0; i < numCandidates; ++i) {
        const float* r = output + static_cast<size_t>(i) * rowSize;

        // Early reject: final score = obj * cls <= obj, so a low objectness can
        // never produce a valid box. Skips the 80-class scan for ~99% of rows.
        const float obj = r[4];
        if (obj < confThreshold) continue;

        const float* cls = r + 5;
        const float* best = std::max_element(cls, r + rowSize);
        const float score = obj * *best;
        if (score < confThreshold) continue;

        // Center format (cx, cy, w, h) -> top-left corner, then undo the letterbox:
        // subtract the padding, divide by the resize factor.
        const float x1 = (r[0] - r[2] * 0.5f - lb.padX) / lb.scale;
        const float y1 = (r[1] - r[3] * 0.5f - lb.padY) / lb.scale;
        const float x2 = (r[0] + r[2] * 0.5f - lb.padX) / lb.scale;
        const float y2 = (r[1] + r[3] * 0.5f - lb.padY) / lb.scale;

        // Clip to the image (boxes can stick out into the padding area)
        const float cx1 = std::clamp(x1, 0.0f, imgW);
        const float cy1 = std::clamp(y1, 0.0f, imgH);
        const float cx2 = std::clamp(x2, 0.0f, imgW);
        const float cy2 = std::clamp(y2, 0.0f, imgH);

        candidates.push_back({cv::Rect2f(cx1, cy1, cx2 - cx1, cy2 - cy1), score,
                              static_cast<int>(best - cls)});
    }

    // ---- 2. Greedy per-class NMS --------------------------------------------
    // Highest score first: the best box of each object survives, the overlapping
    // duplicates (same object seen by neighbouring cells / other anchors) are removed.
    std::sort(candidates.begin(), candidates.end(),
              [](const Detection& a, const Detection& b) { return a.score > b.score; });

    std::vector<Detection> result;
    std::vector<bool> suppressed(candidates.size(), false);
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) continue;
        result.push_back(candidates[i]);

        for (size_t j = i + 1; j < candidates.size(); ++j) {
            if (suppressed[j] || candidates[j].classId != candidates[i].classId) continue;
            if (iou(candidates[i].box, candidates[j].box) > iouThreshold) suppressed[j] = true;
        }
    }
    // O(n^2) in the number of candidates that passed the threshold (~100 here,
    // not 25200) - that is why filtering happens before NMS.
    return result;
}

void drawDetections(cv::Mat& image, const std::vector<Detection>& dets) {
    for (const auto& d : dets) {
        // Deterministic color per class
        const cv::Scalar color((d.classId * 67) % 256, (d.classId * 131) % 256, (d.classId * 199) % 256);
        cv::rectangle(image, d.box, color, 2);

        char label[64];
        std::snprintf(label, sizeof(label), "%s %.2f", kCocoNames[d.classId], d.score);
        int baseline = 0;
        const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.6, 1, &baseline);
        const cv::Point tl(static_cast<int>(d.box.x), std::max(static_cast<int>(d.box.y), ts.height + 4));
        cv::rectangle(image, tl - cv::Point(0, ts.height + 4), tl + cv::Point(ts.width, 0), color, cv::FILLED);
        cv::putText(image, label, tl - cv::Point(0, 3), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(255, 255, 255), 1);
    }
}

const char* const kCocoNames[80] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"};
