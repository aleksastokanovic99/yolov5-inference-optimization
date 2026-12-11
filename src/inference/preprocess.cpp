#include "preprocess.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

cv::Mat letterbox(const cv::Mat& bgr, int size, LetterboxInfo& info) {
    // Scale so the longer side becomes `size` (the shorter one ends up <= size)
    const float scale = std::min(static_cast<float>(size) / bgr.cols,
                                 static_cast<float>(size) / bgr.rows);
    const int newW = static_cast<int>(std::round(bgr.cols * scale));
    const int newH = static_cast<int>(std::round(bgr.rows * scale));

    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);

    // Split the padding evenly between both sides (the image stays centered)
    const int padW = size - newW;
    const int padH = size - newH;
    const int left = padW / 2;
    const int top  = padH / 2;

    cv::Mat out;
    cv::copyMakeBorder(resized, out, top, padH - top, left, padW - left,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    info = {scale, left, top};
    return out;
}

void toChwRgbFloat(const cv::Mat& bgr, float* dst) {
    const int h = bgr.rows;
    const int w = bgr.cols;
    const size_t planeSize = static_cast<size_t>(h) * w;

    // uint8 [0,255] -> float [0,1] (still interleaved HWC: B G R B G R ...)
    cv::Mat f32;
    bgr.convertTo(f32, CV_32FC3, 1.0 / 255.0);

    // Zero-copy trick: three cv::Mat headers that point directly into `dst`.
    // The tensor is RGB planar, so plane 0 = R, 1 = G, 2 = B.
    // cv::split writes channel i of the input into planes[i], so we order the
    // headers as {B, G, R} -> BGR->RGB swap and HWC->CHW happen in one pass.
    cv::Mat planes[3] = {
        cv::Mat(h, w, CV_32FC1, dst + 2 * planeSize),  // B -> plane 2
        cv::Mat(h, w, CV_32FC1, dst + 1 * planeSize),  // G -> plane 1
        cv::Mat(h, w, CV_32FC1, dst + 0 * planeSize),  // R -> plane 0
    };
    cv::split(f32, planes);
}
