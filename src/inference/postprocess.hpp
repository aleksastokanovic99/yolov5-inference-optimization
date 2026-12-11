#pragma once

#include "preprocess.hpp"

#include <opencv2/core.hpp>

#include <vector>

struct Detection {
    cv::Rect2f box;  // x, y, width, height in ORIGINAL image pixels
    float score;     // objectness * class score
    int classId;     // COCO class index 0..79
};

// Decode the raw YOLOv5 output [numCandidates x rowSize] into detections in
// original-image coordinates, then apply per-class NMS.
std::vector<Detection> postprocess(const float* output, int numCandidates, int rowSize,
                                   const LetterboxInfo& lb, const cv::Size& originalSize,
                                   float confThreshold = 0.25f, float iouThreshold = 0.45f);

// Intersection over Union of two boxes, in [0, 1].
float iou(const cv::Rect2f& a, const cv::Rect2f& b);

// Draw boxes + "label score" on the image.
void drawDetections(cv::Mat& image, const std::vector<Detection>& dets);

// COCO class names, index = classId
extern const char* const kCocoNames[80];
