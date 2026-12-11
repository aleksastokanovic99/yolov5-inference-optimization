#pragma once

#include <opencv2/core.hpp>

// Parameters of the letterbox transform, needed later to map boxes
// from the 640x640 network space back to the original image.
struct LetterboxInfo {
    float scale;  // resize factor applied to the original image
    int padX;     // pixels of padding added on the left
    int padY;     // pixels of padding added on the top
};

// Resize keeping aspect ratio, then pad to (size x size) with gray (114).
// Same as YOLOv5's letterbox() with auto=False.
cv::Mat letterbox(const cv::Mat& bgr, int size, LetterboxInfo& info);

// Convert a letterboxed BGR uint8 image (HWC) into a float tensor (CHW, RGB, [0,1])
// written into `dst`, which must hold 3 * H * W floats.
void toChwRgbFloat(const cv::Mat& bgr, float* dst);
