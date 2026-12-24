#include <opencv2/opencv.hpp>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <iostream>

std::vector<float> computeCostVolume(const cv::Mat& leftImg, const cv::Mat& rightImg, int maxDisparity = 32, int blockSize = 5) {
    int H = leftImg.rows;
    int W = leftImg.cols;
    int half = blockSize / 2;
    std::vector<float> costVolume(H * W * maxDisparity, 0.0f);

    for (int d = 0; d < maxDisparity; ++d) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float sad = 0.0f;
                for (int dy = -half; dy <= half; ++dy) {
                    int ny = std::clamp(y + dy, 0, H - 1);
                    for (int dx = -half; dx <= half; ++dx) {
                        int nx = std::clamp(x + dx, 0, W - 1);
                        float lVal = static_cast<float>(leftImg.at<uchar>(ny, nx));
                        float rVal = (nx - d >= 0) ? static_cast<float>(rightImg.at<uchar>(ny, nx - d)) : 0.0f;
                        sad += std::abs(lVal - rVal);
                    }
                }
                costVolume[(y * W + x) * maxDisparity + d] = sad;
            }
        }
    }

    return costVolume;
}

std::vector<float> aggregatePath(const std::vector<float>& costVolume, int H, int W, int D, int dy, int dx, float P1, float P2) {
    std::vector<float> L(H * W * D, 0.0f);
    const float INF = std::numeric_limits<float>::infinity();

    int yStart = (dy >= 0) ? 0 : H - 1;
    int yEnd = (dy >= 0) ? H : -1;
    int yStep = (dy >= 0) ? 1 : -1;

    int xStart = (dx >= 0) ? 0 : W - 1;
    int xEnd = (dx >= 0) ? W : -1;
    int xStep = (dx >= 0) ? 1 : -1;

    for (int y = yStart; y != yEnd; y += yStep) {
        for (int x = xStart; x != xEnd; x += xStep) {
            int prevY = y - dy;
            int prevX = x - dx;
            int idx = (y * W + x) * D;

            if (prevY < 0 || prevY >= H || prevX < 0 || prevX >= W) {
                for (int d = 0; d < D; ++d) {
                    L[idx + d] = costVolume[idx + d];
                }
                continue;
            }

            int prevIdx = (prevY * W + prevX) * D;
            float minPrev = INF;
            for (int d = 0; d < D; ++d) {
                if (L[prevIdx + d] < minPrev) {
                    minPrev = L[prevIdx + d];
                }
            }

            for (int d = 0; d < D; ++d) {
                float c0 = L[prevIdx + d];
                float c1 = (d > 0) ? (L[prevIdx + d - 1] + P1) : INF;
                float c2 = (d < D - 1) ? (L[prevIdx + d + 1] + P1) : INF;
                float c3 = minPrev + P2;

                float minTransition = std::min({c0, c1, c2, c3});
                L[idx + d] = costVolume[idx + d] + minTransition - minPrev;
            }
        }
    }

    return L;
}

cv::Mat sgbcDisparity(const cv::Mat& leftImg, const cv::Mat& rightImg, int maxDisparity = 32, int blockSize = 5, float smoothnessP1 = 10.0f, float smoothnessP2 = 120.0f) {
    int H = leftImg.rows;
    int W = leftImg.cols;

    std::vector<float> costVolume = computeCostVolume(leftImg, rightImg, maxDisparity, blockSize);
    std::vector<float> aggregatedCost(H * W * maxDisparity, 0.0f);

    std::vector<std::pair<int, int>> directions = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}};
    for (const auto& dir : directions) {
        std::vector<float> L = aggregatePath(costVolume, H, W, maxDisparity, dir.first, dir.second, smoothnessP1, smoothnessP2);
        for (size_t i = 0; i < aggregatedCost.size(); ++i) {
            aggregatedCost[i] += L[i];
        }
    }

    cv::Mat disparityMap(H, W, CV_32FC1);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int idx = (y * W + x) * maxDisparity;
            int bestD = 0;
            float bestCost = aggregatedCost[idx];
            for (int d = 1; d < maxDisparity; ++d) {
                if (aggregatedCost[idx + d] < bestCost) {
                    bestCost = aggregatedCost[idx + d];
                    bestD = d;
                }
            }
            disparityMap.at<float>(y, x) = static_cast<float>(bestD);
        }
    }

    return disparityMap;
}

int main() {
    cv::Mat left = cv::imread("left.png", cv::IMREAD_GRAYSCALE);
    cv::Mat right = cv::imread("right.png", cv::IMREAD_GRAYSCALE);

    if (left.empty() || right.empty()) {
        left = cv::Mat::zeros(100, 120, CV_8UC1);
        right = cv::Mat::zeros(100, 120, CV_8UC1);
        left(cv::Rect(50, 30, 40, 40)).setTo(200);
        right(cv::Rect(40, 30, 40, 40)).setTo(200);
    }

    cv::Mat disp = sgbcDisparity(left, right, 32, 5, 10.0f, 120.0f);

    cv::Mat dispVis;
    cv::normalize(disp, dispVis, 0, 255, cv::NORM_MINMAX, CV_8UC1);
    cv::imwrite("sgbc_disparity.png", dispVis);

    return 0;
}
