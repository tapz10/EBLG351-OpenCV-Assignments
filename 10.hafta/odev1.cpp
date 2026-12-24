#include <opencv2/opencv.hpp>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <limits>

cv::Mat computeSparseStereo(const cv::Mat& leftImg, const cv::Mat& rightImg, const cv::Mat& edges, int maxDisparity = 32, int blockSize = 5) {
    int H = leftImg.rows;
    int W = leftImg.cols;
    int half = blockSize / 2;
    cv::Mat disparity = cv::Mat::zeros(H, W, CV_32FC1);

    for (int y = half; y < H - half; ++y) {
        for (int x = half; x < W - half; ++x) {
            if (edges.at<uchar>(y, x) == 0) {
                continue;
            }

            int bestD = 0;
            float minSAD = std::numeric_limits<float>::infinity();

            for (int d = 0; d < maxDisparity; ++d) {
                if (x - d - half < 0) {
                    break;
                }

                float sad = 0.0f;
                for (int dy = -half; dy <= half; ++dy) {
                    for (int dx = -half; dx <= half; ++dx) {
                        float lVal = static_cast<float>(leftImg.at<uchar>(y + dy, x + dx));
                        float rVal = static_cast<float>(rightImg.at<uchar>(y + dy, x - d + dx));
                        sad += std::abs(lVal - rVal);
                    }
                }

                if (sad < minSAD) {
                    minSAD = sad;
                    bestD = d;
                }
            }

            disparity.at<float>(y, x) = static_cast<float>(bestD);
        }
    }

    return disparity;
}

cv::Mat computeDenseStereo(const cv::Mat& leftImg, const cv::Mat& rightImg, int maxDisparity = 32, int blockSize = 5) {
    int H = leftImg.rows;
    int W = leftImg.cols;
    int half = blockSize / 2;
    cv::Mat disparity = cv::Mat::zeros(H, W, CV_32FC1);

    for (int y = half; y < H - half; ++y) {
        for (int x = half; x < W - half; ++x) {
            int bestD = 0;
            float minSAD = std::numeric_limits<float>::infinity();

            for (int d = 0; d < maxDisparity; ++d) {
                if (x - d - half < 0) {
                    break;
                }

                float sad = 0.0f;
                for (int dy = -half; dy <= half; ++dy) {
                    for (int dx = -half; dx <= half; ++dx) {
                        float lVal = static_cast<float>(leftImg.at<uchar>(y + dy, x + dx));
                        float rVal = static_cast<float>(rightImg.at<uchar>(y + dy, x - d + dx));
                        sad += std::abs(lVal - rVal);
                    }
                }

                if (sad < minSAD) {
                    minSAD = sad;
                    bestD = d;
                }
            }

            disparity.at<float>(y, x) = static_cast<float>(bestD);
        }
    }

    return disparity;
}

int main() {
    cv::Mat left = cv::imread("left.png", cv::IMREAD_GRAYSCALE);
    cv::Mat right = cv::imread("right.png", cv::IMREAD_GRAYSCALE);

    if (left.empty() || right.empty()) {
        left = cv::Mat::zeros(120, 160, CV_8UC1);
        right = cv::Mat::zeros(120, 160, CV_8UC1);
        left(cv::Rect(60, 35, 50, 50)).setTo(200);
        right(cv::Rect(48, 35, 50, 50)).setTo(200);
    }

    cv::Mat edges;
    cv::Canny(left, edges, 50, 150);

    int maxDisparity = 32;
    int blockSize = 5;

    auto t1 = std::chrono::high_resolution_clock::now();
    cv::Mat sparseDisp = computeSparseStereo(left, right, edges, maxDisparity, blockSize);
    auto t2 = std::chrono::high_resolution_clock::now();
    double sparseMs = std::chrono::duration<double, std::milli>(t2 - t1).count();

    auto t3 = std::chrono::high_resolution_clock::now();
    cv::Mat denseDisp = computeDenseStereo(left, right, maxDisparity, blockSize);
    auto t4 = std::chrono::high_resolution_clock::now();
    double denseMs = std::chrono::duration<double, std::milli>(t4 - t3).count();

    int edgeCount = 0;
    double absDiffSum = 0.0;
    for (int y = 0; y < left.rows; ++y) {
        for (int x = 0; x < left.cols; ++x) {
            if (edges.at<uchar>(y, x) > 0) {
                edgeCount++;
                absDiffSum += std::abs(sparseDisp.at<float>(y, x) - denseDisp.at<float>(y, x));
            }
        }
    }

    double maeOnEdges = (edgeCount > 0) ? (absDiffSum / edgeCount) : 0.0;

    std::cout << "Kenar Piksel Sayisi: " << edgeCount << " / " << (left.rows * left.cols) << "\n";
    std::cout << "Seyrek (Sparse) Stereo Suresi: " << sparseMs << " ms\n";
    std::cout << "Yogun (Dense) Stereo Suresi  : " << denseMs << " ms\n";
    std::cout << "Hizlanma Orani               : " << (denseMs / std::max(sparseMs, 1e-6)) << "x\n";
    std::cout << "Kenarlarda MAE Farki         : " << maeOnEdges << "\n";

    cv::Mat sparseVis, denseVis;
    cv::normalize(sparseDisp, sparseVis, 0, 255, cv::NORM_MINMAX, CV_8UC1);
    cv::normalize(denseDisp, denseVis, 0, 255, cv::NORM_MINMAX, CV_8UC1);

    cv::imwrite("edges.png", edges);
    cv::imwrite("sparse_disparity.png", sparseVis);
    cv::imwrite("dense_disparity.png", denseVis);

    return 0;
}
