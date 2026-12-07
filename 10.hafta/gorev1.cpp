#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <opencv2/opencv.hpp>

using namespace cv;
using std::cerr;
using std::cout;
using std::endl;
using std::max;
using std::min;
using std::string;
using std::vector;

static Mat ilkDoluGoruntu(const vector<string>& adaylar, int bayrak) {
    for (const auto& yol : adaylar) {
        Mat m = imread(yol, bayrak);
        if (!m.empty()) {
            return m;
        }
    }
    return Mat();
}

static Mat blokEslesmeSAD(const Mat& sol, const Mat& sag, int numDisp, int blockSize) {
    int h = sol.rows;
    int w = sol.cols;
    int rBlock = blockSize / 2;
    Mat disp = Mat::zeros(h, w, CV_8U);

    for (int y = rBlock; y < h - rBlock; ++y) {
        uchar* dRow = disp.ptr<uchar>(y);
        for (int x = rBlock + numDisp; x < w - rBlock; ++x) {
            int enIyiMaliyet = 1e9;
            int enIyiD = 0;

            for (int d = 0; d < numDisp; ++d) {
                int sad = 0;
                for (int dy = -rBlock; dy <= rBlock; ++dy) {
                    const uchar* lPtr = sol.ptr<uchar>(y + dy);
                    const uchar* rPtr = sag.ptr<uchar>(y + dy);
                    for (int dx = -rBlock; dx <= rBlock; ++dx) {
                        sad += std::abs(static_cast<int>(lPtr[x + dx]) - static_cast<int>(rPtr[x - d + dx]));
                    }
                }
                if (sad < enIyiMaliyet) {
                    enIyiMaliyet = sad;
                    enIyiD = d;
                }
            }
            dRow[x] = static_cast<uchar>((enIyiD * 255) / max(1, numDisp - 1));
        }
    }
    return disp;
}

static Mat sgbcFarkHaritasi(const Mat& sol, const Mat& sag, int numDisp, int blockSize, int p1, int p2) {
    int h = sol.rows;
    int w = sol.cols;
    int rBlock = blockSize / 2;

    vector<float> maliyet(static_cast<size_t>(h) * w * numDisp, 1e6f);

    auto idx3 = [w, numDisp](int y, int x, int d) -> size_t {
        return (static_cast<size_t>(y) * w + x) * numDisp + d;
    };

    for (int y = rBlock; y < h - rBlock; ++y) {
        for (int x = rBlock + numDisp; x < w - rBlock; ++x) {
            for (int d = 0; d < numDisp; ++d) {
                int sad = 0;
                for (int dy = -rBlock; dy <= rBlock; ++dy) {
                    const uchar* lPtr = sol.ptr<uchar>(y + dy);
                    const uchar* rPtr = sag.ptr<uchar>(y + dy);
                    for (int dx = -rBlock; dx <= rBlock; ++dx) {
                        sad += std::abs(static_cast<int>(lPtr[x + dx]) - static_cast<int>(rPtr[x - d + dx]));
                    }
                }
                maliyet[idx3(y, x, d)] = static_cast<float>(sad);
            }
        }
    }

    vector<float> toplam(maliyet.size(), 0.0f);
    vector<float> onceki(numDisp, 0.0f);
    vector<float> simdi(numDisp, 0.0f);

    for (int y = rBlock; y < h - rBlock; ++y) {
        std::fill(onceki.begin(), onceki.end(), 0.0f);
        for (int x = rBlock + numDisp; x < w - rBlock; ++x) {
            float minOnceki = *std::min_element(onceki.begin(), onceki.end());
            for (int d = 0; d < numDisp; ++d) {
                float c0 = onceki[d];
                float c1 = (d > 0) ? (onceki[d - 1] + static_cast<float>(p1)) : 1e9f;
                float c2 = (d + 1 < numDisp) ? (onceki[d + 1] + static_cast<float>(p1)) : 1e9f;
                float c3 = minOnceki + static_cast<float>(p2);
                float minYol = min(min(c0, c1), min(c2, c3)) - minOnceki;
                simdi[d] = maliyet[idx3(y, x, d)] + minYol;
                toplam[idx3(y, x, d)] += simdi[d];
            }
            onceki = simdi;
        }
    }

    for (int y = rBlock; y < h - rBlock; ++y) {
        std::fill(onceki.begin(), onceki.end(), 0.0f);
        for (int x = w - rBlock - 1; x >= rBlock + numDisp; --x) {
            float minOnceki = *std::min_element(onceki.begin(), onceki.end());
            for (int d = 0; d < numDisp; ++d) {
                float c0 = onceki[d];
                float c1 = (d > 0) ? (onceki[d - 1] + static_cast<float>(p1)) : 1e9f;
                float c2 = (d + 1 < numDisp) ? (onceki[d + 1] + static_cast<float>(p1)) : 1e9f;
                float c3 = minOnceki + static_cast<float>(p2);
                float minYol = min(min(c0, c1), min(c2, c3)) - minOnceki;
                simdi[d] = maliyet[idx3(y, x, d)] + minYol;
                toplam[idx3(y, x, d)] += simdi[d];
            }
            onceki = simdi;
        }
    }

    Mat disp = Mat::zeros(h, w, CV_8U);
    for (int y = rBlock; y < h - rBlock; ++y) {
        uchar* dRow = disp.ptr<uchar>(y);
        for (int x = rBlock + numDisp; x < w - rBlock; ++x) {
            int enIyiD = 0;
            float enDusk = toplam[idx3(y, x, 0)];
            for (int d = 1; d < numDisp; ++d) {
                if (toplam[idx3(y, x, d)] < enDusk) {
                    enDusk = toplam[idx3(y, x, d)];
                    enIyiD = d;
                }
            }
            dRow[x] = static_cast<uchar>((enIyiD * 255) / max(1, numDisp - 1));
        }
    }
    return disp;
}

int main() {
    vector<string> solAdaylar = {
        "/Users/tapz/Desktop/scene1.row3.col1.ppm",
        "scene1.row3.col1.ppm",
        "tsukuba/scene1.row3.col1.ppm",
        "im1.ppm",
        "1.ppm"
    };
    vector<string> sagAdaylar = {
        "/Users/tapz/Desktop/scene1.row3.col3.ppm",
        "scene1.row3.col3.ppm",
        "tsukuba/scene1.row3.col3.ppm",
        "im3.ppm",
        "3.ppm"
    };

    Mat solRenkli = ilkDoluGoruntu(solAdaylar, IMREAD_COLOR);
    Mat sagRenkli = ilkDoluGoruntu(sagAdaylar, IMREAD_COLOR);

    if (solRenkli.empty() || sagRenkli.empty()) {
        cerr << "1. ve 3. Tsukuba goruntuleri bulunamadi!" << endl;
        return -1;
    }

    Mat solGri, sagGri;
    cvtColor(solRenkli, solGri, COLOR_BGR2GRAY);
    cvtColor(sagRenkli, sagGri, COLOR_BGR2GRAY);

    const int numDisp = 32;
    const int blockSize = 9;

    Mat dispBM = blokEslesmeSAD(solGri, sagGri, numDisp, blockSize);
    Mat dispBMColor;
    applyColorMap(dispBM, dispBMColor, COLORMAP_JET);
    imwrite("fark_bm_gri.bmp", dispBM);
    imwrite("fark_bm_renkli.bmp", dispBMColor);

    Mat dispSGBM = sgbcFarkHaritasi(solGri, sagGri, numDisp, blockSize, 120, 900);
    Mat dispSGBMColor;
    applyColorMap(dispSGBM, dispSGBMColor, COLORMAP_JET);
    imwrite("fark_sgbm_gri.bmp", dispSGBM);
    imwrite("fark_sgbm_renkli.bmp", dispSGBMColor);

    cout << "Fark haritalari kaydedildi: fark_bm_renkli.bmp ve fark_sgbm_renkli.bmp" << endl;
    return 0;
}
