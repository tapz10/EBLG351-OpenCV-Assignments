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

static Mat kendiBlokEslesme(const Mat& sol, const Mat& sag, int numDisp, int blockSize) {
    int h = sol.rows;
    int w = sol.cols;
    int r = blockSize / 2;
    Mat disp = Mat::zeros(h, w, CV_8U);

    for (int y = r; y < h - r; ++y) {
        uchar* dRow = disp.ptr<uchar>(y);
        for (int x = r + numDisp; x < w - r; ++x) {
            int enIyiMaliyet = 1e9;
            int enIyiD = 0;

            for (int d = 0; d < numDisp; ++d) {
                int maliyet = 0;
                for (int dy = -r; dy <= r; ++dy) {
                    const uchar* lRow = sol.ptr<uchar>(y + dy);
                    const uchar* rRow = sag.ptr<uchar>(y + dy);
                    for (int dx = -r; dx <= r; ++dx) {
                        maliyet += std::abs(static_cast<int>(lRow[x + dx]) - static_cast<int>(rRow[x - d + dx]));
                    }
                }
                if (maliyet < enIyiMaliyet) {
                    enIyiMaliyet = maliyet;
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

    Mat dispHaritasi = kendiBlokEslesme(solGri, sagGri, numDisp, blockSize);
    Mat dispRenkli;
    applyColorMap(dispHaritasi, dispRenkli, COLORMAP_JET);

    imwrite("blok_fark_gri.bmp", dispHaritasi);
    imwrite("blok_fark_renkli.bmp", dispRenkli);

    cout << "Blok eslestirme fark haritalari kaydedildi: blok_fark_gri.bmp ve blok_fark_renkli.bmp" << endl;
    return 0;
}
