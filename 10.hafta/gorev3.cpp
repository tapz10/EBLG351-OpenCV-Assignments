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

using BlokMaliyetFn = double (*)(const Mat&, const Mat&, int, int, int, int);

static Mat ilkDoluGoruntu(const vector<string>& adaylar, int bayrak) {
    for (const auto& yol : adaylar) {
        Mat m = imread(yol, bayrak);
        if (!m.empty()) {
            return m;
        }
    }
    return Mat();
}

static double maliyetSAD(const Mat& sol, const Mat& sag, int xSol, int ySol, int d, int r) {
    double toplam = 0.0;
    for (int dy = -r; dy <= r; ++dy) {
        const uchar* lRow = sol.ptr<uchar>(ySol + dy);
        const uchar* rRow = sag.ptr<uchar>(ySol + dy);
        for (int dx = -r; dx <= r; ++dx) {
            toplam += std::abs(static_cast<int>(lRow[xSol + dx]) - static_cast<int>(rRow[xSol - d + dx]));
        }
    }
    return toplam;
}

static double maliyetSSD(const Mat& sol, const Mat& sag, int xSol, int ySol, int d, int r) {
    double toplam = 0.0;
    for (int dy = -r; dy <= r; ++dy) {
        const uchar* lRow = sol.ptr<uchar>(ySol + dy);
        const uchar* rRow = sag.ptr<uchar>(ySol + dy);
        for (int dx = -r; dx <= r; ++dx) {
            double fark = static_cast<double>(lRow[xSol + dx]) - static_cast<double>(rRow[xSol - d + dx]);
            toplam += fark * fark;
        }
    }
    return toplam;
}

static double maliyetZNCC(const Mat& sol, const Mat& sag, int xSol, int ySol, int d, int r) {
    int n = (2 * r + 1) * (2 * r + 1);
    double ortL = 0.0;
    double ortR = 0.0;

    for (int dy = -r; dy <= r; ++dy) {
        const uchar* lRow = sol.ptr<uchar>(ySol + dy);
        const uchar* rRow = sag.ptr<uchar>(ySol + dy);
        for (int dx = -r; dx <= r; ++dx) {
            ortL += static_cast<double>(lRow[xSol + dx]);
            ortR += static_cast<double>(rRow[xSol - d + dx]);
        }
    }
    ortL /= static_cast<double>(n);
    ortR /= static_cast<double>(n);

    double pay = 0.0;
    double varL = 0.0;
    double varR = 0.0;

    for (int dy = -r; dy <= r; ++dy) {
        const uchar* lRow = sol.ptr<uchar>(ySol + dy);
        const uchar* rRow = sag.ptr<uchar>(ySol + dy);
        for (int dx = -r; dx <= r; ++dx) {
            double dl = static_cast<double>(lRow[xSol + dx]) - ortL;
            double dr = static_cast<double>(rRow[xSol - d + dx]) - ortR;
            pay += dl * dr;
            varL += dl * dl;
            varR += dr * dr;
        }
    }

    double payda = std::sqrt(varL * varR);
    if (payda < 1e-9) {
        return 1.0;
    }
    double zncc = pay / payda;
    return 1.0 - zncc;
}

static Mat farkHaritasiOlustur(const Mat& sol, const Mat& sag, int numDisp, int blockSize, BlokMaliyetFn maliyetFn) {
    int h = sol.rows;
    int w = sol.cols;
    int r = blockSize / 2;
    Mat disp = Mat::zeros(h, w, CV_8U);

    for (int y = r; y < h - r; ++y) {
        uchar* dRow = disp.ptr<uchar>(y);
        for (int x = r + numDisp; x < w - r; ++x) {
            double enIyiMaliyet = 1e30;
            int enIyiD = 0;

            for (int d = 0; d < numDisp; ++d) {
                double m = maliyetFn(sol, sag, x, y, d, r);
                if (m < enIyiMaliyet) {
                    enIyiMaliyet = m;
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

    BlokMaliyetFn metrikler[3] = {maliyetSAD, maliyetSSD, maliyetZNCC};
    const char* isimler[3] = {"sad", "ssd", "zncc"};

    for (int i = 0; i < 3; ++i) {
        Mat disp = farkHaritasiOlustur(solGri, sagGri, numDisp, blockSize, metrikler[i]);
        Mat dispRenkli;
        applyColorMap(disp, dispRenkli, COLORMAP_JET);

        string griAd = string("fark_") + isimler[i] + "_gri.bmp";
        string renkliAd = string("fark_") + isimler[i] + "_renkli.bmp";
        imwrite(griAd, disp);
        imwrite(renkliAd, dispRenkli);
    }

    cout << "SAD, SSD ve ZNCC fark haritalari kaydedildi." << endl;
    return 0;
}
