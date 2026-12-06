#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <opencv2/opencv.hpp>

using namespace cv;
using std::cerr;
using std::cout;
using std::endl;
using std::string;
using std::vector;

int main() {
    const string girisDosya = "renkli.bmp";
    Mat img = imread(girisDosya, IMREAD_COLOR);
    if (img.empty()) {
        cerr << "Goruntu acilamadi!" << endl;
        return -1;
    }

    const Vec3b kirmizi(0, 0, 255);

    Mat outRgb = img.clone();
    for (int r = 0; r < img.rows; ++r) {
        const Vec3b* srcRow = img.ptr<Vec3b>(r);
        Vec3b* dstRow = outRgb.ptr<Vec3b>(r);
        for (int c = 0; c < img.cols; ++c) {
            int b = srcRow[c][0];
            int g = srcRow[c][1];
            int red = srcRow[c][2];
            int maxVal = std::max(red, std::max(g, b));
            int minVal = std::min(red, std::min(g, b));

            bool tenMi = (red > 95) && (g > 40) && (b > 20) &&
                         ((maxVal - minVal) > 15) &&
                         (std::abs(red - g) > 15) &&
                         (red > g) && (red > b);

            if (!tenMi) {
                dstRow[c] = kirmizi;
            }
        }
    }
    imwrite("ten_rgb.bmp", outRgb);

    Mat ycrcb;
    cvtColor(img, ycrcb, COLOR_BGR2YCrCb);
    Mat outYcbcr = img.clone();
    for (int r = 0; r < ycrcb.rows; ++r) {
        const Vec3b* yRow = ycrcb.ptr<Vec3b>(r);
        Vec3b* dstRow = outYcbcr.ptr<Vec3b>(r);
        for (int c = 0; c < ycrcb.cols; ++c) {
            int y = yRow[c][0];
            int cr = yRow[c][1];
            int cb = yRow[c][2];

            bool tenMi = (y > 80) &&
                         (cb >= 77 && cb <= 127) &&
                         (cr >= 133 && cr <= 173);

            if (!tenMi) {
                dstRow[c] = kirmizi;
            }
        }
    }
    imwrite("ten_ycbcr.bmp", outYcbcr);

    Mat hsv;
    cvtColor(img, hsv, COLOR_BGR2HSV);
    Mat outHsv = img.clone();
    for (int r = 0; r < hsv.rows; ++r) {
        const Vec3b* hRow = hsv.ptr<Vec3b>(r);
        Vec3b* dstRow = outHsv.ptr<Vec3b>(r);
        for (int c = 0; c < hsv.cols; ++c) {
            int h = hRow[c][0];
            int s = hRow[c][1];
            int v = hRow[c][2];

            bool hUygun = (h >= 0 && h <= 25) || (h >= 160 && h <= 179);
            bool tenMi = hUygun && (s >= 30 && s <= 180) && (v > 60);

            if (!tenMi) {
                dstRow[c] = kirmizi;
            }
        }
    }
    imwrite("ten_hsv.bmp", outHsv);

    cout << "ten_rgb.bmp, ten_ycbcr.bmp ve ten_hsv.bmp kaydedildi." << endl;
    return 0;
}
