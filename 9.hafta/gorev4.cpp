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

    Mat hsv, hsi, yuv, lab;

    cvtColor(img, hsv, COLOR_BGR2HSV);
    imwrite("cikti_hsv.bmp", hsv);

    Mat bgrFloat;
    img.convertTo(bgrFloat, CV_32FC3, 1.0 / 255.0);
    vector<Mat> ch(3);
    split(bgrFloat, ch);
    Mat B = ch[0], G = ch[1], R = ch[2];

    Mat intensity = (R + G + B) / 3.0f;
    Mat minRGB = min(min(R, G), B);
    Mat sumRGB = R + G + B + 1e-6f;
    Mat sat = 1.0f - (3.0f * minRGB) / sumRGB;

    Mat numExpr = 0.5f * ((R - G) + (R - B));
    Mat denSqExpr = (R - G).mul(R - G) + (R - B).mul(G - B);
    Mat numMat, denSqMat, denMat;
    numExpr.convertTo(numMat, CV_32F);
    denSqExpr.convertTo(denSqMat, CV_32F);
    cv::sqrt(denSqMat, denMat);
    denMat += 1e-6f;

    Mat hue(img.rows, img.cols, CV_32F);
    for (int r = 0; r < img.rows; ++r) {
        float* hRow = hue.ptr<float>(r);
        const float* nRow = numMat.ptr<float>(r);
        const float* dRow = denMat.ptr<float>(r);
        const float* bRow = B.ptr<float>(r);
        const float* gRow = G.ptr<float>(r);
        for (int c = 0; c < img.cols; ++c) {
            float cosVal = nRow[c] / dRow[c];
            if (cosVal > 1.0f) cosVal = 1.0f;
            if (cosVal < -1.0f) cosVal = -1.0f;
            float hVal = std::acos(cosVal);
            if (bRow[c] > gRow[c]) {
                hVal = (2.0f * static_cast<float>(CV_PI)) - hVal;
            }
            hRow[c] = hVal;
        }
    }

    Mat hScaled = hue * (180.0f / static_cast<float>(CV_PI));
    Mat sScaled = sat * 255.0f;
    Mat iScaled = intensity * 255.0f;

    Mat hU8, sU8, iU8;
    hScaled.convertTo(hU8, CV_8U);
    sScaled.convertTo(sU8, CV_8U);
    iScaled.convertTo(iU8, CV_8U);
    merge(vector<Mat>{hU8, sU8, iU8}, hsi);
    imwrite("cikti_hsi.bmp", hsi);

    cvtColor(img, yuv, COLOR_BGR2YUV);
    imwrite("cikti_yuv.bmp", yuv);

    cvtColor(img, lab, COLOR_BGR2Lab);
    imwrite("cikti_lab.bmp", lab);

    cout << "HSV, HSI, YUV ve CIE Lab BMP dosyalari kaydedildi." << endl;
    return 0;
}
