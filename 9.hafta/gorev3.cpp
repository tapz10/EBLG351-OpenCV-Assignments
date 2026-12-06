#include <iostream>
#include <chrono>
#include <string>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

int main() {
    const int genislik = 7680;
    const int yukseklik = 4320;
    const string girisDosya = "8k_renkli.bmp";
    const string cikisDosya = "8k_yarim.bmp";

    Mat testImg(yukseklik, genislik, CV_8UC3);
    for (int r = 0; r < yukseklik; ++r) {
        uchar* row = testImg.ptr<uchar>(r);
        for (int c = 0; c < genislik; ++c) {
            int idx = c * 3;
            row[idx + 0] = static_cast<uchar>((c * 255) / genislik);
            row[idx + 1] = static_cast<uchar>((r * 255) / yukseklik);
            row[idx + 2] = static_cast<uchar>(((c + r) * 255) / (genislik + yukseklik));
        }
    }
    imwrite(girisDosya, testImg);

    Mat img = imread(girisDosya, IMREAD_COLOR);
    if (img.empty()) {
        cerr << "8K goruntu acilamadi!" << endl;
        return -1;
    }

    auto baslangic = chrono::steady_clock::now();

    img /= 2;

    auto bitis = chrono::steady_clock::now();

    if (!imwrite(cikisDosya, img)) {
        cerr << "Cikis BMP kaydedilemedi!" << endl;
        return -1;
    }

    chrono::duration<double, milli> gecenMs = bitis - baslangic;
    cout << "Boyut: " << img.cols << "x" << img.rows << ", Kanal: " << img.channels() << endl;
    cout << "Piksel bolme suresi: " << gecenMs.count() << " ms (" << gecenMs.count() / 1000.0 << " sn)" << endl;

    return 0;
}
