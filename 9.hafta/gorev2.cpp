
#include <iostream>
#include <opencv2/opencv.hpp>
#include <filesystem>

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

int main() {
    string renkliDosya = "renkli.bmp";
    string griDosya = "gri.bmp";

    Mat renkli = imread(renkliDosya, IMREAD_COLOR);
    if (renkli.empty()) {
        renkli = Mat(1000, 1000, CV_8UC3, Scalar(120, 180, 240));
        circle(renkli, Point(500, 500), 250, Scalar(50, 50, 200), -1);
        imwrite(renkliDosya, renkli);
    } else if (renkli.rows != 1000 || renkli.cols != 1000) {
        resize(renkli, renkli, Size(1000, 1000));
        imwrite(renkliDosya, renkli);
    }

    imshow("Renkli BMP", renkli);
    waitKey(0);

    Mat gri;
    cvtColor(renkli, gri, COLOR_BGR2GRAY);
    imwrite(griDosya, gri);

    size_t renkliTeorik = static_cast<size_t>(renkli.rows) * renkli.cols * renkli.channels();
    size_t griTeorik = static_cast<size_t>(gri.rows) * gri.cols * gri.channels();

    uintmax_t renkliDisk = fs::file_size(renkliDosya);
    uintmax_t griDisk = fs::file_size(griDosya);

    cout << "Renkli BMP -> Cozunurluk: " << renkli.cols << "x" << renkli.rows
         << ", Kanal: " << renkli.channels()
         << ", Teorik: " << renkliTeorik << " byte"
         << ", Disk: " << renkliDisk << " byte" << endl;

    cout << "Gri BMP    -> Cozunurluk: " << gri.cols << "x" << gri.rows
         << ", Kanal: " << gri.channels()
         << ", Teorik: " << griTeorik << " byte"
         << ", Disk: " << griDisk << " byte" << endl;

    cout << "Disk Boyut Orani (Renkli / Gri): " << static_cast<double>(renkliDisk) / griDisk << endl;

    return 0;
}
