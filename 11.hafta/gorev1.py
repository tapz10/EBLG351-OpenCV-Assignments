import cv2
import numpy as np


def dominant_bin_histogram_filter(gray_img, n=5):
    H, W = gray_img.shape
    half = n // 2
    padded = np.pad(gray_img, half, mode='edge')
    bin_id_img = np.zeros((H, W), dtype=np.uint8)

    for y in range(H):
        for x in range(W):
            window = padded[y:y + n, x:x + n]
            bins = (window // 32).ravel()
            hist = np.bincount(bins, minlength=8)
            max_bin_id = np.argmax(hist)
            bin_id_img[y, x] = max_bin_id

    output_scaled = (bin_id_img * 32).astype(np.uint8)
    return bin_id_img, output_scaled


if __name__ == "__main__":
    img = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)

    if img is None:
        img = np.zeros((200, 200), dtype=np.uint8)
        img[:, :100] = 40
        img[:, 100:] = 200

    n = 5
    bin_id_img, output_scaled = dominant_bin_histogram_filter(img, n=n)

    cv2.imwrite("dominant_bin_x32.png", output_scaled)
