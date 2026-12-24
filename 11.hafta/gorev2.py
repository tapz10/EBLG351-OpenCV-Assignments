import cv2
import numpy as np
import matplotlib.pyplot as plt


def compute_lbp(gray_img):
    H, W = gray_img.shape
    lbp_img = np.zeros((H, W), dtype=np.uint8)

    center = gray_img[1:-1, 1:-1]
    lbp_code = np.zeros_like(center, dtype=np.uint8)

    lbp_code |= ((gray_img[0:-2, 0:-2] >= center).astype(np.uint8) << 7)
    lbp_code |= ((gray_img[0:-2, 1:-1] >= center).astype(np.uint8) << 6)
    lbp_code |= ((gray_img[0:-2, 2:  ] >= center).astype(np.uint8) << 5)
    lbp_code |= ((gray_img[1:-1, 2:  ] >= center).astype(np.uint8) << 4)
    lbp_code |= ((gray_img[2:  , 2:  ] >= center).astype(np.uint8) << 3)
    lbp_code |= ((gray_img[2:  , 1:-1] >= center).astype(np.uint8) << 2)
    lbp_code |= ((gray_img[2:  , 0:-2] >= center).astype(np.uint8) << 1)
    lbp_code |= ((gray_img[1:-1, 0:-2] >= center).astype(np.uint8) << 0)

    lbp_img[1:-1, 1:-1] = lbp_code
    lbp_hist = np.bincount(lbp_img.ravel(), minlength=256).astype(np.float32)
    lbp_hist /= (lbp_hist.sum() + 1e-7)

    return lbp_img, lbp_hist


if __name__ == "__main__":
    img = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)

    if img is None:
        img = np.zeros((200, 200), dtype=np.uint8)
        cv2.rectangle(img, (40, 40), (160, 160), 180, -1)
        cv2.circle(img, (100, 100), 35, 90, -1)

    lbp_img, lbp_hist = compute_lbp(img)

    cv2.imwrite("lbp_feature_image.png", lbp_img)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Orijinal Gri Resim")
    axes[0].axis("off")

    axes[1].imshow(lbp_img, cmap="gray")
    axes[1].set_title("
