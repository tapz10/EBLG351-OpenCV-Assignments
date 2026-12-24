import cv2
import numpy as np
import matplotlib.pyplot as plt


def extract_sift_features(gray_img):
    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(gray_img, None)
    sift_vis = cv2.drawKeypoints(
        gray_img,
        keypoints,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    return keypoints, descriptors, sift_vis


if __name__ == "__main__":
    img = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)

    if img is None:
        img = np.zeros((256, 256), dtype=np.uint8)
        cv2.rectangle(img, (40, 40), (140, 140), 200, -1)
        cv2.circle(img, (180, 180), 40, 150, -1)
        cv2.line(img, (30, 220), (220, 30), 255, 3)

    keypoints, descriptors, sift_vis = extract_sift_features(img)
    print("SIFT anahtar nokta sayisi:", len(keypoints))
    if descriptors is not None:
        print("SIFT oznitelik vektoru boyutu:", descriptors.shape)

    cv2.imwrite("sift_feature_image.png", sift_vis)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Orijinal Gri Resim")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(sift_vis, cv2.COLOR_BGR2RGB))
    axes[1].set_title("SIFT Oznitelik Resmi")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig("sift_visualization.png", dpi=150)
    plt.show()
