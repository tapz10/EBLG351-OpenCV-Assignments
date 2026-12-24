import cv2
import numpy as np
import matplotlib.pyplot as plt


def compute_hog(gray_img, cell_size=8, block_size=2, num_bins=9):
    img = gray_img.astype(np.float32)
    H, W = img.shape

    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = img[:, 2:] - img[:, :-2]
    gy[1:-1, :] = img[2:, :] - img[:-2, :]

    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0

    n_cells_y = H // cell_size
    n_cells_x = W // cell_size
    bin_width = 180.0 / num_bins

    cell_hist = np.zeros((n_cells_y, n_cells_x, num_bins), dtype=np.float32)

    for cy in range(n_cells_y):
        for cx in range(n_cells_x):
            y0, y1 = cy * cell_size, (cy + 1) * cell_size
            x0, x1 = cx * cell_size, (cx + 1) * cell_size

            cell_mag = magnitude[y0:y1, x0:x1].ravel()
            cell_ang = angle[y0:y1, x0:x1].ravel()

            bin_idx = cell_ang / bin_width
            lower_bin = np.floor(bin_idx).astype(np.int32) % num_bins
            upper_bin = (lower_bin + 1) % num_bins
            upper_weight = bin_idx - np.floor(bin_idx)
            lower_weight = 1.0 - upper_weight

            for b, w in ((lower_bin, lower_weight * cell_mag), (upper_bin, upper_weight * cell_mag)):
                np.add.at(cell_hist[cy, cx], b, w)

    n_blocks_y = n_cells_y - block_size + 1
    n_blocks_x = n_cells_x - block_size + 1
    hog_features = []
    eps = 1e-6

    for by in range(n_blocks_y):
        for bx in range(n_blocks_x):
            block = cell_hist[by:by + block_size, bx:bx + block_size, :].ravel()
            norm = np.sqrt(np.sum(block ** 2) + eps ** 2)
            hog_features.append(block / norm)

    hog_vector = np.concatenate(hog_features) if hog_features else np.array([], dtype=np.float32)

    hog_vis = np.zeros((n_cells_y * cell_size, n_cells_x * cell_size), dtype=np.float32)
    radius = cell_size // 2 - 1
    max_val = cell_hist.max() + 1e-6

    for cy in range(n_cells_y):
        for cx in range(n_cells_x):
            center_y = cy * cell_size + cell_size // 2
            center_x = cx * cell_size + cell_size // 2

            for b in range(num_bins):
                strength = cell_hist[cy, cx, b] / max_val
                if strength <= 0.05:
                    continue
                theta = np.deg2rad((b + 0.5) * bin_width + 90.0)
                dx = int(round(radius * np.cos(theta)))
                dy = int(round(radius * np.sin(theta)))
                cv2.line(
                    hog_vis,
                    (center_x - dx, center_y - dy),
                    (center_x + dx, center_y + dy),
                    float(strength * 255.0),
                    1
                )

    hog_vis = np.clip(hog_vis, 0, 255).astype(np.uint8)
    return hog_vector, hog_vis


if __name__ == "__main__":
    img = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)

    if img is None:
        img = np.zeros((128, 128), dtype=np.uint8)
        cv2.rectangle(img, (24, 24), (104, 104), 200, -1)
        cv2.circle(img, (64, 64), 24, 80, -1)

    hog_vector, hog_vis = compute_hog(img, cell_size=8, block_size=2, num_bins=9)
    print("HOG oznitelik vektoru boyutu:", hog_vector.shape)

    cv2.imwrite("hog_feature_image.png", hog_vis)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Orijinal Gri Resim")
    axes[0].axis("off")

    axes[1].imshow(hog_vis, cmap="gray")
    axes[1].set_title("HOG Oznitelik Resmi")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig("hog_visualization.png", dpi=150)
    plt.show()
