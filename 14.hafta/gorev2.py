import cv2
import numpy as np
from gorev1 import load_and_split_dataset


def extract_color_histogram(bgr_img, bins=(8, 8, 8)):
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256]).flatten()
    hist = hist.astype(np.float32)
    norm = np.linalg.norm(hist) + 1e-7
    return hist / norm


def extract_lbp_features(gray_img):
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

    hist = np.bincount(lbp_code.ravel(), minlength=256).astype(np.float32)
    norm = np.linalg.norm(hist) + 1e-7
    return hist / norm


def extract_hog_features(gray_img, cell_size=16, block_size=2, num_bins=9):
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

            np.add.at(cell_hist[cy, cx], lower_bin, lower_weight * cell_mag)
            np.add.at(cell_hist[cy, cx], upper_bin, upper_weight * cell_mag)

    n_blocks_y = n_cells_y - block_size + 1
    n_blocks_x = n_cells_x - block_size + 1
    eps = 1e-6
    blocks = []

    for by in range(n_blocks_y):
        for bx in range(n_blocks_x):
            block = cell_hist[by:by + block_size, bx:bx + block_size, :].ravel()
            norm = np.sqrt(np.sum(block ** 2) + eps ** 2)
            blocks.append(block / norm)

    hog_vec = np.concatenate(blocks).astype(np.float32)
    norm = np.linalg.norm(hog_vec) + 1e-7
    return hog_vec / norm


def extract_features_for_image(bgr_img, size=(128, 128), use_color=True, use_lbp=True, use_hog=True):
    resized = cv2.resize(bgr_img, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    parts = []
    if use_color:
        parts.append(extract_color_histogram(resized))
    if use_lbp:
        parts.append(extract_lbp_features(gray))
    if use_hog:
        parts.append(extract_hog_features(gray))

    return np.concatenate(parts).astype(np.float32)


def build_feature_matrix(data_list, size=(128, 128), use_color=True, use_lbp=True, use_hog=True):
    features = []
    labels = []

    for img_path, label in data_list:
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        feat = extract_features_for_image(img, size=size, use_color=use_color, use_lbp=use_lbp, use_hog=use_hog)
        features.append(feat)
        labels.append(label)

    X = np.array(features, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    return X, y


if __name__ == "__main__":
    train_data, test_data = load_and_split_dataset()
    X_train, y_train = build_feature_matrix(train_data)
    X_test, y_test = build_feature_matrix(test_data)

    print("X_train:", X_train.shape, X_train.dtype)
    print("y_train:", y_train.shape, y_train.dtype)
    print("X_test :", X_test.shape, X_test.dtype)
    print("y_test :", y_test.shape, y_test.dtype)
