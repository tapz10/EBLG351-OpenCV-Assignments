import cv2
import numpy as np
from gorev1 import load_and_split_dataset
from gorev2 import build_feature_matrix


def euclidean_distance(v1, v2):
    return float(np.sqrt(np.sum((v1 - v2) ** 2)))


class CustomKNN:
    def __init__(self, k=3):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def predict_one(self, x):
        distances = np.array([euclidean_distance(x, xt) for xt in self.X_train], dtype=np.float32)
        nn_indices = np.argsort(distances)[:self.k]
        nn_labels = self.y_train[nn_indices]
        values, counts = np.unique(nn_labels, return_counts=True)
        return int(values[np.argmax(counts)])

    def predict(self, X_test):
        return np.array([self.predict_one(x) for x in X_test], dtype=np.int32)


def predict_opencv_knn(X_train, y_train, X_test, k):
    knn = cv2.ml.KNearest_create()
    knn.train(X_train, cv2.ml.ROW_SAMPLE, y_train)
    _, results, _, _ = knn.findNearest(X_test, k=k)
    return results.flatten().astype(np.int32)


if __name__ == "__main__":
    train_data, test_data = load_and_split_dataset()
    X_train, y_train = build_feature_matrix(train_data)
    X_test, y_test = build_feature_matrix(test_data)

    for k in (1, 3, 5):
        custom_knn = CustomKNN(k=k)
        custom_knn.fit(X_train, y_train)
        pred_custom = custom_knn.predict(X_test)

        pred_cv = predict_opencv_knn(X_train, y_train, X_test, k=k)

        acc_custom = np.mean(pred_custom == y_test) * 100.0
        acc_cv = np.mean(pred_cv == y_test) * 100.0
        agreement = np.mean(pred_custom == pred_cv) * 100.0

        print(f"k = {k} | Custom KNN: %{acc_custom:.2f} | cv2.ml.KNearest: %{acc_cv:.2f} | Eslesme: %{agreement:.2f}")
