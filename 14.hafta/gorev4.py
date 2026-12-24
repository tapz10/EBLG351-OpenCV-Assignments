import os
import cv2
import numpy as np
from gorev1 import load_and_split_dataset
from gorev2 import build_feature_matrix

MODELS_DIR = "saved_models"


def train_and_save_svm(X_train, y_train, kernel, model_path):
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(kernel)
    svm.trainAuto(X_train, cv2.ml.ROW_SAMPLE, y_train)
    svm.save(model_path)
    return svm


def train_and_save_rtrees(X_train, y_train, model_path, max_depth=15, min_sample_count=2, max_iter=100):
    rtrees = cv2.ml.RTrees_create()
    rtrees.setMaxDepth(max_depth)
    rtrees.setMinSampleCount(min_sample_count)
    rtrees.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, max_iter, 0.01))
    rtrees.train(X_train, cv2.ml.ROW_SAMPLE, y_train)
    rtrees.save(model_path)
    return rtrees


def load_and_predict_svm(model_path, X_test):
    model = cv2.ml.SVM_load(model_path)
    _, preds = model.predict(X_test)
    return model, preds.flatten().astype(np.int32)


def load_and_predict_rtrees(model_path, X_test):
    model = cv2.ml.RTrees_load(model_path)
    _, preds = model.predict(X_test)
    return model, preds.flatten().astype(np.int32)


if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)

    train_data, test_data = load_and_split_dataset()
    X_train, y_train = build_feature_matrix(train_data)
    X_test, y_test = build_feature_matrix(test_data)

    svm_lin_path = os.path.join(MODELS_DIR, "svm_linear.xml")
    svm_rbf_path = os.path.join(MODELS_DIR, "svm_rbf.xml")
    rtrees_path = os.path.join(MODELS_DIR, "rtrees.xml")

    train_and_save_svm(X_train, y_train, cv2.ml.SVM_LINEAR, svm_lin_path)
    train_and_save_svm(X_train, y_train, cv2.ml.SVM_RBF, svm_rbf_path)
    train_and_save_rtrees(X_train, y_train, rtrees_path)

    loaded_lin, pred_lin = load_and_predict_svm(svm_lin_path, X_test)
    loaded_rbf, pred_rbf = load_and_predict_svm(svm_rbf_path, X_test)
    _, pred_rt = load_and_predict_rtrees(rtrees_path, X_test)

    acc_lin = np.mean(pred_lin == y_test) * 100.0
    acc_rbf = np.mean(pred_rbf == y_test) * 100.0
    acc_rt = np.mean(pred_rt == y_test) * 100.0

    print(f"SVM (Linear) | Dogruluk: %{acc_lin:.2f} | C: {loaded_lin.getC()}")
    print(f"SVM (RBF)    | Dogruluk: %{acc_rbf:.2f} | C: {loaded_rbf.getC()} | Gamma: {loaded_rbf.getGamma()}")
    print(f"RTrees       | Dogruluk: %{acc_rt:.2f}")
