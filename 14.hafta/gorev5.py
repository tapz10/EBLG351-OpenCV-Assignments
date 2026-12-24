import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from gorev1 import CLASSES, load_and_split_dataset
from gorev2 import build_feature_matrix
from gorev3 import CustomKNN, predict_opencv_knn
from gorev4 import (
    MODELS_DIR,
    train_and_save_svm,
    train_and_save_rtrees,
    load_and_predict_svm,
    load_and_predict_rtrees,
)

RESULTS_DIR = "results"


def compute_accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred) * 100.0)


def compute_confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def plot_confusion_matrix(cm, class_names, title, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="Gercek Sinif",
        xlabel="Tahmin Edilen Sinif",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def train_and_evaluate_by_name(model_name, X_train, y_train, X_test):
    if model_name.startswith("Custom KNN"):
        k = int(model_name.split("=")[1].strip(")"))
        model = CustomKNN(k=k)
        model.fit(X_train, y_train)
        return model.predict(X_test)
    if model_name.startswith("OpenCV KNN"):
        k = int(model_name.split("=")[1].strip(")"))
        return predict_opencv_knn(X_train, y_train, X_test, k=k)
    if model_name == "SVM (Linear)":
        svm = cv2.ml.SVM_create()
        svm.setType(cv2.ml.SVM_C_SVC)
        svm.setKernel(cv2.ml.SVM_LINEAR)
        svm.trainAuto(X_train, cv2.ml.ROW_SAMPLE, y_train)
        _, preds = svm.predict(X_test)
        return preds.flatten().astype(np.int32)
    if model_name == "SVM (RBF)":
        svm = cv2.ml.SVM_create()
        svm.setType(cv2.ml.SVM_C_SVC)
        svm.setKernel(cv2.ml.SVM_RBF)
        svm.trainAuto(X_train, cv2.ml.ROW_SAMPLE, y_train)
        _, preds = svm.predict(X_test)
        return preds.flatten().astype(np.int32)
    if model_name == "RTrees":
        rt = cv2.ml.RTrees_create()
        rt.setMaxDepth(15)
        rt.setMinSampleCount(2)
        rt.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 0.01))
        rt.train(X_train, cv2.ml.ROW_SAMPLE, y_train)
        _, preds = rt.predict(X_test)
        return preds.flatten().astype(np.int32)
    raise ValueError(f"Bilinmeyen model: {model_name}")


def save_misclassified_examples(test_data, y_true, y_pred, class_names, save_path, max_examples=5):
    wrong_indices = np.where(y_true != y_pred)[0]
    if len(wrong_indices) == 0:
        print("Yanlis siniflandirilan resim bulunamadi.")
        return

    selected = wrong_indices[:max_examples]
    cols = len(selected)
    fig, axes = plt.subplots(1, cols, figsize=(3.5 * cols, 4))
    if cols == 1:
        axes = [axes]

    print("\nYanlis Siniflandirilan Ornekler:")
    for ax, idx in zip(axes, selected):
        img_path, _ = test_data[idx]
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        true_name = class_names[int(y_true[idx])]
        pred_name = class_names[int(y_pred[idx])]

        ax.imshow(img_rgb)
        ax.set_title(f"Gercek: {true_name}\nTahmin: {pred_name}", fontsize=9)
        ax.axis("off")
        print(f"  {img_path} -> Gercek: {true_name} | Tahmin: {pred_name}")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_data, test_data = load_and_split_dataset()
    X_train, y_train = build_feature_matrix(train_data)
    X_test, y_test = build_feature_matrix(test_data)

    svm_lin_path = os.path.join(MODELS_DIR, "svm_linear.xml")
    svm_rbf_path = os.path.join(MODELS_DIR, "svm_rbf.xml")
    rtrees_path = os.path.join(MODELS_DIR, "rtrees.xml")

    if not os.path.exists(svm_lin_path):
        train_and_save_svm(X_train, y_train, cv2.ml.SVM_LINEAR, svm_lin_path)
    if not os.path.exists(svm_rbf_path):
        train_and_save_svm(X_train, y_train, cv2.ml.SVM_RBF, svm_rbf_path)
    if not os.path.exists(rtrees_path):
        train_and_save_rtrees(X_train, y_train, rtrees_path)

    predictions = {}
    for k in (1, 3, 5):
        custom_knn = CustomKNN(k=k)
        custom_knn.fit(X_train, y_train)
        predictions[f"Custom KNN (k={k})"] = custom_knn.predict(X_test)
        predictions[f"OpenCV KNN (k={k})"] = predict_opencv_knn(X_train, y_train, X_test, k=k)

    _, predictions["SVM (Linear)"] = load_and_predict_svm(svm_lin_path, X_test)
    _, predictions["SVM (RBF)"] = load_and_predict_svm(svm_rbf_path, X_test)
    _, predictions["RTrees"] = load_and_predict_rtrees(rtrees_path, X_test)

    print("=== MODEL DOGRULUK ORANLARI ===")
    best_model_name = None
    best_acc = -1.0

    for name, preds in predictions.items():
        acc = compute_accuracy(y_test, preds)
        cm = compute_confusion_matrix(y_test, preds, len(CLASSES))
        print(f"{name:20s}: %{acc:.2f}")
        print(cm)

        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        plot_confusion_matrix(
            cm,
            CLASSES,
            f"{name} (Acc: %{acc:.2f})",
            os.path.join(RESULTS_DIR, f"cm_{safe_name}.png"),
        )

        if acc > best_acc:
            best_acc = acc
            best_model_name = name

    print(f"\nEn Iyi Model: {best_model_name} (%{best_acc:.2f})")

    ablation_configs = [
        ("Yalniz Renk", True, False, False),
        ("Yalniz LBP", False, True, False),
        ("Yalniz HoG", False, False, True),
        ("Hepsi Birlikte", True, True, True),
    ]

    print(f"\n=== OZNITELIK KARSILASTIRMA TABLOSU ({best_model_name}) ===")
    print(f"| {'Oznitelik Seti':16s} | {'Vektor Boyutu':13s} | {'Dogruluk (%)':12s} |")
    print(f"|{'-' * 18}|{'-' * 15}|{'-' * 14}|")

    for label, use_c, use_l, use_h in ablation_configs:
        X_tr_sub, y_tr_sub = build_feature_matrix(train_data, use_color=use_c, use_lbp=use_l, use_hog=use_h)
        X_te_sub, y_te_sub = build_feature_matrix(test_data, use_color=use_c, use_lbp=use_l, use_hog=use_h)
        sub_preds = train_and_evaluate_by_name(best_model_name, X_tr_sub, y_tr_sub, X_te_sub)
        sub_acc = compute_accuracy(y_te_sub, sub_preds)
        print(f"| {label:16s} | {X_tr_sub.shape[1]:13d} | %{sub_acc:10.2f} |")

    save_misclassified_examples(
        test_data,
        y_test,
        predictions[best_model_name],
        CLASSES,
        os.path.join(RESULTS_DIR, "misclassified_examples.png"),
        max_examples=5,
    )
