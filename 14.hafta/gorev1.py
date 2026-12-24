import os
import random

CLASSES = ["airplanes", "Motorbikes", "watch", "bonsai", "butterfly"]
DATASET_DIR = "101_ObjectCategories"
MAX_PER_CLASS = 100
TRAIN_RATIO = 0.70
SEED = 42


def load_and_split_dataset(dataset_dir=DATASET_DIR, classes=CLASSES, max_per_class=MAX_PER_CLASS, train_ratio=TRAIN_RATIO, seed=SEED):
    rng = random.Random(seed)
    train_data = []
    test_data = []

    for label_id, class_name in enumerate(classes):
        class_dir = os.path.join(dataset_dir, class_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(f"Sinif klasoru bulunamadi: {class_dir}")

        valid_exts = (".jpg", ".jpeg", ".png", ".bmp")
        img_files = sorted(
            os.path.join(class_dir, f)
            for f in os.listdir(class_dir)
            if f.lower().endswith(valid_exts)
        )

        rng.shuffle(img_files)
        selected_files = img_files[:max_per_class]

        split_idx = int(len(selected_files) * train_ratio)
        train_files = selected_files[:split_idx]
        test_files = selected_files[split_idx:]

        for path in train_files:
            train_data.append((path, label_id))
        for path in test_files:
            test_data.append((path, label_id))

    rng.shuffle(train_data)
    rng.shuffle(test_data)

    train_paths = {p for p, _ in train_data}
    test_paths = {p for p, _ in test_data}
    assert train_paths.isdisjoint(test_paths)

    return train_data, test_data


if __name__ == "__main__":
    train_data, test_data = load_and_split_dataset()
    print(f"Toplam egitim resmi: {len(train_data)}")
    print(f"Toplam test resmi  : {len(test_data)}")

    for label_id, class_name in enumerate(CLASSES):
        n_train = sum(1 for _, y in train_data if y == label_id)
        n_test = sum(1 for _, y in test_data if y == label_id)
        print(f"{class_name:12s} -> Egitim: {n_train}, Test: {n_test}")
