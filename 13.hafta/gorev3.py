import numpy as np


def euclidean_distance(v1, v2):
    v1 = np.asarray(v1, dtype=np.float64)
    v2 = np.asarray(v2, dtype=np.float64)
    if v1.shape != v2.shape:
        raise ValueError("Oznitelik vektorleri ayni boyutta olmalidir.")
    return float(np.sqrt(np.sum((v1 - v2) ** 2)))


def manhattan_distance(v1, v2):
    v1 = np.asarray(v1, dtype=np.float64)
    v2 = np.asarray(v2, dtype=np.float64)
    if v1.shape != v2.shape:
        raise ValueError("Oznitelik vektorleri ayni boyutta olmalidir.")
    return float(np.sum(np.abs(v1 - v2)))


def cosine_similarity(v1, v2):
    v1 = np.asarray(v1, dtype=np.float64)
    v2 = np.asarray(v2, dtype=np.float64)
    if v1.shape != v2.shape:
        raise ValueError("Oznitelik vektorleri ayni boyutta olmalidir.")
    dot_product = np.sum(v1 * v2)
    norm_v1 = np.sqrt(np.sum(v1 ** 2))
    norm_v2 = np.sqrt(np.sum(v2 ** 2))
    if norm_v1 == 0.0 or norm_v2 == 0.0:
        return 0.0
    return float(dot_product / (norm_v1 * norm_v2))


if __name__ == "__main__":
    vec_a = [0.2, 0.5, 0.8, 0.1]
    vec_b = [0.25, 0.48, 0.78, 0.12]
    vec_c = [0.9, 0.1, 0.05, 0.95]

    print("A - B (Yakin Vektorler):")
    print(f"  Oklid Mesafesi    : {euclidean_distance(vec_a, vec_b):.4f}")
    print(f"  Manhattan Mesafesi: {manhattan_distance(vec_a, vec_b):.4f}")
    print(f"  Kosinus Benzerligi: {cosine_similarity(vec_a, vec_b):.4f}")

    print("A - C (Uzak Vektorler):")
    print(f"  Oklid Mesafesi    : {euclidean_distance(vec_a, vec_c):.4f}")
    print(f"  Manhattan Mesafesi: {manhattan_distance(vec_a, vec_c):.4f}")
    print(f"  Kosinus Benzerligi: {cosine_similarity(vec_a, vec_c):.4f}")
