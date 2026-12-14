from pathlib import Path
import cv2
import numpy as np


def ilk_goruntuyu_bul() -> Path | None:
    uzantilar = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
    kokler = [
        Path.cwd(),
        Path.home() / "Desktop",
        Path.home() / "Downloads",
    ]
    for kok in kokler:
        if not kok.exists():
            continue
        for ext in uzantilar:
            adaylar = sorted(kok.glob(ext))
            if adaylar:
                return adaylar[0]
    return None


def roi_renk_histogram_vektoru(
    goruntu: np.ndarray,
    roi_xywh: tuple[int, int, int, int] | None = None,
    bins: int = 16,
    renk_uzayi: str = "HSV",
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    h, w = goruntu.shape[:2]
    if roi_xywh is None:
        rw = min(200, w)
        rh = min(200, h)
        rx = max(0, (w - rw) // 2)
        ry = max(0, (h - rh) // 2)
    else:
        rx, ry, rw, rh = roi_xywh
        rx = max(0, min(w - 1, rx))
        ry = max(0, min(h - 1, ry))
        rw = max(1, min(w - rx, rw))
        rh = max(1, min(h - ry, rh))

    roi = goruntu[ry : ry + rh, rx : rx + rw]

    if renk_uzayi.upper() == "HSV":
        donusmus = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        kanallar = [
            (0, [0, 180]),
            (1, [0, 256]),
            (2, [0, 256]),
        ]
    else:
        donusmus = roi
        kanallar = [
            (0, [0, 256]),
            (1, [0, 256]),
            (2, [0, 256]),
        ]

    parcalar: list[np.ndarray] = []
    for kanal_idx, aralik in kanallar:
        hist = cv2.calcHist([donusmus], [kanal_idx], None, [bins], aralik)
        hist_norm = cv2.normalize(hist, None, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
        parcalar.append(hist_norm.flatten())

    oznitelik_vektoru = np.concatenate(parcalar).astype(np.float32)
    return oznitelik_vektoru, roi, (rx, ry, rw, rh)


def main() -> None:
    gorsel_yolu = ilk_goruntuyu_bul()
    if gorsel_yolu is None:
        print("Islenecek goruntu bulunamadi. Bir goruntu dosyasini calisma klasorune veya Masaustu'ne ekle.")
        return

    goruntu = cv2.imread(str(gorsel_yolu), cv2.IMREAD_COLOR)
    if goruntu is None:
        print(f"Goruntu okunamadi: {gorsel_yolu}")
        return

    bins = 16
    vektor, _, (rx, ry, rw, rh) = roi_renk_histogram_vektoru(
        goruntu,
        roi_xywh=None,
        bins=bins,
        renk_uzayi="HSV",
    )

    np.save("roi_oznitelik_vektoru.npy", vektor)

    print(f"Goruntu: {gorsel_yolu.name} | Boyut: {goruntu.shape[1]}x{goruntu.shape[0]}")
    print(f"ROI (x, y, w, h): ({rx}, {ry}, {rw}, {rh}) | Kanal basina bin: {bins}")
    print(f"Oznitelik vektoru boyutu: {vektor.shape} (toplam {vektor.size} boyut)")
    print(f"Min: {vektor.min():.6f} | Max: {vektor.max():.6f} | L1 Toplam: {vektor.sum():.4f}")
    print("Ilk 12 eleman:", np.round(vektor[:12], 4))
    print("Vektor kaydedildi: roi_oznitelik_vektoru.npy")


if __name__ == "__main__":
    main()
