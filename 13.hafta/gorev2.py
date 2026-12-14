from pathlib import Path
import cv2
import numpy as np


def dosya_bul(adaylar: list[Path]) -> Path | None:
    for yol in adaylar:
        if yol.exists():
            return yol
    return None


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


def lbp_vektoru_cikar(gri_roi: np.ndarray, bins: int = 256) -> np.ndarray:
    img = gri_roi.astype(np.float32)
    h, w = img.shape[:2]
    if h < 3 or w < 3:
        return np.zeros((bins,), dtype=np.float32)

    merkez = img[1:-1, 1:-1]
    komsular = [
        img[0:-2, 0:-2],
        img[0:-2, 1:-1],
        img[0:-2, 2:],
        img[1:-1, 2:],
        img[2:, 2:],
        img[2:, 1:-1],
        img[2:, 0:-2],
        img[1:-1, 0:-2],
    ]

    lbp_kod = np.zeros_like(merkez, dtype=np.uint8)
    for bit, k in enumerate(komsular):
        lbp_kod |= ((k >= merkez).astype(np.uint8) << bit)

    hist = cv2.calcHist([lbp_kod], [0], None, [bins], [0, 256]).flatten().astype(np.float32)
    norm = float(np.linalg.norm(hist, ord=1))
    if norm > 1e-12:
        hist /= norm
    return hist


def hog_vektoru_cikar(gri_roi: np.ndarray) -> np.ndarray:
    boyut = (128, 128)
    kirp = cv2.resize(gri_roi, boyut, interpolation=cv2.INTER_AREA).astype(np.float32)

    gx = cv2.Sobel(kirp, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(kirp, cv2.CV_32F, 0, 1, ksize=1)

    buyukluk = np.hypot(gx, gy)
    aci = (np.degrees(np.arctan2(gy, gx)) % 180.0).astype(np.float32)

    hucre_boyutu = 16
    blok_hucre = 2
    blok_adim = 1
    nbins = 9
    bin_genisligi = 180.0 / nbins

    h_hucre = boyut[1] // hucre_boyutu
    w_hucre = boyut[0] // hucre_boyutu
    hucre_hist = np.zeros((h_hucre, w_hucre, nbins), dtype=np.float32)

    bin_idx = np.minimum((aci // bin_genisligi).astype(np.int32), nbins - 1)
    for hy in range(h_hucre):
        y0, y1 = hy * hucre_boyutu, (hy + 1) * hucre_boyutu
        for hx in range(w_hucre):
            x0, x1 = hx * hucre_boyutu, (hx + 1) * hucre_boyutu
            b_parca = bin_idx[y0:y1, x0:x1].ravel()
            w_parca = buyukluk[y0:y1, x0:x1].ravel()
            hucre_hist[hy, hx] = np.bincount(b_parca, weights=w_parca, minlength=nbins)

    blok_vektorleri: list[np.ndarray] = []
    for by in range(0, h_hucre - blok_hucre + 1, blok_adim):
        for bx in range(0, w_hucre - blok_hucre + 1, blok_adim):
            blok = hucre_hist[by : by + blok_hucre, bx : bx + blok_hucre].ravel()
            norm = float(np.linalg.norm(blok))
            if norm > 1e-6:
                blok = blok / norm
            blok_vektorleri.append(blok)

    vektor = np.concatenate(blok_vektorleri).astype(np.float32)
    genel_norm = float(np.linalg.norm(vektor))
    if genel_norm > 1e-12:
        vektor /= genel_norm
    return vektor


def diger_oznitelikler_vektoru(bgr_roi: np.ndarray, bins: int = 16) -> np.ndarray:
    parcalar: list[np.ndarray] = []
    for kanal in range(3):
        h_raw = cv2.calcHist([bgr_roi], [kanal], None, [bins], [0, 256]).flatten().astype(np.float32)
        h_sum = float(np.sum(h_raw))
        if h_sum > 1e-12:
            h_raw /= h_sum
        parcalar.append(h_raw)

    gri = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    ort = float(np.mean(gri))
    std = float(np.std(gri))
    enerji = float(np.mean(gri * gri))
    istatistik = np.array([ort, std, enerji], dtype=np.float32)
    parcalar.append(istatistik)

    return np.concatenate(parcalar).astype(np.float32)


def main() -> None:
    gorsel_yolu = ilk_goruntuyu_bul()
    if gorsel_yolu is None:
        print("Goruntu bulunamadi.")
        return

    goruntu = cv2.imread(str(gorsel_yolu), cv2.IMREAD_COLOR)
    if goruntu is None:
        print(f"Goruntu okunamadi: {gorsel_yolu}")
        return

    h, w = goruntu.shape[:2]
    rw, rh = min(200, w), min(200, h)
    rx = max(0, (w - rw) // 2)
    ry = max(0, (h - rh) // 2)

    roi_bgr = goruntu[ry : ry + rh, rx : rx + rw]
    roi_gri = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    lbp_vec = lbp_vektoru_cikar(roi_gri, bins=256)
    hog_vec = hog_vektoru_cikar(roi_gri)
    diger_vec = diger_oznitelikler_vektoru(roi_bgr, bins=16)

    np.save("roi_lbp_vektoru.npy", lbp_vec)
    np.save("roi_hog_vektoru.npy", hog_vec)
    np.save("roi_diger_vektoru.npy", diger_vec)

    print(f"Goruntu: {gorsel_yolu.name} ({w}x{h}) | ROI: ({rx}, {ry}, {rw}, {rh})")
    print(f"LBP vektoru  -> sekil: {lbp_vec.shape} | ilk 8: {np.round(lbp_vec[:8], 4)}")
    print(f"HoG vektoru  -> sekil: {hog_vec.shape} | ilk 8: {np.round(hog_vec[:8], 4)}")
    print(f"Diger vek.   -> sekil: {diger_vec.shape} | ilk 8: {np.round(diger_vec[:8], 4)}")
    print("Kaydedildi: roi_lbp_vektoru.npy, roi_hog_vektoru.npy, roi_diger_vektoru.npy")


if __name__ == "__main__":
    main()
