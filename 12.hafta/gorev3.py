import json
import time
from pathlib import Path
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def ilk_dosyayi_bul(adaylar: list[Path]) -> Path | None:
    for yol in adaylar:
        if yol.exists():
            return yol
    return None


def my_ssd(goruntu: np.ndarray, sablon: np.ndarray) -> np.ndarray:
    img = goruntu.astype(np.float64)
    tpl = sablon.astype(np.float64)
    th, tw = tpl.shape[:2]
    pencereler = sliding_window_view(img, (th, tw))
    fark = pencereler - tpl
    return np.sum(fark * fark, axis=(-2, -1))


def my_ncc(goruntu: np.ndarray, sablon: np.ndarray) -> np.ndarray:
    img = goruntu.astype(np.float64)
    tpl = sablon.astype(np.float64)
    th, tw = tpl.shape[:2]

    tpl_ort = tpl - np.mean(tpl)
    tpl_norm = np.linalg.norm(tpl_ort)
    if tpl_norm < 1e-12:
        return np.zeros((img.shape[0] - th + 1, img.shape[1] - tw + 1), dtype=np.float64)

    pencereler = sliding_window_view(img, (th, tw))
    pencere_ort = pencereler - np.mean(pencereler, axis=(-2, -1), keepdims=True)
    pencere_norm = np.sqrt(np.sum(pencere_ort * pencere_ort, axis=(-2, -1)))

    pay = np.sum(pencere_ort * tpl_ort, axis=(-2, -1))
    payda = pencere_norm * tpl_norm
    ncc = np.zeros_like(pay, dtype=np.float64)
    gecerli = payda > 1e-12
    ncc[gecerli] = pay[gecerli] / payda[gecerli]
    return ncc


def karsilastir_metrikler(goruntu: np.ndarray, sablon: np.ndarray, etiket: str) -> np.ndarray:
    gri_img = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY) if goruntu.ndim == 3 else goruntu
    gri_tpl = cv2.cvtColor(sablon, cv2.COLOR_BGR2GRAY) if sablon.ndim == 3 else sablon
    th, tw = gri_tpl.shape[:2]

    t0 = time.perf_counter()
    ssd_harita = my_ssd(gri_img, gri_tpl)
    t_my_ssd = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    cv_sqdiff = cv2.matchTemplate(gri_img, gri_tpl, cv2.TM_SQDIFF)
    t_cv_sqdiff = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ncc_harita = my_ncc(gri_img, gri_tpl)
    t_my_ncc = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    cv_ccoeff_norm = cv2.matchTemplate(gri_img, gri_tpl, cv2.TM_CCOEFF_NORMED)
    t_cv_ccoeff = (time.perf_counter() - t0) * 1000.0

    ssd_mae = float(np.mean(np.abs(ssd_harita - cv_sqdiff)))
    ssd_max = float(np.max(np.abs(ssd_harita - cv_sqdiff)))

    ncc_mae = float(np.mean(np.abs(ncc_harita - cv_ccoeff_norm)))
    ncc_max = float(np.max(np.abs(ncc_harita - cv_ccoeff_norm)))

    _, _, ssd_min_loc, _ = cv2.minMaxLoc(ssd_harita.astype(np.float32))
    _, _, _, ncc_max_loc = cv2.minMaxLoc(ncc_harita.astype(np.float32))

    print(f"\n=== {etiket} ===")
    print(f"my_ssd: {t_my_ssd:.2f} ms | cv2.TM_SQDIFF: {t_cv_sqdiff:.2f} ms")
    print(f"SSD vs TM_SQDIFF -> MAE: {ssd_mae:.2f}, Max Fark: {ssd_max:.2f}")
    print(f"my_ncc: {t_my_ncc:.2f} ms | cv2.TM_CCOEFF_NORMED: {t_cv_ccoeff:.2f} ms")
    print(f"NCC vs TM_CCOEFF_NORMED -> MAE: {ncc_mae:.5f}, Max Fark: {ncc_max:.5f}")
    print(
        f"En iyi merkez -> my_ssd: ({ssd_min_loc[0] + tw // 2}, {ssd_min_loc[1] + th // 2}) | "
        f"my_ncc: ({ncc_max_loc[0] + tw // 2}, {ncc_max_loc[1] + th // 2})"
    )
    return cv_ccoeff_norm


def fikstur_b_esik_ozeti(skor_haritasi: np.ndarray, sablon_shape: tuple[int, int], json_yolu: Path | None) -> None:
    th, tw = sablon_shape[:2]
    gt_cepler = []
    if json_yolu is not None and json_yolu.exists():
        with open(json_yolu, "r", encoding="utf-8") as f:
            gt_cepler = json.load(f).get("cepler", [])

    for esik in (0.6, 0.8):
        ys, xs = np.where(skor_haritasi >= esik)
        kutular = [[int(x), int(y), int(tw), int(th)] for x, y in zip(xs, ys)]
        skorlar = [float(skor_haritasi[y, x]) for x, y in zip(xs, ys)]
        secili = cv2.dnn.NMSBoxes(kutular, skorlar, esik, 0.3)

        merkezler = []
        if len(secili) > 0:
            for idx in np.array(secili).flatten():
                x, y, bw, bh = kutular[idx]
                merkezler.append((x + bw // 2, y + bh // 2))

        yaricap = max(tw, th) * 0.65
        eslesen_gt = 0
        for cep in gt_cepler:
            cx, cy = cep["merkez_xy"]
            if any(np.hypot(tx - cx, ty - cy) <= yaricap for tx, ty in merkezler):
                eslesen_gt += 1

        print(f"fikstur_B esik={esik:.1f} -> NMS tespit: {len(merkezler)} | JSON cep eslesmesi: {eslesen_gt}/{len(gt_cepler)}")


def main() -> None:
    masaustu = Path.home() / "Desktop"
    calisma = Path.cwd()

    sablon_yolu = ilk_dosyayi_bul([masaustu / "sablon_parca.png", calisma / "sablon_parca.png"])
    if sablon_yolu is None:
        print("sablon_parca.png bulunamadi.")
        return

    sablon = cv2.imread(str(sablon_yolu), cv2.IMREAD_COLOR)
    if sablon is None:
        print("sablon_parca.png okunamadi.")
        return

    fikstur_a = ilk_dosyayi_bul([
        masaustu / "fikstur_A.png",
        masaustu / "fikstur_A.jpg",
        calisma / "fikstur_A.png",
        calisma / "fikstur_A.jpg",
    ])
    if fikstur_a is not None:
        img_a = cv2.imread(str(fikstur_a), cv2.IMREAD_COLOR)
        if img_a is not None:
            karsilastir_metrikler(img_a, sablon, fikstur_a.name)

    fikstur_b = ilk_dosyayi_bul([
        masaustu / "fikstur_B.png",
        masaustu / "fikstur_B.jpg",
        calisma / "fikstur_B.png",
        calisma / "fikstur_B.jpg",
    ])
    json_b = ilk_dosyayi_bul([
        masaustu / "fikstur_B_dogru_cevap.json",
        calisma / "fikstur_B_dogru_cevap.json",
    ])
    if fikstur_b is not None:
        img_b = cv2.imread(str(fikstur_b), cv2.IMREAD_COLOR)
        if img_b is not None:
            skor_b = karsilastir_metrikler(img_b, sablon, fikstur_b.name)
            fikstur_b_esik_ozeti(skor_b, sablon.shape[:2], json_b)


if __name__ == "__main__":
    main()
