import json
from pathlib import Path
import cv2
import numpy as np


def dosya_bul(dosya_adi: str) -> Path | None:
    kokler = [
        Path.cwd(),
        Path.home() / "Desktop",
        Path.home() / "Downloads",
    ]
    for kok in kokler:
        dogrudan = kok / dosya_adi
        if dogrudan.exists():
            return dogrudan
    for kok in kokler:
        if kok.exists():
            bulunanlar = list(kok.rglob(dosya_adi))
            if bulunanlar:
                return bulunanlar[0]
    return None


def sablon_hazirla(video_yolu: Path) -> np.ndarray | None:
    sablon_yolu = dosya_bul("sablon_konveyor.png")
    if sablon_yolu is not None:
        sablon = cv2.imread(str(sablon_yolu), cv2.IMREAD_COLOR)
        if sablon is not None:
            return sablon

    cap = cv2.VideoCapture(str(video_yolu))
    if not cap.isOpened():
        return None
    ok, kare = cap.read()
    cap.release()
    if not ok or kare is None:
        return None

    h, w = kare.shape[:2]
    tw, th = 66, 66
    x0 = max(0, min(w - tw, w // 2 - tw // 2))
    y0 = max(0, min(h - th, h // 2 - th // 2))
    return kare[y0 : y0 + th, x0 : x0 + tw].copy()


def kare_bazli_degerlendir(
    video_yolu: Path,
    sablon: np.ndarray,
    kutular_json_yolu: Path | None,
    cevap_json_yolu: Path | None,
    esik: float = 0.75,
    nms_esik: float = 0.3,
    cizgi_x: int = 480,
) -> None:
    cap = cv2.VideoCapture(str(video_yolu))
    if not cap.isOpened():
        print(f"Video acilamadi: {video_yolu}")
        return

    if kutular_json_yolu is None or not kutular_json_yolu.exists():
        print(f"UYARI: Kutu JSON bulunamadi ({video_yolu.stem})")
        cap.release()
        return

    with open(kutular_json_yolu, "r", encoding="utf-8") as f:
        data = json.load(f)
    gt_kareler = data.get("kareler", [])
    kutu_boyutu = data.get("kutu_boyutu", [64, 64])

    th, tw = sablon.shape[:2]
    kw, kh = float(kutu_boyutu[0]), float(kutu_boyutu[1])
    eslesme_yaricapi = max(kw, kh) * 0.5

    tp = 0
    fp = 0
    fn = 0
    onceki_merkezler: list[tuple[float, float]] = []
    sayilan_merkezler: list[tuple[float, float, int]] = []
    gecis_sayisi = 0
    kare_no = 0

    while True:
        ok, kare = cap.read()
        if not ok or kare is None:
            break

        harita = cv2.matchTemplate(kare, sablon, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(harita >= esik)

        kutular = [[int(x), int(y), int(tw), int(th)] for x, y in zip(xs, ys)]
        skorlar = [float(harita[y, x]) for x, y in zip(xs, ys)]
        secili = cv2.dnn.NMSBoxes(kutular, skorlar, esik, nms_esik)

        tespit_merkezleri: list[tuple[float, float]] = []
        if len(secili) > 0:
            for idx in np.array(secili).flatten():
                x, y, bw, bh = kutular[idx]
                tespit_merkezleri.append((x + bw / 2.0, y + bh / 2.0))

        gt_hedefler = []
        if kare_no < len(gt_kareler):
            gt_hedefler = [
                (float(nesne["merkez_xy"][0]), float(nesne["merkez_xy"][1]))
                for nesne in gt_kareler[kare_no]
                if nesne.get("tur") == "hedef"
            ]

        eslesen_gt = set()
        kare_tp = 0
        for tx, ty in tespit_merkezleri:
            en_yakin_i = None
            en_kucuk_d = eslesme_yaricapi
            for i, (gx, gy) in enumerate(gt_hedefler):
                if i in eslesen_gt:
                    continue
                d = float(np.hypot(tx - gx, ty - gy))
                if d <= en_kucuk_d:
                    en_kucuk_d = d
                    en_yakin_i = i
            if en_yakin_i is not None:
                eslesen_gt.add(en_yakin_i)
                kare_tp += 1

        tp += kare_tp
        fp += len(tespit_merkezleri) - kare_tp
        fn += len(gt_hedefler) - len(eslesen_gt)

        for mx, my in tespit_merkezleri:
            if mx >= cizgi_x:
                for ox, oy in onceki_merkezler:
                    if ox < cizgi_x and np.hypot(mx - ox, my - oy) < 45.0:
                        zaten_sayildi = any(
                            np.hypot(mx - sx, my - sy) < 40.0 and (kare_no - sk) < 15
                            for (sx, sy, sk) in sayilan_merkezler
                        )
                        if not zaten_sayildi:
                            gecis_sayisi += 1
                            sayilan_merkezler.append((mx, my, kare_no))
                        break

        onceki_merkezler = tespit_merkezleri
        kare_no += 1

    cap.release()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    gt_gecis = None
    if cevap_json_yolu is not None and cevap_json_yolu.exists():
        with open(cevap_json_yolu, "r", encoding="utf-8") as f:
            gt_gecis = json.load(f).get("cizgiyi_gecen_hedef_parca")

    print(f"\n=== {video_yolu.name} | Esik: {esik:.2f} | Kare: {kare_no} ===")
    print(f"TP: {tp} | FP: {fp} | FN: {fn}")
    print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
    if gt_gecis is not None:
        print(f"Cizgi Gecis Sayimi -> Tahmin: {gecis_sayisi} | Dogru Cevap: {gt_gecis}")


def main() -> None:
    gorevler = [
        ("konveyor_kolay.mp4", "konveyor_kolay_kare_kutulari.json", "konveyor_kolay_dogru_cevap.json", 0.75),
        ("konveyor_zor.mp4", "konveyor_zor_kare_kutulari.json", "konveyor_zor_dogru_cevap.json", 0.75),
    ]

    for vid_ad, kutu_ad, cevap_ad, esik in gorevler:
        vid_yolu = dosya_bul(vid_ad)
        if vid_yolu is None:
            print(f"Video bulunamadi: {vid_ad}")
            continue
        sablon = sablon_hazirla(vid_yolu)
        if sablon is None:
            print(f"Sablon hazirlanamadi: {vid_ad}")
            continue
        kare_bazli_degerlendir(
            vid_yolu,
            sablon,
            dosya_bul(kutu_ad),
            dosya_bul(cevap_ad),
            esik=esik,
            cizgi_x=480,
        )


if __name__ == "__main__":
    main()
