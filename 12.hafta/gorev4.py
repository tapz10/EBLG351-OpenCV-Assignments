import json
from pathlib import Path
import cv2
import numpy as np


def ilk_dosyayi_bul(adaylar: list[Path]) -> Path | None:
    for yol in adaylar:
        if yol.exists():
            return yol
    return None


def sablon_hazirla(masaustu: Path, calisma: Path, video_yolu: Path) -> np.ndarray | None:
    sablon_yolu = ilk_dosyayi_bul([
        masaustu / "sablon_konveyor.png",
        calisma / "sablon_konveyor.png",
    ])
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
    cx, cy = w // 2, h // 2
    x0 = max(0, min(w - tw, cx - tw // 2))
    y0 = max(0, min(h - th, cy - th // 2))
    return kare[y0 : y0 + th, x0 : x0 + tw].copy()


def videoyu_say(
    video_yolu: Path,
    sablon: np.ndarray,
    json_yolu: Path | None,
    cizgi_x: int = 480,
    esik: float = 0.75,
    nms_esik: float = 0.3,
    goster: bool = False,
) -> None:
    cap = cv2.VideoCapture(str(video_yolu))
    if not cap.isOpened():
        print(f"Video acilamadi: {video_yolu}")
        return

    th, tw = sablon.shape[:2]
    onceki_merkezler: list[tuple[float, float]] = []
    sayilan_merkezler: list[tuple[float, float, int]] = []
    gecis_sayisi = 0
    gecis_kareleri: list[int] = []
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

        mevcut_merkezler: list[tuple[float, float]] = []
        if len(secili) > 0:
            for idx in np.array(secili).flatten():
                x, y, bw, bh = kutular[idx]
                mevcut_merkezler.append((x + bw / 2.0, y + bh / 2.0))

        for mx, my in mevcut_merkezler:
            if mx >= cizgi_x:
                en_yakin_onceki = None
                min_mesafe = 45.0
                for ox, oy in onceki_merkezler:
                    d = float(np.hypot(mx - ox, my - oy))
                    if d < min_mesafe:
                        min_mesafe = d
                        en_yakin_onceki = (ox, oy)

                if en_yakin_onceki is not None and en_yakin_onceki[0] < cizgi_x:
                    zaten_sayildi = any(
                        np.hypot(mx - sx, my - sy) < 40.0 and (kare_no - sk) < 15
                        for (sx, sy, sk) in sayilan_merkezler
                    )
                    if not zaten_sayildi:
                        gecis_sayisi += 1
                        gecis_kareleri.append(kare_no)
                        sayilan_merkezler.append((mx, my, kare_no))

        onceki_merkezler = mevcut_merkezler

        if goster:
            cizim = kare.copy()
            cv2.line(cizim, (cizgi_x, 0), (cizgi_x, cizim.shape[0]), (0, 255, 255), 2)
            for mx, my in mevcut_merkezler:
                cv2.circle(cizim, (int(mx), int(my)), 6, (0, 255, 0), -1)
            cv2.putText(
                cizim,
                f"Kare: {kare_no} | Sayim: {gecis_sayisi}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.imshow(video_yolu.name, cizim)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        kare_no += 1

    cap.release()
    if goster:
        cv2.destroyAllWindows()

    print(f"\n=== {video_yolu.name} | Islenen Kare: {kare_no} | Esik: {esik:.2f} ===")
    print(f"Tahmin edilen hedef gecis sayisi (x={cizgi_x}): {gecis_sayisi}")
    print(f"Tahmin edilen gecis kareleri: {gecis_kareleri}")

    if json_yolu is not None and json_yolu.exists():
        with open(json_yolu, "r", encoding="utf-8") as f:
            gt = json.load(f)
        gt_hedef_sayisi = gt.get("cizgiyi_gecen_hedef_parca")
        gt_kareler = [
            g["kare"] for g in gt.get("gecisler", []) if g.get("tur") == "hedef"
        ]
        print(f"Dogru cevap hedef sayisi: {gt_hedef_sayisi} | Fark: {gecis_sayisi - int(gt_hedef_sayisi)}")
        print(f"Dogru cevap hedef kareleri: {gt_kareler}")


def main() -> None:
    masaustu = Path.home() / "Desktop"
    calisma = Path.cwd()

    videolar = [
        (
            ilk_dosyayi_bul([masaustu / "konveyor_kolay.mp4", calisma / "konveyor_kolay.mp4"]),
            ilk_dosyayi_bul([
                masaustu / "konveyor_kolay_dogru_cevap.json",
                calisma / "konveyor_kolay_dogru_cevap.json",
            ]),
            0.75,
        ),
        (
            ilk_dosyayi_bul([masaustu / "konveyor_zor.mp4", calisma / "konveyor_zor.mp4"]),
            ilk_dosyayi_bul([
                masaustu / "konveyor_zor_dogru_cevap.json",
                calisma / "konveyor_zor_dogru_cevap.json",
            ]),
            0.65,
        ),
    ]

    for vid_yolu, json_yolu, esik in videolar:
        if vid_yolu is None:
            continue
        sablon = sablon_hazirla(masaustu, calisma, vid_yolu)
        if sablon is None:
            print(f"Sablon hazirlanamadi: {vid_yolu}")
            continue
        videoyu_say(vid_yolu, sablon, json_yolu, cizgi_x=480, esik=esik, goster=False)


if __name__ == "__main__":
    main()
