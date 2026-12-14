from pathlib import Path
import cv2
import numpy as np


def ilk_dosyayi_bul(adaylar: list[Path]) -> Path | None:
    for yol in adaylar:
        if yol.exists():
            return yol
    return None


def main() -> None:
    masaustu = Path.home() / "Desktop"
    calisma = Path.cwd()

    fikstur_yolu = ilk_dosyayi_bul([
        masaustu / "fikstur_A.png",
        masaustu / "fikstur_A.jpg",
        calisma / "fikstur_A.png",
        calisma / "fikstur_A.jpg",
    ])
    sablon_yolu = ilk_dosyayi_bul([
        masaustu / "sablon_parca.png",
        calisma / "sablon_parca.png",
    ])

    if fikstur_yolu is None or sablon_yolu is None:
        print("fikstur_A veya sablon_parca.png bulunamadi.")
        return

    fikstur = cv2.imread(str(fikstur_yolu), cv2.IMREAD_COLOR)
    sablon = cv2.imread(str(sablon_yolu), cv2.IMREAD_COLOR)
    if fikstur is None or sablon is None:
        print("Goruntuler okunamadi.")
        return

    h, w = sablon.shape[:2]

    yontemler = [
        ("TM_SQDIFF", cv2.TM_SQDIFF, True),
        ("TM_SQDIFF_NORMED", cv2.TM_SQDIFF_NORMED, True),
        ("TM_CCORR", cv2.TM_CCORR, False),
        ("TM_CCORR_NORMED", cv2.TM_CCORR_NORMED, False),
        ("TM_CCOEFF", cv2.TM_CCOEFF, False),
        ("TM_CCOEFF_NORMED", cv2.TM_CCOEFF_NORMED, False),
    ]

    harita_panelleri = []
    cizimli_paneller = []

    for ad, mod, en_kucuk_iyi in yontemler:
        harita = cv2.matchTemplate(fikstur, sablon, mod)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(harita)

        if en_kucuk_iyi:
            skor = min_val
            top_left = min_loc
        else:
            skor = max_val
            top_left = max_loc

        merkez_x = top_left[0] + w // 2
        merkez_y = top_left[1] + h // 2
        print(f"{ad:18s} -> skor: {skor:12.4f} | sol_ust: {top_left} | merkez: ({merkez_x}, {merkez_y})")

        harita_norm = cv2.normalize(harita, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if en_kucuk_iyi:
            harita_norm = 255 - harita_norm
        harita_renkli = cv2.applyColorMap(harita_norm, cv2.COLORMAP_JET)
        harita_renkli = cv2.resize(harita_renkli, (360, 254))
        cv2.putText(
            harita_renkli,
            ad,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        harita_panelleri.append(harita_renkli)

        kopya = fikstur.copy()
        bottom_right = (top_left[0] + w, top_left[1] + h)
        cv2.rectangle(kopya, top_left, bottom_right, (0, 255, 0), 2)
        cv2.circle(kopya, (merkez_x, merkez_y), 4, (0, 0, 255), -1)
        kopya = cv2.resize(kopya, (360, 254))
        cv2.putText(
            kopya,
            f"{ad}: ({merkez_x},{merkez_y})",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )
        cizimli_paneller.append(kopya)

    yan_yana_haritalar = np.hstack(harita_panelleri)
    yan_yana_cizimler = np.hstack(cizimli_paneller)

    cv2.imwrite("skor_haritalari_6.png", yan_yana_haritalar)
    cv2.imwrite("eslesme_6_yontem.png", yan_yana_cizimler)

    cv2.imshow("6 Yontem Skor Haritalari", yan_yana_haritalar)
    cv2.imshow("6 Yontem En Iyi Konum", yan_yana_cizimler)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
