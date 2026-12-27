"""README'deki demo gorselini uretir. Araclar ve insanlar bulaniklastirilmis.

Depoda goruntu yok, cunku karelerde plaka ve yuz var. Demo bu kuralin disinda
degil: gizleme elle degil kodla yapiliyor, yani hangi bolgenin neden kapandigi
denetlenebilir ve gorsel yeniden uretilebilir.

Hazir COCO modeli araclari ve insanlari buluyor, kutunun tamami bulaniklasiyor.
Plakayi tek basina kapatmak daha zarif olurdu ama kacirmanin bedeli cirkin bir
demodan agir.

Cizilen cevaplar o kareyi egitimde hic gormemis modellerin (bes kattan kendi
kati), `results/named_detections.csv` dosyasindan okunuyor. Yayimlanan agirliklar
butun karelerle egitildi, onlarla cizilen bir demo ezberi gosterirdi. Modeller
bulaniklastirilmamis kareyi gordu, kutular sonra ciziliyor.

Kullanim:
    python scripts/make_demo.py
    python scripts/make_demo.py --frames maltepe_01711 istanbul_gece_01425
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from detect_signs import CONF, DARK, Sign, draw, read_image, write_image
from evaluate import together
from metrics import ROOT, read_csv, source_of
from train_classifier import OTHER

#: COCO siniflari: insan, bisiklet, otomobil, motosiklet, otobus, kamyon.
HIDE = [0, 1, 2, 3, 5, 7]
#: Her kosuldan bir kare. v1'in demosuyla ayni kareler, yani ikisi yan yana konabilir.
FRAMES = ["maltepe_01711", "istabul_yagmur_00735", "istanbul_gece_01425"]
#: Gorsel README'de de iki dilli sitede de duruyor.
TITLE = {"maltepe": "gunduz (day)", "istabul_yagmur": "yagmur (rain)", "istanbul_gece": "gece (night)"}


def answers(name: str) -> list[Sign]:
    """Kareyi gormemis modellerin o karedeki cevaplari, yayimlanan esikle."""
    return [Sign(tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2")), r["score"],
                 None if r["said"] == OTHER else r["said"], float(r["chance"]))
            for r in together(read_csv(ROOT / "results" / "named_detections.csv"))
            if r["frame"] == name and r["score"] >= CONF]


def hide(frame: np.ndarray, coco) -> tuple[np.ndarray, int]:
    """Insan ve araclari bulaniklastirir, kac bolge kapandigini da verir."""
    out = frame.copy()
    # Esik dusuk: fazladan kapanan bir bolge zararsiz, acikta kalan plaka degil.
    boxes = coco.predict(frame, conf=0.10, imgsz=1280, classes=HIDE, device="cpu",
                         verbose=False)[0].boxes.xyxy.numpy().astype(int)
    pad = round(frame.shape[1] / 320)
    for x1, y1, x2, y2 in boxes:
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        part = out[y1:y2 + pad, x1:x2 + pad]
        # Cekirdek kutuyla buyuyor, yoksa yakindaki arac okunur kalirdi.
        k = max(9, (min(part.shape[:2]) // 2) | 1)
        out[y1:y2 + pad, x1:x2 + pad] = cv2.GaussianBlur(part, (k, k), 0)
    return out, len(boxes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--frames", nargs="+", default=FRAMES)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "demo.jpg")
    parser.add_argument("--width", type=int, default=1200)
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    coco, rows = YOLO("yolov8n.pt"), []
    for name in args.frames:
        frame = read_image(ROOT / "data" / "frames_native" / f"{name}.jpg")
        signs = answers(name)
        hidden, count = hide(frame, coco)
        shown = draw(hidden, signs)
        shown = cv2.resize(shown, (args.width, round(shown.shape[0] * args.width / shown.shape[1])),
                           interpolation=cv2.INTER_AREA)
        cv2.rectangle(shown, (0, 0), (args.width, 34), DARK, -1)
        cv2.putText(shown, f"{TITLE[source_of(name)]}  -  {len(signs)} levha (signs)", (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 2, cv2.LINE_AA)
        rows.append(shown)
        print(f"{name:<24} {len(signs)} levha, {count} bolge gizlendi")
    write_image(args.out, np.vstack(rows))
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
