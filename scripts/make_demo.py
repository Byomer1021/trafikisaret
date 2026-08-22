"""README icin demo gorseli uretir - plakalar ve yuzler bulaniklastirilmis.

Depo goruntu kabul etmiyor cunku karelerde plaka ve yuz var. Tek bir demo bunun
istisnasi degil: mahremiyet adimi ELLE degil KODLA yapiliyor, boylece hangi
bolgelerin neden bulaniklastirildigi denetlenebilir ve demo yeniden
uretilebilir kaliyor.

Bulaniklastirma hazir COCO modeliyle
------------------------------------
Koordinatlari elle yazmak kirilgan olurdu: kare degisince gecersizlesir ve
kimse fark etmez. Bunun yerine stok `yolov8n` (COCO) araclari ve insanlari
buluyor, o kutular bulaniklastiriliyor. Cömert davraniliyor - plakayi degil
butun araci kapatiyor - cunku burada yanlis tarafta hata yapmanin maliyeti
cirkin bir demodan cok daha yuksek.

Boru hatti ORIJINAL karede calisiyor
------------------------------------
Onemli ayrinti: isaret tespiti bulaniklastirilmamis goruntude yapiliyor,
kutular sonra bulanik kopyanin uzerine ciziliyor. Tersi yapilsaydi demo,
modelin gercekte gormedigi bir goruntudeki davranisini gosterirdi - yani
modeli oldugundan farkli tanitirdi. Bulaniklik bir sunum katmani, girdi degil.

Kullanim:
    python scripts/make_demo.py
    python scripts/make_demo.py --frames maltepe_01711 istanbul_gece_01425
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

#: COCO siniflari: insan ve butun arac turleri.
GIZLENECEK = {0, 1, 2, 3, 5, 7}  # person, bicycle, car, motorcycle, bus, truck

#: Demoya girecek kareler - her kosuldan biri. Yalnizca en iyi kareyi
#: koymak, README'nin elestirdigi seyin ta kendisi olurdu; gece karesi
#: modelin zorlandigi yeri gosteriyor ve bilincli olarak duruyor.
VARSAYILAN = ["maltepe_01711", "istabul_yagmur_00735", "istanbul_gece_01425"]

BASLIK = {
    "maltepe": "gunduz",
    "istabul_yagmur": "yagmur",
    "istanbul_gece": "gece",
}


def kareyi_bul(stem: str) -> Path | None:
    for yer in (ROOT / "data" / "frames",
                *(ROOT / "data" / "dataset_agnostic" / b / "images"
                  for b in ("train", "val", "test"))):
        p = yer / f"{stem}.jpg"
        if p.is_file():
            return p
    return None


def gizle(frame: np.ndarray, coco, conf: float = 0.25) -> tuple[np.ndarray, int]:
    """Insan ve araclari bulaniklastirir; kac bolge gizlendigini dondurur."""
    out = frame.copy()
    result = coco.predict(frame, conf=conf, verbose=False)[0]
    n = 0
    for box in result.boxes:
        if int(box.cls[0]) not in GIZLENECEK:
            continue
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        # Kenarlardan biraz tasir: kutu sinirinda kalan plaka koseleri
        # okunabilir kalmasin.
        pad = 6
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2 = min(out.shape[1], x2 + pad)
        y2 = min(out.shape[0], y2 + pad)
        kesit = out[y1:y2, x1:x2]
        if kesit.size == 0:
            continue
        # Cekirdek bolge boyutuyla olcekleniyor: kucuk bir araca sabit
        # cekirdek uygulamak yetersiz bulaniklik birakiyor.
        k = max(9, (min(kesit.shape[:2]) // 2) | 1)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(kesit, (k, k), 0)
        n += 1
    return out, n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--frames", nargs="*", default=VARSAYILAN)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "demo.jpg")
    parser.add_argument("--width", type=int, default=900)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from detect_signs import DETECTOR, CLASSIFIER, load_models, process, write_image
    from ultralytics import YOLO

    detector, classifier = load_models(DETECTOR, CLASSIFIER, args.device)
    coco = YOLO("yolov8n.pt")

    satirlar = []
    for stem in args.frames:
        path = kareyi_bul(stem)
        if path is None:
            print(f"ATLANDI: {stem} bulunamadi")
            continue
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"ATLANDI: {stem} okunamadi")
            continue

        # Once tespit ORIJINAL uzerinde - bulaniklik girdiyi degistirmemeli.
        _, bulunan = process(frame, detector, classifier, args.conf, 960,
                             0.50, args.device)
        gizli, kac = gizle(frame, coco)

        # Kutular bulanik kopyanin uzerine ciziliyor.
        # Ust uste duran levhalarda (ayni direkte iki tabela) etiketler
        # cakisiyordu ve ikisi de okunmaz oluyordu. Yerlesim, dolu
        # dikdortgenleri takip edip bos yer buluyor.
        dolu: list[tuple[int, int, int, int]] = []

        def cakisiyor(r):
            return any(not (r[2] < o[0] or r[0] > o[2] or
                            r[3] < o[1] or r[1] > o[3]) for o in dolu)

        for f in sorted(bulunan, key=lambda f: f["kutu"][1]):
            x1, y1, x2, y2 = f["kutu"]
            biliniyor = f["sinif"] is not None
            renk = (60, 220, 60) if biliniyor else (60, 170, 235)
            etiket = (f"{f['sinif']} {f['olasilik']:.2f}" if biliniyor
                      else f"? {f['olasilik']:.2f}")
            cv2.rectangle(gizli, (x1, y1), (x2, y2), renk, 3)

            (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            for ty in [y1 - 8, y2 + th + 8] + [y2 + th + 8 + k * (th + 8)
                                               for k in range(1, 5)]:
                kutu = (x1, ty - th - 4, x1 + tw, ty + 4)
                if not cakisiyor(kutu) and 0 <= kutu[1] and kutu[3] < gizli.shape[0]:
                    break
            dolu.append(kutu)
            # Yaziyi zeminden ayirmak icin ince koyu bir seritte.
            cv2.rectangle(gizli, (kutu[0] - 3, kutu[1] - 2),
                          (kutu[2] + 3, kutu[3]), (18, 18, 18), -1)
            cv2.putText(gizli, etiket, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, renk, 2, cv2.LINE_AA)

        kaynak = stem.rpartition("_")[0]
        baslik = f"{BASLIK.get(kaynak, kaynak)}  -  {len(bulunan)} isaret"
        cv2.rectangle(gizli, (0, 0), (gizli.shape[1], 44), (18, 18, 18), -1)
        cv2.putText(gizli, baslik, (14, 31), cv2.FONT_HERSHEY_SIMPLEX,
                    0.85, (235, 235, 235), 2, cv2.LINE_AA)

        olcek = args.width / gizli.shape[1]
        satirlar.append(cv2.resize(
            gizli, (args.width, int(gizli.shape[0] * olcek)),
            interpolation=cv2.INTER_AREA))
        print(f"{stem:<26} {len(bulunan)} isaret, {kac} bolge gizlendi")

    if not satirlar:
        raise SystemExit("Hicbir kare islenemedi.")

    write_image(args.out, np.vstack(satirlar))
    print(f"\nyazildi -> {args.out}")
    print("Bulaniklik yalnizca bu demoya uygulandi; egitim verisi ham kaldi.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
