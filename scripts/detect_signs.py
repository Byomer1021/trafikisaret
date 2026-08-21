"""Iki asamali boru hatti: bul, sonra tani.

Asama 1 sinif bagimsiz dedektor kareden kutulari cikariyor, Asama 2
siniflandirici her kirpmaya bakip hangi levha oldugunu soyluyor. Bolunmenin
sebebi veri: yuzlerce kutu 23 sinifa dagilinca dedektor icin kullanilamaz hale
geliyor, tek sinifta toplaninca hepsi dedektoru besliyor ve sinif ayrimi her
kutunun basli basina bir ornek oldugu kirpma problemine kaliyor. (Kesin sayilar
README'de; her etiketleme turunda degistigi icin buraya yazilmiyor.)

"Bilmiyorum" bir cevaptir
------------------------
Siniflandirici yalnizca esigi gecen siniflari biliyor; veri setinde 23 etiket
var ve yolda bunlarin disinda levhalar da bulunuyor. Desteklenmeyen bir levha
gorunce model yine de bildigi siniflardan birini secer - secmek zorundadir. Bu
yuzden guven esigi var: en yuksek olasilik esigin altindaysa cikti sinif adi
degil `?` oluyor.

Bu, cop sinifi egitmeye tercih edildi. Cop sinifi ne ogrendigi olculemeyen bir
sey uretir; esik ise ayarlanabilir ve nerede durdugu olculebilir.

Cikarim cozunurlugu
-------------------
Dedektor 960'ta calisiyor, egitildigi 640'ta degil. Olculdu: ayni agirlikla
duyarlik 640'ta 0.379, 960'ta 0.724, 1280'de 0.448. Ayrintisi
docs/dedektor-olcumleri.md icinde.

Kullanim:
    python scripts/detect_signs.py kare.jpg
    python scripts/detect_signs.py video.mkv --out cikti.mp4 --start 60 --end 90
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

DETECTOR = ROOT / "runs" / "det_960" / "weights" / "best.pt"
CLASSIFIER = ROOT / "runs" / "cls_128" / "weights" / "best.pt"

#: Siniflandirici bu olasiligin altinda kalirsa levha "?" olarak isaretlenir.
#: On dort sinifta rastgele tahmin 0.07; esik bunun cok uzerinde olmali ki
#: "biliyorum" demesi bir sey ifade etsin.
DEFAULT_MIN_PROB = 0.50

#: Dedektor esigi. On-isaretlemede dusuk tutuluyordu cunku fazladan kutunun
#: maliyeti bir tus basimiydi; burada cikti insana gosteriliyor ve yanlis
#: kutu dogrudan hata gibi gorunuyor, o yuzden daha yuksek.
DEFAULT_CONF = 0.30

#: Kirpmaya eklenen kenar payi - siniflandirici bu payla egitildi.
CROP_PAD = 0.15

BILINMIYOR = (60, 170, 235)
BILINIYOR = (60, 220, 60)


def load_models(detector: Path, classifier: Path, device: str):
    from ultralytics import YOLO
    if not detector.is_file():
        raise SystemExit(f"Dedektor yok: {detector}\n"
                         f"Once: python scripts/train_detector.py --imgsz 960")
    if not classifier.is_file():
        raise SystemExit(f"Siniflandirici yok: {classifier}\n"
                         f"Once: python scripts/train_classifier.py")
    return YOLO(str(detector)), YOLO(str(classifier))


def crop_with_pad(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                  pad: float = CROP_PAD) -> np.ndarray | None:
    """Kutuyu kenar payiyla kirpar - egitimdeki kirpmalarla ayni sekilde.

    Pay onemli: siniflandirici %15 payli kirpmalarla egitildi ve levhanin dis
    cizgisi (ucgen mi daire mi) tam o payin icinde kaliyor. Sifir payla kirpmak
    modele egitimde hic gormedigi bir goruntu verir.
    """
    height, width = frame.shape[:2]
    dx = int((x2 - x1) * pad / 2)
    dy = int((y2 - y1) * pad / 2)
    x1, y1 = max(0, x1 - dx), max(0, y1 - dy)
    x2, y2 = min(width, x2 + dx), min(height, y2 + dy)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return frame[y1:y2, x1:x2]


def write_image(target: Path, image: np.ndarray) -> None:
    """Diske yazar ve GERCEKTEN yazildigini dogrular.

    cv2.imwrite basarisiz oldugunda istisna atmiyor, False donuyor. Klasor
    yoksa dosya hic olusmuyor ama betik "yazildi" diye rapor ediyordu - yani
    hicbir sey uretmeden basarili gorunuyordu. Ciktinin varligini iddia eden
    bir satir, o iddiayi dogrulamak zorunda.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), image):
        raise SystemExit(f"Yazilamadi: {target}")


def pretty(name: str) -> str:
    """`14_yaya_gecidi_uyari` -> `yaya gecidi uyari`."""
    return name.split("_", 1)[-1].replace("_", " ")


def process(frame: np.ndarray, detector, classifier, conf: float, imgsz: int,
            min_prob: float, device: str) -> tuple[np.ndarray, list[dict]]:
    result = detector.predict(frame, conf=conf, imgsz=imgsz,
                              iou=0.45, device=device, verbose=False)[0]
    out = frame.copy()
    found = []

    for box in result.boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        crop = crop_with_pad(out, x1, y1, x2, y2)
        if crop is None:
            continue
        probs = classifier.predict(crop, device=device, verbose=False)[0].probs
        prob = float(probs.top1conf)
        name = classifier.names[int(probs.top1)]

        biliniyor = prob >= min_prob
        etiket = f"{pretty(name)} {prob:.2f}" if biliniyor else f"? {prob:.2f}"
        color = BILINIYOR if biliniyor else BILINMIYOR

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        # Yazi kutunun ustune; kadraj disina tasarsa altina.
        ty = y1 - 6 if y1 > 20 else y2 + 16
        cv2.putText(out, etiket, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    color, 2, cv2.LINE_AA)
        found.append({
            "kutu": (x1, y1, x2, y2),
            "sinif": pretty(name) if biliniyor else None,
            "olasilik": prob,
            "dedektor": float(box.conf[0]),
        })
    return out, found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="Goruntu ya da video")
    parser.add_argument("--detector", type=Path, default=DETECTOR)
    parser.add_argument("--classifier", type=Path, default=CLASSIFIER)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--min-prob", type=float, default=DEFAULT_MIN_PROB,
                        help="Altinda kalan tahminler '?' olarak isaretlenir")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--start", type=float, default=0.0, help="Video: baslangic sn")
    parser.add_argument("--end", type=float, default=None, help="Video: bitis sn")
    parser.add_argument("--every", type=int, default=1,
                        help="Video: kac karede bir islensin")
    args = parser.parse_args(argv)

    if not args.source.exists():
        raise SystemExit(f"Kaynak yok: {args.source}")

    detector, classifier = load_models(args.detector, args.classifier, args.device)
    print(f"dedektor      : {args.detector.parent.parent.name}")
    print(f"siniflandirici: {args.classifier.parent.parent.name} "
          f"({len(classifier.names)} sinif)")
    print(f"esikler       : dedektor {args.conf}, siniflandirici {args.min_prob}\n")

    if args.source.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        frame = cv2.imread(str(args.source))
        if frame is None:
            raise SystemExit(f"Goruntu okunamadi: {args.source}")
        out, found = process(frame, detector, classifier, args.conf, args.imgsz,
                             args.min_prob, args.device)
        target = args.out or args.source.with_name(f"{args.source.stem}_isaretli.jpg")
        write_image(target, out)
        for f in found:
            ad = f["sinif"] or "? (esigin altinda)"
            print(f"  {ad:<24} olasilik {f['olasilik']:.2f}  "
                  f"dedektor {f['dedektor']:.2f}")
        print(f"\n{len(found)} kutu -> {target}")
        return 0

    capture = cv2.VideoCapture(str(args.source))
    if not capture.isOpened():
        raise SystemExit(f"Video acilamadi: {args.source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)

    target = args.out or args.source.with_name(f"{args.source.stem}_isaretli.mp4")
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps / args.every, (width, height))
    if not writer.isOpened():
        raise SystemExit(f"Video yazici acilamadi: {target}")

    started = time.perf_counter()
    islenen = kutu = bilinmeyen = 0
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if args.end is not None and capture.get(cv2.CAP_PROP_POS_MSEC) / 1000 > args.end:
            break
        if index % args.every:
            index += 1
            continue
        out, found = process(frame, detector, classifier, args.conf, args.imgsz,
                             args.min_prob, args.device)
        writer.write(out)
        islenen += 1
        kutu += len(found)
        bilinmeyen += sum(1 for f in found if f["sinif"] is None)
        if islenen % 20 == 0:
            print(f"  {islenen} kare, {kutu} kutu", flush=True)
        index += 1

    capture.release()
    writer.release()
    gecen = time.perf_counter() - started
    print(f"\n{islenen} kare islendi, {kutu} kutu "
          f"({bilinmeyen} tanesi esigin altinda '?')")
    if islenen:
        print(f"{gecen / islenen:.2f} sn/kare (CPU) -> {target}")
        print("\nBu gercek zamanli DEGIL ve oyle olmasi da hedeflenmedi;")
        print("on raporda kapsam disi yazildi.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
