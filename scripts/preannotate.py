"""Asama 1 dedektoruyle yeni kareler icin kutu ONERISI uretir.

Amac etiketlemeyi hizlandirmak: insan bos ekrana kutu cizmek yerine hazir
kutuyu kabul ediyor ya da reddediyor. Etiket butcesi ~5 saat ve ilk parti elle
cizilerek gecti; ikinci parti bu sayede belirgin ucuzlamali.

Oneri ETIKET DEGILDIR
---------------------
Cikti `data/frames/*.txt` icine YAZILMAZ, ayri bir klasore yazilir. Sebep tek
cumlelik ama projeyi bitirebilecek cinsten: model kendi tahminini gercek etiket
sayip onunla egitilirse ogrendigi sey veri degil kendi onyargisi olur - kacirdigi
levhalari kacirmaya devam eder ve olculen mAP bunu gostermez, cunku ayni hata hem
tahminde hem "gercekte" bulunur. Bu yuzden her oneri insan onayindan geciyor;
label.py onerileri farkli renkte cizer ve onaylanmayani kaydetmez.

Ayrica dedektor SINIF BAGIMSIZ: "burada bir isaret var" diyor, hangisi oldugunu
soylemiyor. Yani oneri yalnizca kutu geometrisi; sinifi her zaman insan veriyor.

Cikarim cozunurlugu 960, egitim 640 iken
-----------------------------------------
Dedektor 640 pikselde egitildi ama ONERI URETIRKEN 960'ta calistiriliyor.
Bu tuhaf gorunuyor, olculdugu icin boyle. Ayni agirlikla, ayni test kumesinde
(17 kare, 29 kutu), en dusuk esikte duyarlik:

    640 px  ->  0.379   (29 kutunun 11'i)
    960 px  ->  0.724   (29 kutunun 21'i)
   1280 px  ->  0.448

Kutu medyani 39x33 piksel; 640'a olceklenince bu ~13 piksele iniyor ve
dedektorun cozebilecegi sinirin altina giriyor. 960'ta ~20 piksel kaliyor.
1280'in daha KOTU cikmasi da bilgi: egitim cozunurlugundan fazla uzaklasinca
ozellikler artik ogrenilene benzemiyor. Yani "buyuk hep daha iyi" degil,
optimum var ve olcmeden bulunmuyor.

Not: 29 kutuluk bir kumede 0.72 ile 0.66 arasindaki fark gurultu. 0.38 ile
0.72 arasindaki fark (11 kutuya karsi 21) gurultu degil.

Mukerrer kutular: bastirma esigi 0.45
--------------------------------------
Ultralytics'in varsayilan NMS esigi 0.7 ve bu, ayni levhanin ustune ust uste
uc kutu birakiyordu - insanin her birini ayri ayri reddetmesi gerekiyordu.
0.45'e cekildi. Ayni test kumesinde olculdu:

    NMS      duyarlik   fazla kutu/kare  (esik 0.10)
    0.70       0.655          0.47
    0.45       0.655          0.35
    0.30       0.655          0.35

Duyarlik hic degismiyor, gereksiz kutu ucte bir azaliyor. 0.30'a inmenin ek
faydasi yok.

Esik tahmin edilmiyor, olculuyor
--------------------------------
On-isaretlemede hatalarin maliyeti simetrik degil:
  - KACIRILAN levha pahali: insan onu yine sifirdan cizmek zorunda, ustelik
    "kutu yok demek ki isaret yok" yanilgisina dusme riski var.
  - FAZLA kutu ucuz: bir tusla reddediliyor.
Yani esik dusuk, duyarlik yuksek tutulmali. `--calibrate` bunu tahmin etmek
yerine ayrilmis test kumesinde olcer: her esik icin duyarlik ve kare basina
oneri sayisi. Secim o tablodan yapilir.

Kullanim:
    python scripts/preannotate.py --calibrate
    python scripts/preannotate.py --frames data/frames_yeni --conf 0.15
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_WEIGHTS = ROOT / "runs" / "det_640" / "weights" / "best.pt"

#: Bir onerinin gercek kutuyu "bulmus" sayilmasi icin gereken ortusme.
#: On-isaretlemede kutu zaten elle duzeltilebiliyor, o yuzden esik gevsek:
#: kabaca dogru yerdeki kutu isi goruyor.
MATCH_IOU = 0.4

Box = tuple[float, float, float, float]


def read_yolo(path: Path) -> list[Box]:
    """YOLO etiketini (cx, cy, w, h) listesine cevirir; sinif alani atilir."""
    if not path.exists():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5:
            cx, cy, w, h = (float(v) for v in parts[1:])
            boxes.append((cx, cy, w, h))
    return boxes


def iou(a: Box, b: Box) -> float:
    """Iki normalize kutunun kesisim/birlesim orani."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def predict(
    model, images: list[Path], conf: float, imgsz: int, nms_iou: float = 0.45
) -> Iterator[tuple[Path, list[tuple[Box, float]]]]:
    """Her kare icin (kutu, skor) listesi uretir.

    `nms_iou` bastirma esigi. Varsayilan 0.7 ile ayni levhanin ustune ust uste
    uc kutu dusuyordu ve bunlari tek tek reddetmek insanin isini artiriyordu.
    """
    for image in images:
        result = model.predict(str(image), conf=conf, imgsz=imgsz, iou=nms_iou,
                               verbose=False)[0]
        boxes = [
            ((*box.xywhn[0].tolist(),), float(box.conf[0]))
            for box in result.boxes
        ]
        yield image, boxes


def calibrate(
    model,
    images: list[Path],
    imgsz: int,
    thresholds: list[float],
    label_of: Callable[[Path], Path],
    nms_iou: float = 0.45,
) -> None:
    """Ayrilmis kumede esik ile duyarlik dengesini olcer.

    `label_of` etiket dosyasini bulur: veri seti klasorlerinde etiketler
    `labels/` altinda ayri durur, ham `data/frames` icinde ise goruntunun
    yaninda.
    """
    truth = {p: read_yolo(label_of(p)) for p in images}
    total_truth = sum(len(v) for v in truth.values())
    if not total_truth:
        raise SystemExit("Bu kumede hic etiket yok; kalibrasyon yapilamaz.")

    # En dusuk esikte bir kez tahmin al, sonra skora gore filtrele: ayni
    # goruntuyu yedi kez modelden gecirmenin anlami yok.
    lowest = min(thresholds)
    cached = dict(predict(model, images, lowest, imgsz, nms_iou))

    header = (f"{'esik':>6} {'duyarlik':>9} {'bulunan':>8} {'oneri':>7} "
              f"{'oneri/kare':>11} {'fazla/kare':>11}")
    print(f"\n{len(images)} kare, {total_truth} gercek kutu\n")
    print(header)
    print("-" * len(header))

    for threshold in thresholds:
        found = suggested = 0
        for image, scored in cached.items():
            kept = [box for box, score in scored if score >= threshold]
            suggested += len(kept)
            used: set[int] = set()
            for gt in truth[image]:
                # Her gercek kutu en fazla bir oneriyle eslesir, yoksa tek
                # levhanin ustundeki kutu yigini duyarligi sisirir.
                best, best_iou = None, MATCH_IOU
                for i, box in enumerate(kept):
                    if i in used:
                        continue
                    score = iou(gt, box)
                    if score >= best_iou:
                        best, best_iou = i, score
                if best is not None:
                    used.add(best)
                    found += 1
        recall = found / total_truth
        print(f"{threshold:>6.2f} {recall:>9.3f} {found:>8} {suggested:>7} "
              f"{suggested / len(images):>11.2f} "
              f"{(suggested - found) / len(images):>11.2f}")

    print("\nOn-isaretlemede duyarlik onceliklidir: kacirilan levhayi insan")
    print("sifirdan cizer, fazla kutuyu bir tusla siler. Kume kucuk oldugu icin")
    print("bu tablo esigi kabaca konumlandirir, kesin degerini vermez.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--frames", type=Path, default=ROOT / "data" / "frames")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "suggestions")
    parser.add_argument("--conf", type=float, default=0.10,
                        help="Dusuk tutulur: kacirmak fazladan kutudan pahali")
    parser.add_argument("--imgsz", type=int, default=960,
                        help="Egitim 640'ta olsa da cikarim 960'ta daha iyi - olculdu")
    parser.add_argument("--nms-iou", type=float, default=0.45,
                        help="Bastirma esigi; dusuk = ayni levhaya daha az mukerrer kutu")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--calibrate", action="store_true",
        help="Esik tablosunu ayrilmis kumede olc, dosya yazma",
    )
    parser.add_argument(
        "--split", default="test",
        help="Kalibrasyon kumesi (varsayilan test - egitimde hic kullanilmadi)",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Etiketli kareler icin de oneri uret (varsayilan: yalnizca islenmemis)",
    )
    args = parser.parse_args(argv)

    if not args.weights.is_file():
        raise SystemExit(
            f"Agirlik yok: {args.weights}\nOnce: python scripts/train_detector.py"
        )

    from ultralytics import YOLO
    model = YOLO(str(args.weights))

    if args.calibrate:
        # Test kumesi ne egitimde ne erken durdurmada kullanildi. val en iyi
        # agirligi secmekte kullanildigi icin hafifce kirli sayilir.
        folder = ROOT / "data" / "dataset_agnostic" / args.split / "images"
        images = sorted(folder.glob("*.jpg"))
        if not images:
            raise SystemExit(f"Kare bulunamadi: {folder}")
        labels = folder.parent / "labels"
        calibrate(
            model, images, args.imgsz,
            [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50],
            lambda p: labels / f"{p.stem}.txt",
            args.nms_iou,
        )
        return 0

    images = sorted(args.frames.glob("*.jpg"))
    if not args.all:
        images = [p for p in images if not p.with_suffix(".txt").exists()]
    if not images:
        raise SystemExit(
            f"Islenmemis kare yok: {args.frames}\n"
            f"Etiketlenmislere de oneri istiyorsan --all ver."
        )

    args.out.mkdir(parents=True, exist_ok=True)
    total = frames_with = 0
    for image, scored in predict(model, images, args.conf, args.imgsz, args.nms_iou):
        lines = [
            f"{cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {score:.4f}"
            for (cx, cy, w, h), score in scored
        ]
        (args.out / f"{image.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        total += len(lines)
        frames_with += bool(lines)

    print(f"{len(images)} kare tarandi, esik {args.conf}")
    print(f"{total} oneri, {frames_with} karede en az bir kutu")
    print(f"yazildi -> {args.out}")
    print("\nBunlar ETIKET DEGIL, oneri. Onaylamak icin:")
    print(f"  python scripts/label.py --frames {args.frames} --suggest {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
