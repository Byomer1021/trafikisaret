"""Asama 2: kirpma uzerinde calisan isaret siniflandiricisini egitir.

Asama 1 "burada bir isaret var" diyor, bu model hangisi oldugunu soyluyor.
Girdi tam kare degil, kutunun kirpilmisi.

Neden dogruluk tek basina yaniltici
------------------------------------
Kume dengesiz: yaya_gecidi_uyari 71 egitim ornegi, duraklama_park_yasak 10.
Dogrulamada en kalabalik sinif 80 ornegin 22'si. Yani HICBIR SEY ogrenmeyip
her seferinde "yaya_gecidi_uyari" diyen bir model %27 dogruluk alir. Bu yuzden
betik once o taban cizgisini yazdiriyor; genel dogruluk ancak onun uzerindeki
fark kadar anlamli.

Asil bakilan sey SINIF BASINA duyarlik ve karisiklik matrisi. Genel dogrulugu
iki kalabalik sinif tasiyabilir ve az ornekli siniflarin tamamen kaybolmasi bu
sayida gorunmez.

Yatay cevirme KAPALI
--------------------
Siniflandiricida bu, dedektordekinden daha kritik. Aynali bir "sola donulmez"
gorsel olarak "saga donulmez"in ta kendisidir ve ikisi de sinif listesinde.
Cevirme acik olsa modele "bu iki sinif aynidir" diye ogretilmis olurdu - yani
veri cogaltmasi diye celiski beslenirdi. Su anki dokuz sinifta ikisi de esigin
altinda kaldi, ama ayar veriye gore degil kurala gore duruyor.

Kullanim:
    python scripts/train_classifier.py
    python scripts/train_classifier.py --sweep 64 128 224
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATA = ROOT / "data" / "crops_dataset"

#: Kucuk kumede asiri uyum hizli geliyor.
DEFAULT_PATIENCE = 20


def folder_counts(split: Path) -> Counter:
    counts: Counter = Counter()
    if not split.is_dir():
        return counts
    for folder in sorted(split.iterdir()):
        if folder.is_dir():
            counts[folder.name] = len(list(folder.glob("*.jpg")))
    return counts


def baseline(counts: Counter) -> tuple[str, float]:
    """Hep en kalabalik sinifi soyleyen modelin dogrulugu."""
    if not counts:
        return "", 0.0
    name, n = counts.most_common(1)[0]
    return name, n / sum(counts.values())


def evaluate(model, split: Path, imgsz: int, device: str) -> dict:
    """Sinif basina dogruluk ve karisiklik matrisi.

    Ultralytics'in kendi val'i genel dogrulugu veriyor; burada gereken sinif
    basina dokum, cunku dengesiz kumede genel sayi az ornekli siniflarin
    tamamen kayboldugunu gizliyor.
    """
    names = sorted(f.name for f in split.iterdir() if f.is_dir())
    index = {name: i for i, name in enumerate(names)}
    matrix = [[0] * len(names) for _ in names]

    for folder in sorted(split.iterdir()):
        if not folder.is_dir():
            continue
        gercek = index[folder.name]
        images = sorted(folder.glob("*.jpg"))
        if not images:
            continue
        for image in images:
            result = model.predict(str(image), imgsz=imgsz, device=device,
                                   verbose=False)[0]
            # Ultralytics kendi sinif sirasini kullaniyor; ada gore esle.
            ad = result.names[int(result.probs.top1)]
            if ad not in index:
                # Sessizce bir varsayilana dusmek tehlikeli olurdu: ilk
                # yazimda `index.get(ad, gercek)` yaziliydi ve taninmayan bir
                # ad DOGRU tahmin olarak sayilirdi. Eslesmeme, olculecek bir
                # sey degil duzeltilecek bir kusurdur.
                raise SystemExit(
                    f"Modelin bildigi '{ad}' sinifi kumede yok.\n"
                    f"Kume: {', '.join(names)}\n"
                    f"Agirlik baska bir kume ile egitilmis olabilir."
                )
            matrix[gercek][index[ad]] += 1

    return {"names": names, "matrix": matrix}


def print_report(report: dict) -> float:
    names, matrix = report["names"], report["matrix"]
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(len(names)))

    width = max(len(n) for n in names) + 2
    header = (f"{'sinif':<{width}}{'ornek':>7}{'dogru':>7}"
              f"{'duyarlik':>10}{'kesinlik':>10}")
    print(f"\n{header}")
    print("-" * len(header))
    duyarliklar = []
    for i, name in enumerate(names):
        n = sum(matrix[i])
        if not n:
            continue
        recall = matrix[i][i] / n
        # Kesinlik: bu sinifi tahmin ettiklerinin kaci gercekten oydu.
        # Duyarlik tek basina eksik - hicbir sinifi kacirmayip her seye
        # "yaya_gecidi_uyari" diyen model o sinifta 1.000 duyarlik alir.
        tahmin = sum(matrix[j][i] for j in range(len(names)))
        precision = matrix[i][i] / tahmin if tahmin else float("nan")
        duyarliklar.append(recall)
        isaret = "" if recall >= 0.5 else "   <- yarinin altinda"
        print(f"{name:<{width}}{n:>7}{matrix[i][i]:>7}"
              f"{recall:>10.3f}{precision:>10.3f}{isaret}")
    print("-" * len(header))
    print(f"{'GENEL':<{width}}{total:>7}{correct:>7}{correct / total:>10.3f}")
    if duyarliklar:
        print(f"{'sinif ortalamasi':<{width}}{'':>7}{'':>7}"
              f"{sum(duyarliklar) / len(duyarliklar):>10.3f}")
        print("\n(Sinif ortalamasi her sinifa esit agirlik verir. Genel dogruluk")
        print("kalabalik siniflarin, sinif ortalamasi ise butun siniflarin sesi.)")

    # Karisiklik matrisi: hangi sinif hangisine kariyor, sayi degil desen onemli.
    print("\nKARISIKLIK (satir = gercek, sutun = tahmin)")
    kisa = [n.split("_", 1)[-1][:7] for n in names]
    print(" " * (width) + "".join(f"{k:>9}" for k in kisa))
    for i, name in enumerate(names):
        satir = "".join(
            f"{(matrix[i][j] if matrix[i][j] else '.'):>9}" for j in range(len(names))
        )
        print(f"{name:<{width}}{satir}")
    return correct / total


def train_one(data: Path, imgsz: int, epochs: int, model_name: str, device: str,
              patience: int, run_name: str, batch: int) -> dict:
    from ultralytics import YOLO

    model = YOLO(model_name)
    started = time.perf_counter()
    model.train(
        data=str(data),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        patience=patience,
        device=device,
        project=str(ROOT / "runs"),
        name=run_name,
        exist_ok=True,
        verbose=False,
        plots=True,
        # Aynali bir "sola donulmez" gorsel olarak "saga donulmez"dir.
        # Cevirme acik olsa iki sinifin ayni oldugu ogretilirdi.
        fliplr=0.0,
        flipud=0.0,
        # Levhalar dik duruyor; buyuk aci oynamasi gercekte gorulmeyen
        # goruntu uretir ve kucuk kumede bu zarar veriyor.
        degrees=5.0,
    )
    elapsed = time.perf_counter() - started
    return {
        "imgsz": imgsz,
        "dakika": elapsed / 60,
        "model": ROOT / "runs" / run_name / "weights" / "best.pt",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", default="yolov8n-cls.pt")
    parser.add_argument("--imgsz", type=int, default=128)
    parser.add_argument("--sweep", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", default="val",
                        help="Degerlendirme bolumu (val ya da test)")
    args = parser.parse_args(argv)

    if not (args.data / "train").is_dir():
        raise SystemExit(
            f"Kirpma kumesi yok: {args.data}\nOnce: python scripts/split_crops.py"
        )

    train_counts = folder_counts(args.data / "train")
    eval_counts = folder_counts(args.data / args.split)
    ad, oran = baseline(eval_counts)

    print(f"{sum(train_counts.values())} egitim kirpmasi, {len(train_counts)} sinif")
    print(f"{sum(eval_counts.values())} {args.split} kirpmasi\n")
    print(f"TABAN CIZGISI: hep '{ad}' diyen model {oran:.3f} dogruluk alir.")
    print("Genel dogruluk ancak bunun uzerindeki fark kadar anlamli.\n")

    from ultralytics import YOLO

    sizes = args.sweep or [args.imgsz]
    results = []
    for imgsz in sizes:
        print(f"=== {imgsz} px, {args.model}, {args.epochs} epoch ===", flush=True)
        out = train_one(args.data, imgsz, args.epochs, args.model, args.device,
                        args.patience, f"cls_{imgsz}", args.batch)
        model = YOLO(str(out["model"]))
        report = evaluate(model, args.data / args.split, imgsz, args.device)
        out["dogruluk"] = print_report(report)
        results.append(out)

    if len(results) > 1:
        header = f"{'giris':>6}{'dogruluk':>10}{'dakika':>9}"
        print(f"\n\nSONUCLAR\n{header}")
        print("-" * len(header))
        for r in results:
            print(f"{r['imgsz']:>6}{r['dogruluk']:>10.3f}{r['dakika']:>9.1f}")

    best = max(results, key=lambda r: r["dogruluk"])
    print(f"\nEn iyi: {best['imgsz']} px, dogruluk {best['dogruluk']:.3f} "
          f"(taban {oran:.3f})")
    print(f"Agirlik: {best['model']}")
    print(f"\nNot: {args.split} kumesi {sum(eval_counts.values())} kirpma. Az")
    print("ornekli siniflarda tek bir hata duyarligi buyuk oranda oynatiyor.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
