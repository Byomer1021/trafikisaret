"""Egitimin nerede oldugunu tek bakista gosterir.

Ultralytics her epoch sonunda `results.csv` dosyasina bir satir yaziyor. Terminal
ciktisi ilerleme cubuklariyla dolup okunmaz hale geldigi icin durum oradan degil
bu dosyadan okunuyor - egitim calisirken de, bittikten sonra da.

Bu betik egitime DOKUNMAZ, yalnizca dosya okur. Egitim surerken calistirmak
guvenli.

Kullanim:
    python scripts/training_status.py
    python scripts/training_status.py --run det_640 --last 10
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: mAP50 seyrini cizmek icin blok karakterler (dusukten yuksege).
BLOCKS = " .:-=+*#%@"


def latest_run(runs: Path) -> Path | None:
    candidates = [p for p in runs.iterdir() if (p / "results.csv").is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: (p / "results.csv").stat().st_mtime)


def read_rows(path: Path) -> list[dict[str, float]]:
    with path.open(encoding="utf-8") as handle:
        rows = []
        for raw in csv.DictReader(handle):
            row = {}
            for key, value in raw.items():
                key = key.strip()
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    pass
            if row:
                rows.append(row)
    return rows


def total_epochs(run: Path) -> int | None:
    args_file = run / "args.yaml"
    if not args_file.is_file():
        return None
    for line in args_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("epochs:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except ValueError:
                return None
    return None


def val_box_count(run: Path) -> int:
    """Kosunun kullandigi dogrulama kumesindeki kutu sayisi.

    args.yaml veri tanimini gosteriyor; oradan val klasorune inip etiketleri
    sayiyoruz. Sabit yazmak yerine saymak sart: kume buyudukce sabit sayi
    sessizce yalan soyler.
    """
    args_file = run / "args.yaml"
    if not args_file.is_file():
        return 0
    data = None
    for line in args_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("data:"):
            data = Path(line.split(":", 1)[1].strip())
            break
    if data is None or not data.is_file():
        return 0
    labels = data.parent / "val" / "labels"
    if not labels.is_dir():
        return 0
    return sum(
        len([ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()])
        for f in labels.glob("*.txt")
    )


def spark(values: list[float]) -> str:
    """mAP seyrini tek satirda cizer; sayilar tabloyu sisirmesin diye."""
    if not values:
        return ""
    high = max(values)
    if high <= 0:
        return " " * len(values)
    return "".join(BLOCKS[min(len(BLOCKS) - 1, int(v / high * (len(BLOCKS) - 1)))]
                   for v in values)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--run", default=None, help="Kosu adi (varsayilan: en son yazilan)")
    parser.add_argument("--last", type=int, default=8, help="Kac epoch listelensin")
    args = parser.parse_args(argv)

    if not args.runs.is_dir():
        raise SystemExit(f"Kosu klasoru yok: {args.runs}\nHenuz egitim baslamamis.")

    run = args.runs / args.run if args.run else latest_run(args.runs)
    if run is None or not (run / "results.csv").is_file():
        raise SystemExit(f"results.csv bulunamadi: {args.runs}")

    rows = read_rows(run / "results.csv")
    if not rows:
        print(f"{run.name}: results.csv bos - ilk epoch daha bitmedi.")
        return 0

    key = "metrics/mAP50(B)"
    maps = [r.get(key, 0.0) for r in rows]
    best_index = max(range(len(rows)), key=lambda i: maps[i])
    done = int(rows[-1].get("epoch", len(rows)))
    planned = total_epochs(run)
    elapsed = rows[-1].get("time", 0.0)
    per_epoch = elapsed / max(1, len(rows))

    age = time.time() - (run / "results.csv").stat().st_mtime
    running = age < max(120, per_epoch * 3)

    print(f"kosu       : {run.name}")
    print(f"durum      : {'CALISIYOR' if running else 'DURMUS'} "
          f"(son yazma {age / 60:.1f} dk once)")
    if planned:
        print(f"ilerleme   : {done}/{planned} epoch  ({100 * done / planned:.0f}%)")
    else:
        print(f"ilerleme   : {done} epoch")
    print(f"gecen sure : {elapsed / 60:.0f} dk   ({per_epoch:.0f} sn/epoch)")
    if planned and running and done < planned:
        print(f"tahmini    : {(planned - done) * per_epoch / 60:.0f} dk kaldi")

    print(f"\nen iyi     : mAP50 {maps[best_index]:.3f}  (epoch {int(rows[best_index]['epoch'])})")
    since = done - int(rows[best_index]["epoch"])
    if since:
        # Erken durdurma bu sayiya bakiyor; artiyorsa model tikanmis demektir.
        print(f"             {since} epoch once - o gunden beri gelisme yok")

    print(f"\nmAP50 seyri: {spark(maps)}")
    print(f"             (0 - {max(maps):.3f})")

    header = f"{'epoch':>6}{'mAP50':>9}{'mAP50-95':>10}{'kesinlik':>10}{'duyarlik':>10}"
    print(f"\n{header}")
    print("-" * len(header))
    for row in rows[-args.last:]:
        print(f"{int(row.get('epoch', 0)):>6}"
              f"{row.get(key, 0):>9.3f}"
              f"{row.get('metrics/mAP50-95(B)', 0):>10.3f}"
              f"{row.get('metrics/precision(B)', 0):>10.3f}"
              f"{row.get('metrics/recall(B)', 0):>10.3f}")

    weights = run / "weights" / "best.pt"
    if weights.is_file():
        size = weights.stat().st_size / 1e6
        print(f"\nagirlik    : {weights}  ({size:.0f} MB)")
        print("             en iyi epoch'un kopyasi; egitim kesilse de kullanilabilir.")

    # Kume buyuklugu SAYILIYOR, yazilmiyor. Onceki surumde "58 kutu" sabit
    # metindi; veri iki katina cikip dogrulama 115 kutuya yukselince uyari
    # sessizce yanlis bir sayi soylemeye basladi. Metrigin ne kadar guvenilir
    # oldugunu anlatan bir not, kendisi eskirse zarar verir.
    boxes = val_box_count(run)
    if not boxes:
        return 0
    print(f"\nNot: dogrulama kumesi {boxes} kutu.", end=" ")
    if boxes < 100:
        print("Bu buyuklukte birkac yuzde puanlik")
        print("oynamalar gurultu; seyrin YONU sayilardan daha cok sey soyluyor.")
    else:
        print("Kucuk sayilir ama birkac puanlik")
        print("farklar artik tamamen gurultu degil.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
