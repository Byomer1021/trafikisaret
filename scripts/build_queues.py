"""Etiketleme kuyruklarini kurar: modelin gordukleri, ve gormedikleri.

Ikinci turda olculdu ve tek basina en onemli sayi bu oldu: modelin hicbir kutu
onermedigi 100 kareden **5'inde** gercek levha vardi. Yalnizca "modelin isaret
ettigi" kareler etiketlenseydi o bes levha veri setine hic girmezdi, model
onlari gormemeye devam ederdi, ve **olcum bunu gostermezdi** - cunku ayni
korluk hem tahminde hem "gercek"te bulunurdu. mAP yukselirken model kotulesir.

Bu yuzden her partide iki kuyruk uretiliyor:

  1. ONERILI  - model kutu onerdi. Yuksek verim, kutular hazir geliyor.
  2. RASTGELE - model hicbir sey onermedi, aralarindan rastgele ornek.
                Dusuk verim, ama modelin kor noktasini olcen tek sey.

Ikincisi sikici ve gerekli. Atlanirsa veri seti "modelin zaten bulabildigi
levhalar" haline gelir.

Kullanim:
    python scripts/build_queues.py --label yagmur-gece --source istabul_yagmur istanbul_gece
    python scripts/build_queues.py --label kalan --source maltepe --random 60
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Rastgele kuyrugun buyuklugu. 100 kare, ~%5'lik bir kacirma oranini
#: kabaca olcmeye yetiyor; daha kucugu tek bir levhaya asiri duyarli olur.
DEFAULT_RANDOM = 100


def has_suggestion(suggest: Path, stem: str) -> bool:
    path = suggest / f"{stem}.txt"
    return path.exists() and bool(path.read_text(encoding="utf-8").strip())


def write_queue(path: Path, stems: list[str], header: str) -> None:
    path.write_text(header + "\n".join(stems) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--frames", type=Path, default=ROOT / "data" / "frames")
    parser.add_argument("--suggest", type=Path, default=ROOT / "data" / "suggestions")
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    parser.add_argument("--label", default=date.today().isoformat(),
                        help="Kuyruk dosya adlarina girecek parti adi")
    parser.add_argument("--source", nargs="*", default=None,
                        help="Yalnizca bu kayitlardan (ornek: istanbul_gece)")
    parser.add_argument("--random", type=int, default=DEFAULT_RANDOM)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    images = sorted(args.frames.glob("*.jpg"))
    # Yalnizca hic islenmemis kareler: etiketi olan kare zaten karara baglandi.
    yeni = [p for p in images if not p.with_suffix(".txt").exists()]
    if args.source:
        yeni = [p for p in yeni if p.stem.rpartition("_")[0] in set(args.source)]
    if not yeni:
        raise SystemExit("Islenmemis kare yok (ya da --source hicbir seye uymadi).")

    onerili = [p for p in yeni if has_suggestion(args.suggest, p.stem)]
    sessiz = [p for p in yeni if p not in set(onerili)]

    if args.random > len(sessiz):
        print(f"UYARI: {args.random} istendi ama onerisiz kare {len(sessiz)} tane.")
    ornek = sorted(
        random.Random(args.seed).sample(sessiz, min(args.random, len(sessiz))),
        key=lambda p: p.stem,
    )

    per = Counter(p.stem.rpartition("_")[0] for p in yeni)
    print(f"{len(yeni)} islenmemis kare: "
          + ", ".join(f"{k} {v}" for k, v in sorted(per.items())))
    print(f"  onerili : {len(onerili)}  (%{100 * len(onerili) / len(yeni):.0f})")
    print(f"  sessiz  : {len(sessiz)}  -> {len(ornek)} tanesi rastgele kuyruga\n")

    q1 = args.out / f"queue_{args.label}_onerili.txt"
    q2 = args.out / f"queue_{args.label}_rastgele.txt"

    write_queue(q1, [p.stem for p in onerili],
                f"# Parti: {args.label}. Modelin kutu ONERDIGI kareler.\n"
                f"# Kutular kesikli sari gelir; 'a' kabul, 'r' red, 't' sonraki.\n"
                f"# Oneri etiket degil - onaylamadigin hicbiri diske yazilmaz.\n")

    write_queue(q2, [p.stem for p in ornek],
                f"# Parti: {args.label}. Modelin HIC kutu onermedigi karelerden\n"
                f"# rastgele {len(ornek)} tanesi (tohum {args.seed}).\n"
                f"#\n"
                f"# Bu kuyruk sikici gorunur ve asil degerli olan budur. Burada\n"
                f"# bulunan her levha, modelin goremedigi bir levhadir. Onceki\n"
                f"# partide 100 karenin 5'inde levha cikti; o bes levha yalnizca\n"
                f"# onerili kuyruk etiketlenseydi veri setine hic girmezdi ve\n"
                f"# olcum bu korlugu gostermezdi.\n"
                f"#\n"
                f"# Isaretsiz karede 'd'ye bas, 'n'e degil: 'n' kareyi islenmemis\n"
                f"# birakir ve negatif ornek uretmez.\n")

    print(f"yazildi:\n  {q1.name}\n  {q2.name}\n")
    print("Sirasiyla:")
    print(f"  python scripts/label.py --only data/{q1.name} --suggest data/suggestions")
    print(f"  python scripts/label.py --only data/{q2.name} --suggest data/suggestions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
