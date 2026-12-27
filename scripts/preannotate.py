"""Islenmemis kareler icin kutu onerisi uretir, etiketlemeyi hizlandirmak icin.

Insan bos ekrana kutu cizmek yerine hazir kutuyu kabul ya da reddediyor.
Dedektor sinif bagimsiz, yani oneri yalnizca yer. Adi her zaman insan koyuyor.

Oneri etiket degil
------------------
Cikti `data/frames/*.txt` icine degil ayri bir klasore yaziliyor. Model kendi
tahminiyle egitilirse kacirdigi levhalari kacirmaya devam eder ve olcum bunu
gostermez, cunku ayni hata hem tahminde hem "gercekte" bulunur. `label.py`
onerileri farkli renkte ciziyor ve onaylanmayani kaydetmiyor.

Esik neden dusuk
----------------
Fazla kutu bir tusla siliniyor, kacirilan levha ise sifirdan ciziliyor. Ustelik
kutusuz kareye bakan insan "demek ki yok" demeye yatkin. O yuzden burada
duyarlik oncelikli. Yayimlanan esik (`detect_signs.py`) daha yuksek.

Yalnizca onerili kareleri etiketlemek de tuzak. Modelin sessiz gectigi
karelerden rastgele bir kuyruk `build_queues.py` ile ayrica cikariliyor.

Kullanim:
    python scripts/preannotate.py
    python scripts/preannotate.py --frames data/frames_yeni --conf 0.05
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # bos deger Windows'ta yok sayiliyor

from detect_signs import DETECTOR, read_image  # noqa: E402
from metrics import ROOT  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--weights", type=Path, default=DETECTOR)
    parser.add_argument("--frames", type=Path, default=ROOT / "data" / "frames")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "suggestions")
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--all", action="store_true", help="Etiketli karelere de oneri uret")
    args = parser.parse_args(argv)

    images = [p for p in sorted(args.frames.glob("*.jpg"))
              if args.all or not p.with_suffix(".txt").exists()]
    if not images:
        raise SystemExit(f"Islenmemis kare yok: {args.frames}")
    if not args.weights.is_file():
        raise SystemExit(f"Agirlik yok: {args.weights}")

    from ultralytics import YOLO

    from train_detector import scan

    model = YOLO(str(args.weights))
    args.out.mkdir(parents=True, exist_ok=True)
    total = full = 0
    for path in images:
        found = scan(model, read_image(path), args.conf)
        lines = [f"{(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f} {score:.4f}\n"
                 for (x1, y1, x2, y2), score in found]
        (args.out / f"{path.stem}.txt").write_text("".join(lines), encoding="utf-8", newline="\n")
        total, full = total + len(lines), full + bool(lines)
    print(f"{len(images)} kare tarandi, {full} karede {total} oneri -> {args.out}")
    print(f"Onaylamak icin: python scripts/label.py --frames {args.frames} --suggest {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
