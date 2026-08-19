"""Veri setini egitim/dogrulama/test olarak boler (Asama 2).

Bolme KARE bazinda degil, KAYNAK AN bazinda yapiliyor. Sebep `expand_frames.py`
ile uretilen veri: etiketli her anin +/- 2.5 saniyesinden kare cikarildi ve o
karelerde **ayni fiziksel levha** farkli mesafeden gorunuyor.

Kareler rastgele bolunurse ayni levhanin bir gorunumu egitime, digeri
dogrulamaya duser. Model o levhayi ezberler ve dogrulama skoru yukselir; olculen
sey genelleme degil ezber olur. Bu, kucuk veri setlerinde metrigi sisirmenin en
yaygin yolu.

Cozum: yakin zamanli kareler tek bir **grup** sayilir ve gruplar bolunur.
Ayni levhanin butun gorunumleri hep ayni tarafta kalir.

Ikinci karar: bolme siniflara gore **katmanli** degil. Katmanlama bir kareyi
tek bir sinifa atamayi gerektirir, oysa kareler cok sinifli. Bunun yerine
gruplar karistiriliyor ve sonuc raporlaniyor - dagilim bozuksa gorulur.

Kullanim:
    python scripts/split_dataset.py
    python scripts/split_dataset.py --val 0.2 --test 0.1 --gap 6
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

#: Bu saniyeden yakin kareler ayni gruba girer. expand_frames varsayilan
#: penceresi +/-2.5 sn oldugu icin 6 saniye guvenli bir ust sinir.
DEFAULT_GAP_SECONDS = 6

SPLITS = ("train", "val", "test")


def load_moments(frames: Path) -> list[tuple[str, int, Path]]:
    """Etiketli kareleri (kaynak, saniye, yol) olarak dondurur."""
    items = []
    for image in sorted(frames.glob("*.jpg")):
        label = image.with_suffix(".txt")
        if not label.exists():
            continue
        stem, _, seconds = image.stem.rpartition("_")
        if seconds.isdigit():
            items.append((stem, int(seconds), image))
    return items


def build_groups(items: list[tuple[str, int, Path]], gap: int) -> list[list[Path]]:
    """Zamanda yakin kareleri ayni gruba toplar.

    Ayni levhanin farkli mesafeden gorunumleri boylece bolunmez.
    """
    by_source: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for stem, seconds, path in items:
        by_source[stem].append((seconds, path))

    groups: list[list[Path]] = []
    for source in sorted(by_source):
        current: list[Path] = []
        last: int | None = None
        for seconds, path in sorted(by_source[source]):
            if last is not None and seconds - last > gap:
                groups.append(current)
                current = []
            current.append(path)
            last = seconds
        if current:
            groups.append(current)
    return groups


def count_classes(paths: list[Path]) -> Counter:
    counts: Counter = Counter()
    for image in paths:
        for line in image.with_suffix(".txt").read_text(encoding="utf-8").splitlines():
            if line.strip():
                counts[int(line.split()[0])] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--frames", type=Path, default=Path("data/frames"))
    parser.add_argument("--out", type=Path, default=Path("data/dataset"))
    parser.add_argument("--classes", type=Path, default=Path("data/classes.txt"))
    parser.add_argument("--val", type=float, default=0.2)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--gap", type=int, default=DEFAULT_GAP_SECONDS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    items = load_moments(args.frames)
    if not items:
        raise SystemExit(f"Etiketli kare bulunamadi: {args.frames}")

    groups = build_groups(items, args.gap)
    random.Random(args.seed).shuffle(groups)

    n_val = max(1, round(len(groups) * args.val))
    n_test = max(1, round(len(groups) * args.test))
    assigned = {
        "val": groups[:n_val],
        "test": groups[n_val:n_val + n_test],
        "train": groups[n_val + n_test:],
    }

    classes = [
        line.strip()
        for line in args.classes.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]

    print(f"{len(items)} etiketli kare -> {len(groups)} grup "
          f"(ayni levhanin gorunumleri tek grupta)\n")
    header = f"{'bolum':<8}{'grup':>6}{'kare':>7}{'kutu':>7}{'sinif':>7}"
    print(header)
    print("-" * len(header))
    per_split_counts = {}
    for split in SPLITS:
        paths = [p for group in assigned[split] for p in group]
        counts = count_classes(paths)
        per_split_counts[split] = counts
        print(f"{split:<8}{len(assigned[split]):>6}{len(paths):>7}"
              f"{sum(counts.values()):>7}{len(counts):>7}")

    # Egitimde olmayan bir sinif dogrulamada varsa metrik yaniltir.
    missing = set(per_split_counts["val"]) - set(per_split_counts["train"])
    if missing:
        print("\nUYARI: dogrulamada olup egitimde olmayan sinif(lar):")
        for cid in sorted(missing):
            print(f"  [{cid}] {classes[cid] if cid < len(classes) else cid}")
        print("  Bu siniflarin skoru anlamsiz olur; --seed degistirmeyi deneyin.")

    if args.dry_run:
        print("\n--dry-run: dosya yazilmadi.")
        return 0

    for split in SPLITS:
        for kind in ("images", "labels"):
            (args.out / split / kind).mkdir(parents=True, exist_ok=True)
        for path in (p for group in assigned[split] for p in group):
            shutil.copyfile(path, args.out / split / "images" / path.name)
            shutil.copyfile(
                path.with_suffix(".txt"), args.out / split / "labels" / f"{path.stem}.txt"
            )

    # Ultralytics veri tanimi.
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(classes))
    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve().as_posix()}\n"
        f"train: train/images\nval: val/images\ntest: test/images\n\n"
        f"nc: {len(classes)}\nnames:\n{names}\n",
        encoding="utf-8",
    )
    print(f"\nyazildi -> {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
