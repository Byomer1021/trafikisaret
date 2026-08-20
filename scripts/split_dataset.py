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
    parser.add_argument("--seed", type=int, default=None,
                        help="Sabit tohum. Verilmezse kapsama saglayan ilk tohum aranir.")
    parser.add_argument("--max-seed", type=int, default=200)
    parser.add_argument(
        "--agnostic", action="store_true",
        help="Butun siniflari tek sinifa indir (Asama 1 dedektoru icin)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    items = load_moments(args.frames)
    if not items:
        raise SystemExit(f"Etiketli kare bulunamadi: {args.frames}")

    groups = build_groups(items, args.gap)

    total_boxes = sum(sum(count_classes(g).values()) for g in groups)

    def assign(seed: int) -> dict[str, list[list[Path]]]:
        """Gruplari KUTU sayisina gore paylastirir, grup sayisina gore degil.

        Gruplar kutu bakimindan cok farkli: bazisi tek isaretli tek kare,
        bazisi bes karede alti kutu. Grup sayisina gore bolununce test kumesi
        13 kutuya dusmustu ve o kadar kucuk bir kumede olculen skor gurultuden
        ibaret olurdu.
        """
        shuffled = list(groups)
        random.Random(seed).shuffle(shuffled)

        targets = {"val": total_boxes * args.val, "test": total_boxes * args.test}
        out: dict[str, list[list[Path]]] = {"val": [], "test": [], "train": []}
        filled = {"val": 0, "test": 0}

        for group in shuffled:
            size = sum(count_classes(group).values())
            # Hedefine en uzak olan bolume ver; ikisi de dolduysa egitime.
            candidates = [s for s in ("val", "test") if filled[s] < targets[s]]
            if candidates:
                pick = max(candidates, key=lambda s: targets[s] - filled[s])
                out[pick].append(group)
                filled[pick] += size
            else:
                out["train"].append(group)
        return out

    def uncovered(split: dict[str, list[list[Path]]]) -> set[int]:
        """Egitimde karsiligi olmayan dogrulama/test siniflari."""
        train = set(count_classes([p for g in split["train"] for p in g]))
        held = set(count_classes([p for g in split["val"] + split["test"] for p in g]))
        return held - train

    if args.seed is not None:
        seed = args.seed
        assigned = assign(seed)
    else:
        # Tohum SKORA gore degil KAPSAMAYA gore seciliyor: her degerlendirme
        # sinifinin egitimde de ornegi olmali, yoksa o sinifin skoru anlamsiz.
        # Skora bakip tohum secmek olcumu kendi lehine egmek olurdu.
        seed, assigned = 0, assign(0)
        for candidate in range(args.max_seed):
            trial = assign(candidate)
            if not uncovered(trial):
                seed, assigned = candidate, trial
                break
        print(f"tohum {seed} secildi (olcut: her degerlendirme sinifi egitimde de var)")
        print()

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
    missing = uncovered(assigned)
    if missing:
        print("\nUYARI: dogrulamada olup egitimde olmayan sinif(lar):")
        for cid in sorted(missing):
            print(f"  [{cid}] {classes[cid] if cid < len(classes) else cid}")
        print("  Bu siniflarin skoru anlamsiz olur.")

    if args.dry_run:
        print("\n--dry-run: dosya yazilmadi.")
        return 0

    # Cikti klasorleri ONCE siliniyor. Uzerine yazmak yetmiyor: bir kare
    # onceki bolmede val, yenisinde train olabiliyor ve eski kopya yerinde
    # kaldigi icin AYNI KARE iki bolumde birden bulunuyor. Bu tam olarak
    # bolme mantiginin engellemek icin var oldugu sey - model dogrulama
    # karesini egitimde gorur ve skor sisir. Bir kez oldu: ikinci turda
    # train ile val 66 karede, train ile test 34 karede kesisti.
    for split in SPLITS:
        target = args.out / split
        if target.is_dir():
            shutil.rmtree(target)
        for kind in ("images", "labels"):
            (target / kind).mkdir(parents=True, exist_ok=True)
        for path in (p for group in assigned[split] for p in group):
            shutil.copyfile(path, args.out / split / "images" / path.name)
            target = args.out / split / "labels" / f"{path.stem}.txt"
            if args.agnostic:
                # Asama 1 yalnizca "burada bir isaret var" ogreniyor; boylece
                # 280 kutunun TAMAMI tek sinifi besliyor. Sinif ayrimi kirpma
                # uzerinde calisan Asama 2 siniflandiricisina birakildi.
                lines = [
                    "0 " + line.split(" ", 1)[1]
                    for line in path.with_suffix(".txt").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                target.write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                )
            else:
                shutil.copyfile(path.with_suffix(".txt"), target)

    # Ultralytics veri tanimi.
    if args.agnostic:
        classes = ["isaret"]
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
