"""Asama 2 siniflandiricisinin egitim/dogrulama/test kumesini kurar.

Girdi etiketli kareler, cikti klasor-basina-sinif duzeni:

    data/crops_dataset/train/14_yaya_gecidi_uyari/*.jpg
    data/crops_dataset/val/17_viraj/*.jpg

Bolme yine KAYNAK AN bazinda
----------------------------
Kirpmalar da rastgele bolunemez. `expand_frames.py` etiketli her anin +/-2.5
saniyesinden kare cikardi, yani AYNI FIZIKSEL LEVHA ardisik karelerde farkli
mesafeden duruyor. Kirpmalar rastgele dagitilirsa ayni levhanin bir gorunumu
egitime, digeri dogrulamaya duser; siniflandirici o levhayi ezberler ve
dogrulama dogrulugu yukselir. Olculen sey genelleme degil ezber olur.

Bu yuzden gruplama split_dataset.py'den ICE AKTARILIYOR, yeniden yazilmiyor:
iki yerde iki farkli gruplama olsaydi biri sessizce eskir ve fark edilmezdi.

`diger` bir sinif DEGIL
-----------------------
`diger` esigi rahatca geciyor ama kumeye girmiyor - ve tam da bu yuzden
girmiyor: buyudukce daha da karisik hale gelen bir klasor. Icinde 4.90 m
yukseklik tahdidi, mavi mecburi yon dairesi, iki yonlu yol levhasi ve kenardan
gorunmus bir tabela var; ortak gorsel hicbir sey yok. Onu bir sinif diye
ogretmek, asagida reddedilen hatanin ta kendisi olurdu.

(Kutu sayisi bilincli olarak yazilmiyor: her etiketleme turunda degisiyor ve
metne gomulen sayi sessizce eskiyor.)

Desteklenen siniflarin disinda kalan levhalar icin dogru mekanizma cop sinifi
degil GUVEN ESIGI: model hicbirine yeterince benzetemiyorsa "bilmiyorum"
demeli. Esigin nerede durdugu olculebilir; cop sinifinin ne ogrendigi
olculemez.

Az ornekli siniflar `diger`e DUSURULMUYOR
-----------------------------------------
On raporda esik 15 idi ve altinda kalanlar icin iki secenek yazilmisti:
`diger`e dusurmek ya da desteklenmedigini acikca soylemek. Ikincisi seciliyor.

Sebep etiketleme kilavuzunun kendi kurali: gorsel olarak tamamen farkli iki
levhayi tek etiket altina koymak siniflandiriciya CELISKI ogretir. Mavi daireli
mecburi yon levhasiyla kirmizi daireli park yasagini ayni `diger` kutusuna
atarsak, model bu kutunun neye benzedigini ogrenemez - ve ogrenemedigi icin
`diger` tahmini butun kumeyi kirletir. Az ornekli sinif desteklenmiyorsa bunu
soylemek, sahte bir sinif uretmekten durust.

Kullanim:
    python scripts/split_crops.py
    python scripts/split_crops.py --min-examples 12
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from export_crops import crop_box, load_classes  # noqa: E402
from split_dataset import DEFAULT_GAP_SECONDS, build_groups, load_moments  # noqa: E402

SPLITS = ("train", "val", "test")

#: On raporda belirlenen asgari ornek sayisi. Altindaki siniflar
#: desteklenmiyor sayilir ve kumeye HIC girmez.
MIN_EXAMPLES = 15


def read_boxes(path: Path) -> list[tuple[int, tuple[float, float, float, float]]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5:
            out.append((int(parts[0]), tuple(float(v) for v in parts[1:])))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--frames", type=Path, default=ROOT / "data" / "frames")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "crops_dataset")
    parser.add_argument("--classes", type=Path, default=ROOT / "data" / "classes.txt")
    parser.add_argument("--pad", type=float, default=0.15)
    parser.add_argument("--min-side", type=int, default=12)
    parser.add_argument("--min-examples", type=int, default=MIN_EXAMPLES)
    parser.add_argument("--exclude", nargs="*", default=["diger"],
                        help="Sinif sayilmayacak etiketler (varsayilan: diger)")
    parser.add_argument("--val", type=float, default=0.2)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--gap", type=int, default=DEFAULT_GAP_SECONDS)
    parser.add_argument("--seed", type=int, default=None,
                        help="Sabit tohum. Verilmezse kapsama saglayan ilk tohum aranir.")
    # Sinif sayisi arttikca dengeli bir bolme daha nadir bulunuyor:
    # 9 sinifta 44. tohum yetiyordu, 14 sinifta ilk uyan 1521. Arama
    # ucuz (yalnizca sayim), o yuzden sinir genis tutuluyor - dar birakip
    # sessizce zayif olcute dusmek daha pahali.
    parser.add_argument("--max-seed", type=int, default=2000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    classes = load_classes(args.classes)
    items = load_moments(args.frames)
    if not items:
        raise SystemExit(f"Etiketli kare bulunamadi: {args.frames}")
    groups = build_groups(items, args.gap)

    # Once sayim: hangi siniflar esigi geciyor?
    totals: Counter = Counter()
    for group in groups:
        for path in group:
            for class_id, _ in read_boxes(path.with_suffix(".txt")):
                totals[class_id] += 1

    def name_of(class_id: int) -> str:
        return classes[class_id] if class_id < len(classes) else str(class_id)

    kept = {c for c, n in totals.items() if n >= args.min_examples}

    # `diger` esigi gecse bile SINIF DEGIL. Icinde 4.90 m yukseklik tahdidi,
    # mavi mecburi yon dairesi, iki yonlu yol levhasi ve kenardan gorunmus bir
    # tabela var - ortak gorsel hicbir sey. Bu klasoru bir sinif diye ogretmek,
    # az ornekli siniflari `diger`e doldurmakla ayni hata olurdu ve o karar
    # zaten gerekcesiyle reddedildi.
    #
    # Desteklenen sinifin disindaki levhalar icin dogru mekanizma cop sinifi
    # degil GUVEN ESIGI: siniflandirici hicbirine yeterince benzetemiyorsa
    # "bilmiyorum" demeli. Esik olculebilir, cop sinifi olculemez.
    excluded = {c for c in kept if name_of(c) in args.exclude}
    kept -= excluded
    dropped = sorted(set(totals) - kept - excluded, key=lambda c: -totals[c])

    print(f"{sum(totals.values())} kirpma, {len(totals)} sinif")
    print(f"esik {args.min_examples} ornek -> {len(kept)} sinif destekleniyor\n")
    print("DESTEKLENEN")
    for class_id in sorted(kept, key=lambda c: -totals[c]):
        print(f"  {totals[class_id]:>4}  {name_of(class_id)}")
    if dropped:
        print("\nDESTEKLENMIYOR (kumeye girmiyor, `diger`e de dusurulmuyor)")
        for class_id in dropped:
            print(f"  {totals[class_id]:>4}  {name_of(class_id)}")

    if not kept:
        raise SystemExit("\nHicbir sinif esigi gecmiyor; daha fazla etiket gerek.")

    # Gruplari kirpma sayisina gore paylastir - grup sayisina gore degil.
    # Gruplar cok farkli buyuklukte ve grup sayisiyla bolmek test kumesini
    # olcum yapilamayacak kadar kucultuyordu.
    sizes = {}
    for i, group in enumerate(groups):
        sizes[i] = sum(
            1 for path in group
            for class_id, _ in read_boxes(path.with_suffix(".txt"))
            if class_id in kept
        )
    usable = [i for i in sizes if sizes[i]]
    total_crops = sum(sizes.values())

    def assign(seed: int) -> dict[str, list[int]]:
        order = list(usable)
        random.Random(seed).shuffle(order)
        targets = {"val": total_crops * args.val, "test": total_crops * args.test}
        out: dict[str, list[int]] = {"train": [], "val": [], "test": []}
        filled = {"val": 0, "test": 0}
        for i in order:
            candidates = [s for s in ("val", "test") if filled[s] < targets[s]]
            if candidates:
                pick = max(candidates, key=lambda s: targets[s] - filled[s])
                out[pick].append(i)
                filled[pick] += sizes[i]
            else:
                out["train"].append(i)
        return out

    def tally(assigned: dict[str, list[int]]) -> dict[str, Counter]:
        counts: dict[str, Counter] = {s: Counter() for s in SPLITS}
        for split in SPLITS:
            for i in assigned[split]:
                for path in groups[i]:
                    for class_id, _ in read_boxes(path.with_suffix(".txt")):
                        if class_id in kept:
                            counts[split][class_id] += 1
        return counts

    def complete(counts: dict[str, Counter]) -> bool:
        """Her sinif her bolumde var mi ve cogunlugu egitimde mi?"""
        return all(
            counts["train"][c] and counts["val"][c] and counts["test"][c]
            and counts["train"][c] >= counts["val"][c]
            for c in kept
        )

    def balanced(counts: dict[str, Counter]) -> bool:
        """Her sinifin egitimdeki ornegi dogrulamadakinin en az iki kati mi?

        `complete` yetmiyor. Onu saglayan ilk tohumda viraj'in 43 ornegi
        egitimde, 39'u dogrulamadaydi - sinifin neredeyse yarisi olcume gidip
        ogrenmeye gitmiyordu. Kucuk kumede bu, hem egitimi zayiflatiyor hem
        dogrulamayi tek sinifin egemenligine sokuyor.
        """
        return complete(counts) and all(
            counts["train"][c] >= 2 * counts["val"][c] for c in kept
        )

    def present(counts: dict[str, Counter]) -> bool:
        return all(counts[s][c] for s in SPLITS for c in kept)

    # Tohum SKORA gore degil KAPSAMAYA gore seciliyor. Seed 0 ile viraj test
    # kumesinde hic gorunmuyordu ve diger_uyari'nin dogrulamada egitimden cok
    # ornegi vardi - o bolmeyle olculen dogruluk hicbir sey anlatmazdi.
    #
    # Olcut skora bakmadigi icin bu bir "en iyi tohumu sec" ayari degil:
    # aranan sey dagilimin kullanilabilirligi, sonucun guzelligi degil.
    if args.seed is not None:
        seed, assigned = args.seed, assign(args.seed)
        counts = tally(assigned)
    else:
        seed, assigned, counts, level = None, None, None, ""
        for candidate in range(args.max_seed):
            trial = assign(candidate)
            trial_counts = tally(trial)
            if balanced(trial_counts):
                seed, assigned, counts = candidate, trial, trial_counts
                level = "her sinif uc bolumde de var, egitim >= 2x dogrulama"
                break
        if seed is None:
            for candidate in range(args.max_seed):
                trial = assign(candidate)
                trial_counts = tally(trial)
                if complete(trial_counts):
                    seed, assigned, counts = candidate, trial, trial_counts
                    level = "her sinif uc bolumde de var, cogunlugu egitimde"
                    break
        if seed is None:
            for candidate in range(args.max_seed):
                trial = assign(candidate)
                trial_counts = tally(trial)
                if present(trial_counts):
                    seed, assigned, counts = candidate, trial, trial_counts
                    level = "her sinif uc bolumde de var (egitim cogunlugu saglanamadi)"
                    break
        if seed is None:
            seed, assigned = 0, assign(0)
            counts = tally(assigned)
            level = ("HICBIR TOHUM her sinifi uc bolume dagitamadi - "
                     "kume bunun icin fazla kucuk")
        print(f"\ntohum {seed}: {level}")

    per_split = counts
    plan: dict[str, list[tuple[Path, int, tuple, int]]] = {s: [] for s in SPLITS}
    for split in SPLITS:
        for i in assigned[split]:
            for path in groups[i]:
                for box_index, (class_id, box) in enumerate(read_boxes(path.with_suffix(".txt"))):
                    if class_id in kept:
                        plan[split].append((path, class_id, box, box_index))

    header = f"{'sinif':<24}" + "".join(f"{s:>8}" for s in SPLITS)
    print(f"\n{header}")
    print("-" * len(header))
    for class_id in sorted(kept, key=lambda c: -totals[c]):
        row = "".join(f"{per_split[s][class_id]:>8}" for s in SPLITS)
        print(f"{name_of(class_id):<24}{row}")
    print("-" * len(header))
    print(f"{'TOPLAM':<24}" + "".join(f"{sum(per_split[s].values()):>8}" for s in SPLITS))

    missing = {
        c for c in kept
        if not per_split["train"][c] and (per_split["val"][c] or per_split["test"][c])
    }
    if missing:
        print("\nUYARI: degerlendirmede olup egitimde olmayan sinif(lar):")
        for class_id in sorted(missing):
            print(f"  {name_of(class_id)} - skoru anlamsiz olur")

    if args.dry_run:
        print("\n--dry-run: dosya yazilmadi.")
        return 0

    # Ayni sebep: bir kirpma onceki bolmede val'deyse ve simdi train'e
    # gectiyse, eski kopya silinmezse iki yerde birden durur.
    for split in SPLITS:
        target = args.out / split
        if target.is_dir():
            shutil.rmtree(target)

    written = defaultdict(int)
    frames_cache: dict[Path, object] = {}
    for split in SPLITS:
        for path, class_id, box, box_index in plan[split]:
            if path not in frames_cache:
                frames_cache[path] = cv2.imread(str(path))
            frame = frames_cache[path]
            if frame is None:
                continue
            crop = crop_box(frame, box, args.pad)
            if crop is None or min(crop.shape[:2]) < args.min_side:
                continue
            folder = args.out / split / f"{class_id:02d}_{name_of(class_id)}"
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{path.stem}_{box_index}.jpg"), crop)
            written[split] += 1
        frames_cache.clear()

    print(f"\nyazildi -> {args.out.resolve()}")
    for split in SPLITS:
        print(f"  {split:<6}{written[split]:>5} kirpma")
    print("\nSinifi desteklenmeyen kutular kumeye HIC girmedi. Bunlari kazanmanin")
    print("yolu `diger`e dusurmek degil, o siniflardan daha fazla ornek etiketlemek;")
    print("preannotate.py tam da bunun icin var.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
