"""Hangi kutular ayni levha, hangi kareler ayni grup, hangi grup hangi kat.

Girdi iki kanit: videoda takip (`data/track_meetings.csv`) ve sahne
geometrisi (`data/scene_matches.csv`). Cikti iki kucuk dosya:

    data/signs.csv   her levha kutusunun kimligi: ayni numara ayni fiziksel levha
    data/folds.csv   her karenin grubu ve kati

Kural: ayni levhanin gorundugu iki kare ayni gruptadir, ve kutulu iki kare
arasinda 20 saniyeden az varsa da oyledir. Ikincisi sokagin kendisini de ayni
tarafta tutuyor. Gruplar bolunmez, yani bir levhanin olculdugu model o levhayi
ve cevresini hic gormemistir.

v1 tek bir test kumesi ayirmisti (75 kutu) ve kendi raporu bunun iki modeli
ayirmaya yetmedigini soyluyordu. Bes kat ile her kutu bir kez olculuyor.

Puanlanmayan kutular (yon tabelasi, pano, okunmayan levha) kimlik almiyor.

Kat bir kez veriliyor. Etiket duzeltilince ya da yeni kare gelince betik yeniden
calisir, ama kati belli olan grup katinda kalir ve yalniz yeni gruplar dagitilir.
Oyle olmasaydi eklenen tek bir kutu gruplarin sirasini degistirir, karelerin
yarisi baska kata gecer ve eldeki bes modelin olcumu gecersiz kalirdi.

Goruntu istemez, ayni girdiden hep ayni ciktiyi verir.

Kullanim:
    python scripts/make_folds.py
    python scripts/make_folds.py --fresh   # katlari bastan dagit, modeller de bastan egitilir
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from metrics import (ROOT, iou_matrix, read_classes, read_csv, read_labels, second_of, signs_of,
                     source_of, write_csv)

FOLDS = 5
#: Kutulu iki kare arasinda bundan az saniye varsa ayni gruptalar.
GAP = 20
#: Takibin ulastigi kutu ile ortusmesi (track_labels.py ile ayni, gerekcesi orada).
SAME_IOU = 0.15


class Union:
    """Zincirleme esitlik: a=b ve b=c ise a=c."""

    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def join(self, a, b) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def identify(labels: dict, meetings: list[dict], scenes: list[dict]) -> dict[tuple[str, int], int]:
    """Her levha kutusuna numara verir."""
    boxes = [(f, k) for f in sorted(labels) for k in signs_of(labels[f])]
    union = Union(boxes)
    for row in meetings:
        # Takibin vardigi yerde ayni sinifli bir kutu varsa o ayni levhadir.
        kind = labels[row["origin"]][int(row["box"])][0]
        same = [k for k in signs_of(labels[row["frame"]]) if labels[row["frame"]][k][0] == kind]
        if same and (row["origin"], int(row["box"])) in union.parent:
            arrived = np.array([[float(row[c]) for c in ("x1", "y1", "x2", "y2")]])
            ious = iou_matrix(arrived, np.array([labels[row["frame"]][k][1:] for k in same]))[0]
            if ious.max() >= SAME_IOU:
                union.join((row["origin"], int(row["box"])), (row["frame"], same[ious.argmax()]))
    for row in scenes:
        union.join((row["frame_a"], int(row["box_a"])), (row["frame_b"], int(row["box_b"])))
    number: dict[tuple[str, int], int] = {}
    return {box: number.setdefault(union.find(box), len(number) + 1) for box in boxes}


def group(labels: dict, signs: dict[tuple[str, int], int], meetings: list[dict],
          before: dict[str, int] | None = None, gap: int = GAP) -> dict[str, str]:
    """Kareleri gruplara ayirir. Grup adi icindeki ilk kare."""
    before = before or {}
    union = Union(sorted(labels))
    full = [f for f in sorted(labels) if signs_of(labels[f])]
    for a, b in zip(full, full[1:]):
        if source_of(a) == source_of(b) and second_of(b) - second_of(a) <= gap:
            union.join(a, b)
    first: dict[int, str] = {}
    for (frame, _), sign in signs.items():
        union.join(frame, first.setdefault(sign, frame))
    for row in meetings:                  # kutusu olsun olmasin, ayni levha iki karede de var
        union.join(row["origin"], row["frame"])

    # Bos kare: yakininda kutulu kare varsa onun grubuna, yoksa bos komsularina.
    # Kati belliyse yalniz o kattaki komsularina bakar. Yoksa yanina sonradan
    # cizilen bir kutu bos kareyi baska kata tasirdi.
    by_source: dict[str, list[str]] = defaultdict(list)
    for f in full:
        by_source[source_of(f)].append(f)
    lonely = []
    for f in sorted(set(labels) - set(full)):
        near = min((g for g in by_source[source_of(f)] if before.get(g) == before.get(f)),
                   default=None, key=lambda g: abs(second_of(g) - second_of(f)))
        if near is not None and abs(second_of(near) - second_of(f)) <= gap:
            union.join(f, near)
        else:
            lonely.append(f)
    for a, b in zip(lonely, lonely[1:]):
        if source_of(a) == source_of(b) and second_of(b) - second_of(a) <= gap:
            union.join(a, b)
    return {f: union.find(f) for f in sorted(labels)}


def assign(labels: dict, groups: dict[str, str], before: dict[str, int] | None = None,
           folds: int = FOLDS) -> dict[str, int]:
    """Gruplari katlara dagitir: buyukten kucuge, o kaydin en bos katina.

    `before` onceki tablo. Karesi orada olan grup katinda kalir. Iki kattan
    kareler birlesmisse levhasi cok olan taraf kazanir. Rastgele tohum yok,
    dolayisiyla "iyi cikan tohum" da yok.
    """
    before = before or {}
    members: dict[str, list[str]] = defaultdict(list)
    for frame, name in groups.items():
        members[name].append(frame)
    boxes = {g: sum(len(signs_of(labels[f])) for f in m) for g, m in members.items()}
    kept = {}
    for g, frames in members.items():
        votes: Counter = Counter()
        for f in sorted(set(frames) & set(before)):
            votes[before[f]] += len(signs_of(labels[f])) * len(labels) + 1    # once levha, sonra kare
        if votes:
            kept[g] = min(votes, key=lambda k: (-votes[k], k))
    filled: Counter = Counter()
    total: Counter = Counter()
    out = {}
    for g in sorted(members, key=lambda g: (g not in kept, -boxes[g], -len(members[g]), g)):
        weight = boxes[g] if boxes[g] else len(members[g])
        kind = (source_of(g), bool(boxes[g]))
        k = kept.get(g, min(range(folds), key=lambda k: (filled[kind, k], total[bool(boxes[g]), k], k)))
        filled[kind, k] += weight
        total[bool(boxes[g]), k] += weight
        out[g] = k
    return {f: out[g] for f, g in groups.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--fresh", action="store_true", help="Var olan katlara bakma, bastan dagit")
    args = parser.parse_args(argv)

    labels = read_labels()
    meetings = read_csv(args.data / "track_meetings.csv")
    signs = identify(labels, meetings, read_csv(args.data / "scene_matches.csv"))
    table = args.data / "folds.csv"
    before = {r["frame"]: int(r["fold"]) for r in read_csv(table)} if table.is_file() and not args.fresh else {}
    groups = group(labels, signs, meetings, before)
    folds = assign(labels, groups, before)
    print(f"{sum(before.get(f, k) != k for f, k in folds.items())} kare kat degistirdi, "
          f"{len(set(folds) - set(before))} kare yeni")
    write_csv(args.data / "signs.csv", ("frame", "box", "class", "sign"),
              [(f, k, labels[f][k][0], s) for (f, k), s in sorted(signs.items())])
    write_csv(args.data / "folds.csv", ("frame", "group", "fold"),
              [(f, groups[f], folds[f]) for f in sorted(labels)])

    views = Counter(signs.values())
    print(f"{len(signs)} kutu, {len(views)} ayri levha "
          f"(levha basina en cok {max(views.values())} kare)")
    print(f"{len(labels)} kare, {len(set(groups.values()))} grup, "
          f"{len({groups[f] for f, _ in signs})} tanesinde levha var\n")
    sources = sorted({source_of(f) for f in labels})
    print(f"{'kat':<5}{'kare':>6}{'kutu':>6}{'levha':>7}" + "".join(f"{s[-14:]:>16}" for s in sources))
    for k in range(FOLDS):
        mine = [f for f in labels if folds[f] == k]
        per = [sum(len(signs_of(labels[f])) for f in mine if source_of(f) == s) for s in sources]
        print(f"{k:<5}{len(mine):>6}{sum(per):>6}"
              f"{len({signs[f, i] for f in mine for i in signs_of(labels[f])}):>7}"
              + "".join(f"{n:>16}" for n in per))

    names = read_classes()
    kinds: dict[int, set] = defaultdict(set)
    where: dict[int, set] = defaultdict(set)
    count: Counter = Counter()
    for (f, i), s in signs.items():
        kind = labels[f][i][0]
        kinds[kind].add(s)
        where[kind].add(folds[f])
        count[kind] += 1
    print(f"\n{'sinif':<24}{'kutu':>6}{'levha':>7}{'kat':>5}")
    for kind in sorted(kinds, key=lambda c: -len(kinds[c])):
        print(f"{names[kind]:<24}{count[kind]:>6}{len(kinds[kind]):>7}{len(where[kind]):>5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
