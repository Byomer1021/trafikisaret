"""Butun olcumlerin tek yeri. Yalnizca numpy ister, goruntu ya da model istemez.

Etiketler (`data/frames/*.txt`), v1'in elle cizilmis ilk hali
(`data/v1_labels.csv`), hangi kutunun hangi fiziksel levha oldugu
(`data/signs.csv`), katlar (`data/folds.csv`) ve modellerin gormedikleri
karelere verdigi tahminler (`results/*.csv`) depoda duruyor. README'deki her
sayi bu dosyalardan buradaki fonksiyonlarla cikiyor, testler de ayni yolu
kullaniyor.

Puanlanmayan kutular
--------------------
Etiketlerde levhadan baska dort sinif daha var (`NEUTRAL`): yon tabelalari,
levha altindaki sari siyah engel isaretleri, birden cok levha tasiyan panolar
ve ne oldugu secilemeyen levhalar. Dedektor bunlari bulursa ne dogru ne yanlis
sayiliyor. Kilavuzun "atla" dedigi kucuk levhalar da boyle. Bu kural olmasa,
sahipsiz bir levhayi bulan model cezalandirilirdi.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FRAMES = ROOT / "data" / "frames"

#: Bir tahminin levhayi "bulmus" sayilmasi icin gereken ortusme.
MATCH_IOU = 0.5
#: Etiketlenen ama puanlanmayan siniflar.
NEUTRAL = ("yonlendirme", "engel_isareti", "pano", "belirsiz")
#: Kisa kenari 1920x1080 olcekli karede bundan kucuk levha puanlanmaz.
SMALLEST = 10
#: Tahminin en az bu kadari puanlanmayan bir kutunun icindeyse tahmin de puanlanmaz.
COVERED = 0.5


def source_of(frame: str) -> str:
    """`maltepe_02461` -> `maltepe`."""
    return frame.rpartition("_")[0]


def second_of(frame: str) -> int:
    return int(frame.rpartition("_")[2])


def read_classes(path: Path = ROOT / "data" / "classes.txt") -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]


def read_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    """YOLO etiketini (sinif, x1, y1, x2, y2) listesine cevirir, 0-1 araliginda."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5:
            cx, cy, w, h = (float(v) for v in parts[1:])
            out.append((int(parts[0]), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out


def write_label(path: Path, boxes: list) -> None:
    """`read_label`in tersi."""
    lines = (f"{kind} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n"
             for kind, x1, y1, x2, y2 in boxes)
    path.write_text("".join(lines), encoding="utf-8", newline="\n")


def read_labels(frames: Path = FRAMES) -> dict[str, list[tuple[int, float, float, float, float]]]:
    """Islenmis butun kareler. Bos liste "bakildi, levha yok" demek."""
    return {p.stem: read_label(p) for p in sorted(frames.glob("*.txt"))}


def read_boxes(path: Path = ROOT / "data" / "v1_labels.csv",
               frames: Path = FRAMES) -> dict[str, list[tuple[int, float, float, float, float]]]:
    """Etiketlerin tablo hali. Varsayilani v1'in elle cizilmis kutulari."""
    out: dict[str, list] = {p.stem: [] for p in sorted(frames.glob("*.txt"))}
    for r in sorted(read_csv(path), key=lambda r: (r["frame"], int(r["box"]))):
        out[r["frame"]].append((int(r["class"]), *(float(r[c]) for c in ("x1", "y1", "x2", "y2"))))
    return out


@lru_cache(1)
def neutral_classes() -> frozenset[int]:
    return frozenset(i for i, n in enumerate(read_classes()) if n in NEUTRAL)


def short_side(box) -> float:
    """Kutunun kisa kenari, 1920x1080 olcekli karede piksel."""
    return min((box[2] - box[0]) * 1920, (box[3] - box[1]) * 1080)


def signs_of(boxes: list) -> list[int]:
    """Karedeki etiketlerden levha olanlarin sirasi, kucukler dahil."""
    return [k for k, b in enumerate(boxes) if b[0] not in neutral_classes()]


def scored(boxes: list) -> list[int]:
    """Bunlardan puanlananlar, yani yeterince buyuk olanlar."""
    return [k for k in signs_of(boxes) if short_side(boxes[k][1:]) >= SMALLEST]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, header: tuple[str, ...], rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n, 4) ve (m, 4) kutular icin (n, m) kesisim/birlesim oranlari."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-12)


def match(detections: np.ndarray, scores: np.ndarray, truth: np.ndarray,
          threshold: float = MATCH_IOU) -> np.ndarray:
    """Her tahmin icin eslestigi gercek kutunun sirasi, yoksa -1.

    Guveni en yuksek tahminden baslanir ve her gercek kutu bir kez verilir.
    Ayni levhaya ikinci kez atilan kutu yanlis sayilir.
    """
    out = np.full(len(detections), -1)
    ious = iou_matrix(detections, truth)
    free = np.ones(len(truth), bool)
    for i in np.argsort(-scores, kind="stable"):
        if not free.any():
            break
        row = np.where(free, ious[i], -1.0)
        j = int(row.argmax())
        if row[j] >= threshold:
            out[i], free[j] = j, False
    return out


def average_precision(hits: np.ndarray, scores: np.ndarray, positives: int) -> float:
    """Kesinlik-duyarlik egrisinin alti, 101 noktada (COCO ve Ultralytics gibi)."""
    if not positives or not len(hits):
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(hits[order])
    recall = tp / positives
    precision = tp / np.arange(1, len(hits) + 1)
    recall = np.concatenate(([0.0], recall, [recall[-1]], [1.0]))
    precision = np.concatenate(([1.0], precision, [0.0], [0.0]))
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    grid = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(grid, recall, precision), grid))


def excused(boxes: np.ndarray, neutral: np.ndarray) -> np.ndarray:
    """Levhaya oturmayan tahminlerden hangileri yanlis da sayilmaz?"""
    out = np.array([short_side(b) < SMALLEST for b in boxes], bool)
    if len(neutral):
        low = np.maximum(boxes[:, None, :2], neutral[None, :, :2])
        high = np.minimum(boxes[:, None, 2:], neutral[None, :, 2:])
        area = np.maximum((boxes[:, 2:] - boxes[:, :2]).prod(1), 1e-12)      # eni sifir tahmin olabiliyor
        inside = np.clip(high - low, 0, None).prod(2) / area[:, None]
        out |= inside.max(1) >= COVERED
    return out


class Evaluation:
    """Tahminleri gercek kutularla bir kez eslestirir, sonra her kesiti ucuza olcer."""

    def __init__(self, labels: dict[str, list], detections: list[dict[str, str]],
                 threshold: float = MATCH_IOU, everything: bool = False, forgive: bool = True):
        """`everything` v1'in olcusu: butun etiketler puanlanir. `forgive` kapaliyken
        puanlanmayan yerlere atilan kutular da yanlis sayilir."""
        self.frames = sorted(labels)
        picked = {f: list(range(len(labels[f]))) if everything else scored(labels[f]) for f in self.frames}
        by_frame: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in detections:
            if row["frame"] in labels:
                by_frame[row["frame"]].append(row)
        self.truth = [(f, k) for f in self.frames for k in picked[f]]
        index = {key: n for n, key in enumerate(self.truth)}
        frame, score, target, rows = [], [], [], []
        for f in self.frames:
            found = by_frame.get(f, [])
            if not found:
                continue
            boxes = np.array([[float(r[k]) for k in ("x1", "y1", "x2", "y2")] for r in found])
            scores = np.array([float(r["score"]) for r in found])
            signs = picked[f]
            real = np.array([labels[f][k][1:] for k in signs]).reshape(-1, 4)
            rest = np.array([b[1:] for k, b in enumerate(labels[f]) if k not in signs]).reshape(-1, 4)
            pairs = match(boxes, scores, real, threshold)
            strict = everything or not forgive
            keep = np.flatnonzero((pairs >= 0) | strict | ~excused(boxes, rest))
            frame += [f] * len(keep)
            score += scores[keep].tolist()
            target += [index[f, signs[pairs[i]]] if pairs[i] >= 0 else -1 for i in keep]
            rows += [found[i] for i in keep]
        self.frame = np.array(frame)
        self.score = np.array(score)
        self.target = np.array(target, int)
        self.rows = rows

    def ap(self, frames: set[str] | None = None) -> float:
        keep = slice(None) if frames is None else np.isin(self.frame, list(frames))
        positives = sum(1 for f, _ in self.truth if frames is None or f in frames)
        return average_precision(self.target[keep] >= 0, self.score[keep], positives)

    def at(self, conf: float, frames: set[str] | None = None) -> dict[str, float]:
        """Verilen esikte bulunan, kacan ve fazladan atilan kutular."""
        keep = self.score >= conf
        if frames is not None:
            keep &= np.isin(self.frame, list(frames))
        positives = sum(1 for f, _ in self.truth if frames is None or f in frames)
        hits = int((self.target[keep] >= 0).sum())
        made = int(keep.sum())
        looked = len(self.frames) if frames is None else len(frames)
        return {"boxes": positives, "found": hits, "false": made - hits, "frames": looked,
                "recall": hits / positives if positives else 0.0,
                "precision": hits / made if made else 0.0,
                "false_per_frame": (made - hits) / looked if looked else 0.0}

    def found(self, conf: float) -> set[tuple[str, int]]:
        """O esikte bulunan gercek kutular, (kare, kutu sirasi) olarak."""
        keep = (self.score >= conf) & (self.target >= 0)
        return {self.truth[j] for j in self.target[keep]}


def interval(values: list[float], level: float = 0.95) -> tuple[float, float]:
    low = (1 - level) / 2
    return float(np.quantile(values, low)), float(np.quantile(values, 1 - low))


def bootstrap_groups(groups: dict[str, str], measure, rounds: int = 1000,
                     seed: int = 0) -> list[float]:
    """Kareleri degil GRUPLARI yeniden orneklemeyle olcumun oynamasi.

    Ayni levhanin on karesi on bagimsiz kanit degil. Kareler tek tek
    orneklenseydi aralik oldugundan dar cikardi. `measure` kare agirliklari
    (kare -> kac kez secildi) alir ve bir sayi dondurur.
    """
    members: dict[str, list[str]] = defaultdict(list)
    for frame, group in groups.items():
        members[group].append(frame)
    names = sorted(members)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(rounds):
        weight: dict[str, int] = defaultdict(int)
        for k in rng.integers(0, len(names), len(names)):
            for frame in members[names[k]]:
                weight[frame] += 1
        out.append(measure(weight))
    return out
