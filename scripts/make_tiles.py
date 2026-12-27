"""Dedektorun egitim verisi: asil cozunurlukten kesilmis 448 piksellik parcalar.

v1 kareyi 960'a kucultup egitiyordu. Ortanca levha 1920'lik karede 24 piksel
genisliginde, yani aga 12 piksel giriyordu. Ustelik modeli baska bir boyutta calistirmak sonucu degistiriyordu:
960'ta 0.724 olan duyarlik 1280'de 0.448'e dusmustu, cunku levhalar egitimde
gorulenden baska buyuklukte cikiyordu. Kareyi parcalayinca iki sorun birlikte
bitiyor. Parca kucultulmuyor, model de tam kareyi yine kucultmeden goruyor.

Uc tur parca var:

    kutu     levhanin cevresi, levha her seferinde parcanin baska yerinde
    bos      levha olmayan yerler (dukkan tabelasi, tente, stop lambasi)
    takip    ayni kutunun videodaki komsu karelerdeki hali (track_labels.py)

Parcanin kenarinda yarim kalan levha hem "levha" hem "levha degil" diye
ogretmek olurdu. Boyle bir parca yeniden kesiliyor, olmuyorsa yarim levhanin
ustu griye boyaniyor. Puanlanmayan kutular da (yon tabelasi, engel isareti,
okunmayan levha) ayni sebeple boyaniyor: model onlardan ne "levha" ne "levha
degil" diye bir sey ogreniyor.

Butun parcalar bir kez uretilir. Hangi katin egitimine girecegini
`data/folds.csv` belirler: olculen katin karelerinden cikan hicbir parca, takip
parcalari dahil, o katin egitim listesine giremez.

Kullanim:
    python scripts/make_tiles.py
"""

from __future__ import annotations

import argparse
import shutil
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from metrics import ROOT, iou_matrix, read_csv, read_labels, signs_of

SIZE = 448
#: Her levha icin parca sayisi.
PER_BOX = 3
#: Levhasiz karelerden ve kutulu karelerin bos yerlerinden alinan parca sayisi.
EMPTY_FRAME, FULL_FRAME = 3, 1
#: Kutunun en az bu kadari parcada kaliyorsa etiket sayilir.
VISIBLE = 0.75
#: Takipten gelen iki kutu bu kadar ortusuyorsa ayni levhanin iki kopyasidir.
DUPLICATE = 0.4

NATIVE, TRACKED = ROOT / "data" / "frames_native", ROOT / "data" / "frames_tracked"


def read_image(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def inside(boxes: np.ndarray, x: int, y: int) -> np.ndarray:
    """Her kutunun parcada gorunen orani."""
    if not len(boxes):
        return np.zeros(0)
    low = np.maximum(boxes[:, :2], (x, y))
    high = np.minimum(boxes[:, 2:], (x + SIZE, y + SIZE))
    area = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    return np.clip(high - low, 0, None).prod(1) / np.maximum(area, 1e-6)


def paint(tile: np.ndarray, box: np.ndarray, value) -> None:
    """Parcanin kutuya dusen yerini boyar. `value` tek bir renk ya da ayni boyda bir goruntu."""
    x1, y1 = np.clip(np.floor(box[:2]), 0, SIZE).astype(int)
    x2, y2 = np.clip(np.ceil(box[2:]), 0, SIZE).astype(int)
    tile[y1:y2, x1:x2] = value[y1:y2, x1:x2] if isinstance(value, np.ndarray) else value


def cut(image: np.ndarray, boxes: np.ndarray, x: int, y: int,
        neutral: np.ndarray = np.zeros((0, 4))) -> tuple[np.ndarray, list[str]]:
    """Parcayi ve YOLO etiketlerini verir, yarim kalan ve puanlanmayan kutulari griye boyar."""
    plain = image[y:y + SIZE, x:x + SIZE]
    tile = plain.copy()
    for box in neutral:
        paint(tile, box - (x, y, x, y), 114)
    if len(neutral):                        # panonun icindeki levha kendi basina etiketli olabilir
        for box in boxes:
            paint(tile, box - (x, y, x, y) + (-2, -2, 2, 2), plain)
    lines = []
    for box, seen in zip(boxes, inside(boxes, x, y)):
        x1, y1 = np.clip(box[:2] - (x, y), 0, SIZE)
        x2, y2 = np.clip(box[2:] - (x, y), 0, SIZE)
        if seen >= VISIBLE:
            lines.append(f"0 {(x1 + x2) / 2 / SIZE:.6f} {(y1 + y2) / 2 / SIZE:.6f} "
                         f"{(x2 - x1) / SIZE:.6f} {(y2 - y1) / SIZE:.6f}")
        elif seen > 0.05:
            paint(tile, box - (x, y, x, y), 114)
    return tile, lines


def around(rng, boxes: np.ndarray, k: int, width: int, height: int) -> tuple[int, int]:
    """k numarali kutuyu tam iceren, baskasini yarim birakmayan rastgele bir yer."""
    x1, y1, x2, y2 = boxes[k]
    low = np.maximum(0, np.ceil([x2 + 8 - SIZE, y2 + 8 - SIZE])).astype(int)
    high = np.minimum([width - SIZE, height - SIZE], np.floor([x1 - 8, y1 - 8])).astype(int)
    low, high = np.minimum(low, [width - SIZE, height - SIZE]), np.maximum(high, 0)
    best, best_cut = None, 9.0
    for _ in range(20):
        x = int(rng.integers(min(low[0], high[0]), max(low[0], high[0]) + 1))
        y = int(rng.integers(min(low[1], high[1]), max(low[1], high[1]) + 1))
        seen = inside(boxes, x, y)
        half = float(((seen > 0.05) & (seen < VISIBLE)).sum())
        if half < best_cut:
            best, best_cut = (x, y), half
        if not half:
            break
    return best


def save(out: Path, name: str, tile: np.ndarray, lines: list[str]) -> str:
    _, data = cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 95])
    data.tofile(str(out / "images" / f"{name}.jpg"))
    (out / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                 encoding="utf-8")
    return name


def tile_labelled(job) -> list[tuple[str, str, str]]:
    frame, boxes, out = job
    rng = np.random.default_rng(zlib.crc32(frame.encode()))   # her kosuda ayni parcalar
    image = read_image(NATIVE / f"{frame}.jpg")
    height, width = image.shape[:2]
    scale = (width, height, width, height)
    signs = signs_of(boxes)
    real = np.array([boxes[k][1:] for k in signs]).reshape(-1, 4) * scale
    rest = np.array([b[1:] for k, b in enumerate(boxes) if k not in signs]).reshape(-1, 4) * scale
    rows = []
    for k in range(len(real)):
        for n in range(PER_BOX):
            x, y = around(rng, real, k, width, height)
            rows.append((save(out, f"{frame}_k{k}{n}", *cut(image, real, x, y, rest)), frame, "kutu"))
    for n in range(FULL_FRAME if len(real) else EMPTY_FRAME):
        for _ in range(30):
            x, y = int(rng.integers(0, width - SIZE + 1)), int(rng.integers(0, height - SIZE + 1))
            if not len(real) or inside(real, x, y).max() <= 0.0:
                rows.append((save(out, f"{frame}_b{n}", *cut(image, real, x, y, rest)), frame, "bos"))
                break
    return rows


def tile_tracked(job) -> list[tuple[str, str, str]]:
    name, views, neutral, lost, out = job
    rng = np.random.default_rng(int(name.rpartition("_")[2]))
    image = read_image(TRACKED / f"{name}.jpg")
    height, width = image.shape[:2]
    scale = np.array([width, height, width, height])
    # Ayni levhaya iki ayri etiketli kareden takip gelebilir, benzerligi yuksek olan kalir.
    keep: list[tuple[str, np.ndarray]] = []
    for origin, box, _ in sorted(views, key=lambda v: -v[2]):
        real = np.array(box) * scale
        if not keep or iou_matrix(real[None], np.array([b for _, b in keep])).max() < DUPLICATE:
            keep.append((origin, real))
    boxes = np.array([b for _, b in keep])
    rest = np.array(neutral).reshape(-1, 4) * scale
    risky = np.array(lost).reshape(-1, 4) * scale
    rows = []
    for k, (origin, _) in enumerate(keep):
        x, y = around(rng, boxes, k, width, height)
        # Takibi kopan levha hala burada bir yerde olabilir ve etiketi yok.
        if len(risky) and inside(risky, x, y).max() > 0:
            continue
        rows.append((save(out, f"{name}_t{k}", *cut(image, boxes, x, y, rest)), origin, "takip"))
    return rows


def tracked_jobs(labels: dict, out: Path) -> list[tuple]:
    """Takip karelerini, o karede takibi kopmus levhalarin son yeriyle birlikte toplar."""
    by_frame: dict[str, list] = defaultdict(list)
    seen: dict[tuple[str, int], list] = defaultdict(list)
    for r in read_csv(ROOT / "data" / "tracks.csv"):
        origin, k = r["origin"], int(r["box"])
        box = [float(r[c]) for c in ("x1", "y1", "x2", "y2")]
        by_frame[r["frame"]].append((origin, k, box, float(r["similarity"])))
        seen[origin, k].append((int(r["frame"].rpartition("_")[2]), box))
    times = {r["frame"]: float(r["seconds"]) for r in read_csv(ROOT / "data" / "frame_times.csv")}
    jobs = []
    for name, views in by_frame.items():
        now = int(name.rpartition("_")[2])
        have = {(o, k) for o, k, _, _ in views}
        lost = []
        for origin in {o for o, _, _, _ in views}:
            for k in signs_of(labels[origin]):
                box = labels[origin][k]
                if (origin, k) in have:
                    continue
                spots = seen[origin, k] + [(round(times[origin] * 1000), list(box[1:]))]
                last = min(spots, key=lambda s: abs(s[0] - now))[1]
                w, h = last[2] - last[0], last[3] - last[1]
                lost.append([last[0] - w, last[1] - h, last[2] + w, last[3] + h])
        kinds = {(o, k): k in signs_of(labels[o]) for o, k, _, _ in views}
        signs = [(o, b, s) for o, k, b, s in views if kinds[o, k]]
        if signs:
            jobs.append((name, signs, [b for o, k, b, _ in views if not kinds[o, k]], lost, out))
    return jobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "tiles")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    labels = read_labels()
    folds = {r["frame"]: int(r["fold"]) for r in read_csv(ROOT / "data" / "folds.csv")}
    if args.out.is_dir():
        shutil.rmtree(args.out)           # eski parca kalirsa bolmeye sizar
    for kind in ("images", "labels"):
        (args.out / kind).mkdir(parents=True)

    rows: list[tuple[str, str, str]] = []
    with ProcessPoolExecutor(args.workers) as pool:
        for part in pool.map(tile_labelled, [(f, b, args.out) for f, b in labels.items()],
                             chunksize=8):
            rows += part
        for part in pool.map(tile_tracked, tracked_jobs(labels, args.out), chunksize=8):
            rows += part

    for k in sorted(set(folds.values())) + ["hepsi"]:
        for tag, kinds in (("", {"kutu", "bos"}), ("_takip", {"kutu", "bos", "takip"})):
            names = [n for n, frame, kind in rows if kind in kinds and folds[frame] != k]
            (args.out / f"egitim_{k}{tag}.txt").write_text(
                "\n".join(f"./images/{n}.jpg" for n in names) + "\n", encoding="utf-8")
    count = defaultdict(int)
    for _, _, kind in rows:
        count[kind] += 1
    print(", ".join(f"{n} {kind}" for kind, n in count.items()), "parcasi ->", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
