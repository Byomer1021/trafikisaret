"""Ayni levhayi gosteren ama zamanda uzak kareleri sahnenin geometrisinden bulur.

v1 iki kareyi, aralarinda 6 saniyeden az varsa ayni sayiyordu. Arac kirmizida
45 saniye beklediginde ayni levha hem egitimde hem testte kaldi: test
kutularinin 75'inden 23'u boyleydi.

Buradaki olcu zamana bakmiyor. Iki karenin butun sahnesi ortak noktalardan
hizalaniyor. Hizalama tutuyorsa ve bir karedeki kutu otekindeki ayni sinifli
kutunun ustune dusuyorsa ikisi ayni levhadir. Yalnizca levhanin kendisine
bakmak yetmezdi, cunku iki ayri yaya gecidi levhasi birbirine benzer. Sahnenin
tamami benzemez.

Cikti `data/scene_matches.csv`. Kareler (goruntuler) ister, birkac dakika surer.

Kullanim:
    python scripts/match_scenes.py
"""

from __future__ import annotations

import argparse
import itertools
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from metrics import FRAMES, ROOT, iou_matrix, read_labels, signs_of, source_of, write_csv

#: Hizalamayi destekleyen en az nokta sayisi.
MIN_POINTS = 25
#: Hizalanan kutunun otekiyle ortusmesi.
MIN_OVERLAP = 0.3

WIDTH = 1280
_cache: dict[str, tuple] = {}
_truth: dict[str, list] = {}


def start() -> None:
    _truth.update(read_labels())


def features(stem: str) -> tuple:
    if stem not in _cache:
        data = np.fromfile(str(FRAMES / f"{stem}.jpg"), np.uint8)
        gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        gray = cv2.resize(gray, (WIDTH, int(gray.shape[0] * WIDTH / gray.shape[1])))
        mask = np.zeros_like(gray)
        mask[: int(gray.shape[0] * 0.75)] = 255      # kaput her karede ayni, disarida
        points, words = cv2.ORB_create(3000).detectAndCompute(gray, mask)
        size = np.array([gray.shape[1], gray.shape[0]], np.float32)
        _cache[stem] = np.float32([p.pt for p in points]) / size if points else None, words, size
        if len(_cache) > 400:
            _cache.pop(next(iter(_cache)))
    return _cache[stem]


def compare(pair: tuple[str, str]) -> list[tuple]:
    a, b = pair
    cv2.setNumThreads(1)
    points_a, words_a, size = features(a)
    points_b, words_b, _ = features(b)
    if words_a is None or words_b is None:
        return []
    found = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(words_a, words_b, k=2)
    good = [m[0] for m in found if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 12:
        return []
    source = points_a[[m.queryIdx for m in good]] * size
    target = points_b[[m.trainIdx for m in good]] * size
    warp, inlier = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
    if warp is None or inlier.sum() < MIN_POINTS:
        return []
    out = []
    boxes_b = _truth[b]
    for i in signs_of(_truth[a]):
        kind, x1, y1, x2, y2 = _truth[a][i]
        corners = np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]) * size
        moved = cv2.perspectiveTransform(corners, warp)[0] / size
        carried = np.array([[*moved.min(0), *moved.max(0)]])
        for j, other in enumerate(boxes_b):
            overlap = float(iou_matrix(carried, np.array([other[1:]]))[0, 0])
            if other[0] == kind and overlap >= MIN_OVERLAP:
                out.append((a, i, b, j, int(inlier.sum()), round(overlap, 2)))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "scene_matches.csv")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    by_source: dict[str, list[str]] = defaultdict(list)
    kinds = {}
    for frame, boxes in read_labels().items():
        if signs_of(boxes):
            by_source[source_of(frame)].append(frame)
            kinds[frame] = {boxes[k][0] for k in signs_of(boxes)}
    pairs = [(a, b) for frames in by_source.values()
             for a, b in itertools.combinations(frames, 2) if kinds[a] & kinds[b]]
    print(f"{len(pairs)} kare cifti (ayni kayit, ortak sinif)")

    rows: list[tuple] = []
    with ProcessPoolExecutor(args.workers, initializer=start) as pool:
        for part in pool.map(compare, pairs, chunksize=64):
            rows += part
    write_csv(args.out, ("frame_a", "box_a", "frame_b", "box_b", "points", "overlap"),
              sorted(rows))
    print(f"{len(rows)} kutu cifti ayni levha -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
