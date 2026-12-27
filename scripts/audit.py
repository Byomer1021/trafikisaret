"""Unutulmus etiketleri bulmak icin: modellerin buldugu ama etiketi olmayan yerleri tek tek sordurur.

Neden gerekli
-------------
Ilk dedektorun "yanlis" dedigimiz kutularina bakinca yarisindan cogu gercek
levha cikti. Etiketleyen onlari atlamisti ve model, dogru buldugu icin ceza
aliyordu. Bu betik modelin supheli yerlerini numarali kesit tablolarina doker.
Model yalnizca yeri gosteriyor. Levha olup olmadigina ve adina kirpmaya bakilarak
karar veriliyor.

Is akisi
--------
    python scripts/audit.py queue results/detections.csv --least 0.1
        Etikete ve onceki kararlara dusmeyen tahminleri data/audit/ altina
        numarali tablolar ve queue.csv olarak yazar. Girdi olarak
        data/track_meetings.csv de verilebilir: takibin ulastigi ama kutusu
        olmayan yerler.

    data/audit/decisions.txt dosyasina kararlar yazilir. Her satir bir sinif
    ve numaralar, yazilmayan numara "levha degil" demektir. Kutusu zaten olan bir
    levhayi gosteren aday icin `mukerrer` yaziliyor:

        yaya_gecidi 12 15 88
        belirsiz 40
        mukerrer 31

    python scripts/audit.py apply --round 3
        Kararlari data/audit.csv'ye, levhalari etiket dosyalarina ekler. Yeni
        kutulari kenara oturtmak icin ardindan tighten_boxes.py calistirilir.

    python scripts/audit.py show --kind yaya_gecidi
        Eldeki etiketleri kutulari cizilmis halde doker. Etiketleri gozden
        gecirmenin en hizli yolu bu, bir tabloda 84 levha var.

Tablolarda plaka ya da yuz gorunebilir, o yuzden data/audit/ depoya girmez.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from metrics import (FRAMES, ROOT, SMALLEST, iou_matrix, neutral_classes, read_classes, read_csv,
                     read_labels, short_side, write_csv, write_label)

FOLDER = ROOT / "data" / "audit"
LOG = ROOT / "data" / "audit.csv"
#: `score` yeri gosteren tahminin guveni. Takibin gosterdigi ya da elle eklenen yerde bos.
HEADER = ("round", "frame", "x1", "y1", "x2", "y2", "score", "decision")
NOT_A_SIGN, DUPLICATE = "degil", "mukerrer"
#: Etikete ya da eski bir karara bu kadar degen tahmin yeniden sorulmaz.
KNOWN = 0.3
#: Iki aday bu kadar ortusuyorsa aynidir.
SAME = 0.45

COLUMNS, ROWS, CELL = 12, 7, 128


@lru_cache(4)
def frame_image(frame: str) -> np.ndarray:
    native = ROOT / "data" / "frames_native" / f"{frame}.jpg"
    path = native if native.is_file() else FRAMES / f"{frame}.jpg"
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def box_of(row: dict[str, str]) -> np.ndarray:
    return np.array([float(row[c]) for c in ("x1", "y1", "x2", "y2")])


def cell(frame: str, box, others: list, text: str, margin: float) -> np.ndarray:
    """Kutunun cevresi, istenirse karedeki obur kutularla birlikte, altinda yazisi."""
    image = frame_image(frame)
    scale = np.array([image.shape[1], image.shape[0]] * 2)
    real = np.array(box) * scale
    half = (real[2:] - real[:2]).max() * (0.5 + margin) + 2
    zoom, middle = CELL / (2 * half), (real[:2] + real[2:]) / 2
    move = np.float32([[zoom, 0, CELL / 2 - middle[0] * zoom], [0, zoom, CELL / 2 - middle[1] * zoom]])
    own = move.copy()
    if zoom < 0.6:                                  # buyuk kutu kucultulmeden once yumusatilir
        blur = int(1 / zoom)
        low = np.clip(middle - half, 0, scale[:2] - 1).astype(int)
        high = np.clip(middle + half + 1, 1, scale[:2]).astype(int)
        image = cv2.blur(image[low[1]:high[1], low[0]:high[0]], (blur, blur))
        move[:, 2] += low * zoom
    view = cv2.warpAffine(image, move, (CELL, CELL), borderValue=(90, 90, 90),
                          flags=cv2.INTER_CUBIC if zoom > 0.6 else cv2.INTER_LINEAR)
    if view.mean() < 45:                            # gece: gormek icin aydinlat
        view = np.clip(view.astype(float) * 2.2, 0, 255).astype(np.uint8)
    for other in others:
        corners = (np.array(other) * scale).reshape(2, 2) * zoom + (own[0, 2], own[1, 2])
        (x1, y1), (x2, y2) = np.round(corners).astype(int).tolist()
        mine = np.allclose(other, box)
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0) if mine else (160, 160, 160), 1)
    out = np.full((CELL + 18, CELL + 4, 3), 255, np.uint8)
    out[2:CELL + 2, 2:CELL + 2] = view
    cv2.putText(out, text, (3, CELL + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def sheets(cells: list[np.ndarray], folder: Path) -> int:
    """Kesitleri tablolara dizer, tablo sayisini verir."""
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("tablo_*.png"):
        old.unlink()
    per = COLUMNS * ROWS
    for page, start in enumerate(range(0, len(cells), per)):
        part = cells[start:start + per]
        part += [np.full_like(cells[0], 255)] * (-len(part) % COLUMNS)
        sheet = np.vstack([np.hstack(part[k:k + COLUMNS]) for k in range(0, len(part), COLUMNS)])
        cv2.imencode(".png", sheet)[1].tofile(str(folder / f"tablo_{page:02d}.png"))
    return -(-len(cells) // per)


def candidates(labels: dict, found: list[dict[str, str]], judged: list[dict[str, str]],
               least: float) -> list[tuple[str, np.ndarray, float]]:
    """Etiketi ve karari olmayan tahminler, kareye ve soldan saga sirali."""
    known: dict[str, list] = {f: [b[1:] for b in boxes] for f, boxes in labels.items()}
    for row in judged:
        known[row["frame"]].append(tuple(box_of(row)))
    out: dict[str, list[tuple[np.ndarray, float]]] = {}
    for row in sorted(found, key=lambda r: -float(r["score"])):
        box, score = box_of(row), float(row["score"])
        if score < least or short_side(box) < SMALLEST:
            continue
        old = np.array(known[row["frame"]]).reshape(-1, 4)
        mine = out.setdefault(row["frame"], [])
        if len(old) and iou_matrix(box[None], old).max() >= KNOWN:
            continue
        if mine and iou_matrix(box[None], np.array([b for b, _ in mine])).max() >= SAME:
            continue
        mine.append((box, score))
    return [(f, b, s) for f in sorted(out) for b, s in sorted(out[f], key=lambda v: v[0][0])]


def read_decisions(path: Path, names: list[str], count: int) -> dict[int, str]:
    """`sinif numara numara ...` satirlari. Ayni numara iki kez gecemez."""
    out: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        words = line.split("#")[0].split()
        if not words:
            continue
        if words[0] not in (*names, DUPLICATE):
            raise SystemExit(f"Boyle bir sinif yok: {words[0]}")
        for number in map(int, words[1:]):
            if not 0 <= number < count or number in out:
                raise SystemExit(f"Numara listede yok ya da iki kez yazilmis: {number}")
            out[number] = words[0]
    return out


def queue(args, labels: dict) -> int:
    found = [{**row, "score": row.get("score", row.get("similarity"))}
             for path in args.detections for row in read_csv(path)]
    from_model = all("score" in row for path in args.detections for row in read_csv(path)[:1])
    judged = read_csv(LOG) if LOG.is_file() else []
    todo = candidates(labels, found, judged, args.least)
    if not todo:
        print("Sorulacak aday kalmadi.")
        return 0
    cells = [cell(f, b, [], f"{n}  {s:.2f}", 0.38) for n, (f, b, s) in enumerate(todo)]
    pages = sheets(cells, FOLDER)
    write_csv(FOLDER / "queue.csv", ("n", "frame", "x1", "y1", "x2", "y2", "score"),
              [(n, f, *(f"{v:.5f}" for v in b), f"{s:.4f}" if from_model else "") for n, (f, b, s) in enumerate(todo)])
    print(f"{len(todo)} aday, {pages} tablo -> {FOLDER}")
    return 0


def apply(args, labels: dict) -> int:
    rows = read_csv(FOLDER / "queue.csv")
    names = read_classes()
    said = read_decisions(FOLDER / "decisions.txt", names, len(rows))
    judged = read_csv(LOG) if LOG.is_file() else []
    log, added = [tuple(r.values()) for r in judged], set()
    for n, row in enumerate(rows):
        decision = said.get(n, NOT_A_SIGN)
        log.append((args.round, row["frame"], row["x1"], row["y1"], row["x2"], row["y2"], row["score"], decision))
        if decision not in (NOT_A_SIGN, DUPLICATE):
            labels[row["frame"]].append((names.index(decision), *box_of(row).tolist()))
            added.add(row["frame"])
    for frame in added:
        write_label(FRAMES / f"{frame}.txt", labels[frame])
    write_csv(LOG, HEADER, log)
    print(f"{len(rows)} aday, {len(added)} karede "
          f"{sum(v != DUPLICATE for v in said.values())} yeni kutu")
    return 0


def show(args, labels: dict) -> int:
    names, neutral = read_classes(), neutral_classes()
    if args.kind and args.kind not in names:
        raise SystemExit(f"Boyle bir sinif yok: {args.kind}")
    picked = [(b[0], f, k) for f, boxes in labels.items() for k, b in enumerate(boxes)
              if (names[b[0]] == args.kind if args.kind else b[0] not in neutral)]
    cells = [cell(f, labels[f][k][1:], [b[1:] for b in labels[f]], f"{n} {names[c]}"[:20], 0.45)
             for n, (c, f, k) in enumerate(sorted(picked))]
    if not cells:
        print("Bu siniftan etiket yok.")
        return 0
    pages = sheets(cells, FOLDER)
    write_csv(FOLDER / "shown.csv", ("n", "frame", "box", "class"),
              [(n, f, k, names[c]) for n, (c, f, k) in enumerate(sorted(picked))])
    print(f"{len(cells)} etiket, {pages} tablo -> {FOLDER} (hangi kare oldugu shown.csv'de)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    orders = parser.add_subparsers(dest="order", required=True)
    one = orders.add_parser("queue")
    one.add_argument("detections", type=Path, nargs="+")
    one.add_argument("--least", type=float, default=0.1)
    two = orders.add_parser("apply")
    two.add_argument("--round", type=int, required=True)
    three = orders.add_parser("show")
    three.add_argument("--kind", default=None)
    args = parser.parse_args(argv)
    return {"queue": queue, "apply": apply, "show": show}[args.order](args, read_labels())


if __name__ == "__main__":
    raise SystemExit(main())
