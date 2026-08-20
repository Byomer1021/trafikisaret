"""Etiketli kutulari kirparak Asama 2 siniflandiricisinin verisini uretir.

Asama 1 "burada isaret var" diyor, Asama 2 hangisi oldugunu soyluyor. Ikincisi
tam kare degil KIRPMA uzerinde calisiyor ve sebebi veri: 280 kutu 25 sinifa
bolununce dedektor icin ise yaramaz, ama kirpma siniflandirmasinda her kutu
basli basina bir egitim ornegi.

Kenar payi (--pad)
------------------
Kutu tam levha kenarina cizildi. Siniflandirici icin biraz cevre iyi:
levhanin sekli (ucgen mi daire mi) kenar cizgisiyle belli oluyor ve sifir
paylı bir kirpma o cizgiyi kirpar. Ama fazlasi zararlı - arka plan baskin
gelirse model levhayi degil sokagi ogrenir. Varsayilan %15.

Gorsel gozden gecirme (--sheet)
-------------------------------
Kucuk kutulari tek tek acip kontrol etmek pratik degil; --sheet her sinifi tek
bir tabakada yan yana dizer. Yanlis etiket boyle goze carpiyor: 25 tane ucgen
uyari isaretinin arasindaki mavi daire bir bakista goruluyor. Ilk gecişte iki
hata bu yolla bulundu (4.90 m yukseklik tahdidi hiz_siniri yazilmisti).

Kullanim:
    python scripts/export_crops.py --sheet
    python scripts/export_crops.py --pad 0.10 --min-side 16
"""

from __future__ import annotations

import argparse
import math
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

#: Tabakada her kirpmanin kaplayacagi kare. Kutu medyani 39x33 px; bu
#: buyutmeden gozle kontrol edilemiyorlar.
CELL = 128

#: Tabakada satir basina hucre.
COLUMNS = 8


def load_classes(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def crop_box(
    frame: np.ndarray, box: tuple[float, float, float, float], pad: float
) -> np.ndarray | None:
    """Normalize kutuyu kenar payiyla kirpar; kadraj disina tasmaz."""
    height, width = frame.shape[:2]
    cx, cy, bw, bh = box
    half_w = bw * width / 2 * (1 + pad)
    half_h = bh * height / 2 * (1 + pad)
    x1 = max(0, int(cx * width - half_w))
    y1 = max(0, int(cy * height - half_h))
    x2 = min(width, int(cx * width + half_w))
    y2 = min(height, int(cy * height + half_h))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return frame[y1:y2, x1:x2]


def fit_cell(crop: np.ndarray, cell: int = CELL) -> np.ndarray:
    """Kirpmayi en-boy oranini bozmadan hucreye oturtur.

    Oran korunmali: levhanin kare mi dikdortgen mi oldugu sinif ayirt edici
    bir ipucu ve zorla kareye esnetmek onu yok eder.
    """
    height, width = crop.shape[:2]
    scale = min(cell / width, cell / height)
    resized = cv2.resize(
        crop, (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
    )
    canvas = np.full((cell, cell, 3), 30, np.uint8)
    y = (cell - resized.shape[0]) // 2
    x = (cell - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def contact_sheet(crops: list[tuple[np.ndarray, str]], title: str) -> np.ndarray:
    """Bir sinifin butun kirpmalarini tek tabakada dizer."""
    rows = math.ceil(len(crops) / COLUMNS)
    sheet = np.full((rows * (CELL + 18) + 30, COLUMNS * CELL, 3), 20, np.uint8)
    cv2.putText(sheet, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (80, 220, 80), 1, cv2.LINE_AA)
    for i, (crop, caption) in enumerate(crops):
        r, c = divmod(i, COLUMNS)
        y = 30 + r * (CELL + 18)
        x = c * CELL
        sheet[y:y + CELL, x:x + CELL] = fit_cell(crop)
        cv2.putText(sheet, caption[:20], (x + 2, y + CELL + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (170, 170, 175), 1, cv2.LINE_AA)
    return sheet


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--frames", type=Path, default=ROOT / "data" / "frames")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "crops")
    parser.add_argument("--classes", type=Path, default=ROOT / "data" / "classes.txt")
    parser.add_argument("--pad", type=float, default=0.15,
                        help="Kutu cevresine eklenen oran (0.15 = %%15)")
    parser.add_argument("--min-side", type=int, default=12,
                        help="Bu kenardan kucuk kirpmalar atlanir")
    parser.add_argument("--sheet", action="store_true",
                        help="Sinif basina gozden gecirme tabakasi uret")
    args = parser.parse_args(argv)

    classes = load_classes(args.classes)
    images = sorted(args.frames.glob("*.jpg"))
    if not images:
        raise SystemExit(f"Kare bulunamadi: {args.frames}")

    by_class: dict[int, list[tuple[np.ndarray, str]]] = defaultdict(list)
    skipped = 0

    for image in images:
        label = image.with_suffix(".txt")
        if not label.exists():
            continue
        lines = [ln for ln in label.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue
        frame = cv2.imread(str(image))
        if frame is None:
            continue
        for i, line in enumerate(lines):
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            box = tuple(float(v) for v in parts[1:])
            crop = crop_box(frame, box, args.pad)
            if crop is None or min(crop.shape[:2]) < args.min_side:
                skipped += 1
                continue
            by_class[class_id].append((crop, f"{image.stem}#{i}"))

    if not by_class:
        raise SystemExit("Hic kirpma uretilemedi.")

    # Klasorler ONCE temizleniyor. Aksi halde eski kirpmalar birikiyor ve
    # sessizce yaniltiyor: `diger`den `diger_uyari`ya tasinan 17 levha, sinif
    # klasorunde dosya olarak kaldigi icin gozden gecirme tabakasi 45 yerine
    # 65 kirpma gosteriyordu. Kirpmalar tamamen turetilmis veri; her seferinde
    # sifirdan yazilmalari dogru davranis.
    if args.out.is_dir():
        for folder in args.out.iterdir():
            if folder.is_dir() and folder.name != "_tabakalar":
                shutil.rmtree(folder)
    args.out.mkdir(parents=True, exist_ok=True)
    total = 0
    for class_id, crops in sorted(by_class.items()):
        name = classes[class_id] if class_id < len(classes) else str(class_id)
        folder = args.out / f"{class_id:02d}_{name}"
        folder.mkdir(parents=True, exist_ok=True)
        for crop, caption in crops:
            cv2.imwrite(str(folder / f"{caption.replace('#', '_')}.jpg"), crop)
        total += len(crops)

    header = f"{'sinif':<26}{'kirpma':>8}"
    print(f"{len(images)} kare tarandi, kenar payi %{args.pad * 100:.0f}\n")
    print(header)
    print("-" * len(header))
    for class_id, crops in sorted(by_class.items(), key=lambda kv: -len(kv[1])):
        name = classes[class_id] if class_id < len(classes) else str(class_id)
        # 15 ornegin altindaki siniflar Asama 2 icin egitilebilir degil;
        # on raporda esik boyle belirlenmisti, burada gorunur kalsin.
        mark = "" if len(crops) >= 15 else "  <- 15 altinda"
        print(f"{name:<26}{len(crops):>8}{mark}")
    print(f"\n{total} kirpma, {len(by_class)} sinif -> {args.out}")
    if skipped:
        print(f"{skipped} kutu atlandi (kenar {args.min_side} px altinda)")

    if args.sheet:
        sheets = args.out / "_tabakalar"
        sheets.mkdir(parents=True, exist_ok=True)
        for class_id, crops in sorted(by_class.items()):
            name = classes[class_id] if class_id < len(classes) else str(class_id)
            sheet = contact_sheet(crops, f"[{class_id}] {name}  ({len(crops)})")
            cv2.imwrite(str(sheets / f"{class_id:02d}_{name}.jpg"), sheet)
        print(f"\ngozden gecirme tabakalari -> {sheets}")
        print("Her tabakayi ac ve arasina karismis levhayi ara; yanlis etiket")
        print("benzerlerin yanina dizilince goze carpiyor.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
