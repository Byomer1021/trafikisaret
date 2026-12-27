"""Asama 1: sinif bagimsiz levha dedektorunu egitir ve gormedigi karelerde olcer.

Dedektor yalnizca "burada bir trafik levhasi var" diyor, hangisi oldugunu Asama
2 soyluyor. Sebep veri miktari: bin kadar kutu otuz sinifa dagilinca sinif
basina otuz ornek dusuyor, tek sinifta toplaninca hepsi ayni modeli besliyor.

Nasil olculuyor
---------------
Bes kat var (`data/folds.csv`). k katinin karelerini, o katin hicbir parcasini
gormemis model tarar. Boylece kutularin hepsi bir kez ve gorulmemis olarak
olculur. Tahminler `results/detections.csv` dosyasina yazilir, sayilar oradan
`evaluate.py` ile cikar.

Egitim sirasinda olcum yapilmiyor ve "en iyi" agirlik secilmiyor, hep son
epoch'un agirligi kullaniliyor. v1 en iyi epoch'u dogrulama kumesine bakarak
seciyordu. Capraz dogrulamada bu, olculen kareye bakip secmek olurdu.

Donanim
-------
Egitim CPU'da. Bu makinedeki GTX 1080 surekli yuk altinda uc kez ekran
baglantisini dusurdu.

Kullanim:
    python scripts/train_detector.py                   # bes kat, egit ve olc
    python scripts/train_detector.py --folds 0 1       # yalniz iki kat
    python scripts/train_detector.py --final           # yayimlanan model, butun veri
    python scripts/train_detector.py --zero-shot       # hazir agirlik, hic egitmeden

Baslangic agirligi `yolov8n-oiv7.pt`. Open Images'ta "traffic sign" diye bir
sinif var, yani model levhanin neye benzedigini az cok biliyor.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # bos deger Windows'ta yok sayiliyor

from make_tiles import SIZE  # noqa: E402
from metrics import ROOT, read_csv, write_csv  # noqa: E402

TILES = ROOT / "data" / "tiles"
NATIVE = ROOT / "data" / "frames_native"

#: Bundan dusuk guvenli kutular yazilmiyor. Egrinin kuyruguna etkisi yok.
MIN_CONF = 0.01
SIGN_NAMES = {"levha", "traffic sign", "stop sign"}
HEADER = ("frame", "x1", "y1", "x2", "y2", "score")


def torch_threads(count: int) -> None:
    import torch

    torch.set_num_threads(count)


def train(fold: str, run: Path, start: str, epochs: int, batch: int, tracked: bool,
          rate: float, freeze: int | None, threads: int) -> Path:
    """Bir katin disinda kalan butun parcalarla egitir, son agirligi verir."""
    from ultralytics import YOLO

    torch_threads(threads)
    listing = TILES / f"egitim_{fold}{'_takip' if tracked else ''}.txt"
    if not listing.is_file():
        raise SystemExit(f"Egitim listesi yok: {listing}\nOnce: python scripts/make_tiles.py")
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True)
    # Ultralytics bir dogrulama listesi istiyor ama olcum burada yapilmiyor.
    first = listing.read_text(encoding="utf-8").splitlines()[0]
    (TILES / "bos_dogrulama.txt").write_text(first + "\n", encoding="utf-8")
    data = run / "data.yaml"
    data.write_text(f"path: {TILES.as_posix()}\ntrain: {listing.name}\n"
                    f"val: bos_dogrulama.txt\nnc: 1\nnames:\n  0: levha\n", encoding="utf-8")
    YOLO(start).train(
        data=str(data), project=str(run.parent), name=run.name, exist_ok=True,
        imgsz=SIZE, epochs=epochs, batch=batch, nbs=batch, device="cpu", workers=0,
        optimizer="AdamW", lr0=rate, lrf=0.05, warmup_epochs=0.3, freeze=freeze,
        val=False, patience=0, plots=False, verbose=False, seed=0,
        # Dort parca tek girdide birlesiyor: ayni surede dort kat cesitli arka plan.
        mosaic=1.0, close_mosaic=1, scale=0.5,
        # "Sola donulmez" aynalanirsa "saga donulmez" olur.
        fliplr=0.0, flipud=0.0,
    )
    weights = run / "weights" / "last.pt"
    (run / "weights" / "best.pt").unlink(missing_ok=True)
    return weights


def scan(model, image, conf: float = MIN_CONF, kinds: list[int] | None = None) -> list[tuple]:
    """Tam kareyi kucultmeden tarar, 0-1 araliginda (kutu, guven) listesi verir."""
    h, w = image.shape[:2]
    size = [-(-h // 32) * 32, -(-w // 32) * 32]
    found = model.predict(image, imgsz=size, conf=conf, iou=0.5, max_det=100, classes=kinds,
                          agnostic_nms=True, device="cpu", verbose=False)[0].boxes
    return list(zip(found.xyxyn.tolist(), found.conf.tolist()))


def detect(weights: Path, frames: list[str]) -> list[tuple]:
    import cv2
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(str(weights))
    # Kendi modelimizin tek sinifi var, hazir modelin 601 sinifindan ikisi levha.
    kinds = [k for k, name in model.names.items() if name.lower() in SIGN_NAMES]
    rows = []
    for frame in frames:
        image = cv2.imdecode(np.fromfile(str(NATIVE / f"{frame}.jpg"), np.uint8),
                             cv2.IMREAD_COLOR)
        rows += [(frame, *(f"{v:.5f}" for v in box), f"{score:.4f}")
                 for box, score in scan(model, image, kinds=kinds)]
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4"])
    parser.add_argument("--final", action="store_true",
                        help="Butun veriyle egit, weights/detector.pt olarak birak")
    parser.add_argument("--start", default="yolov8n-oiv7.pt", help="Baslangic agirligi")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--rate", type=float, default=0.001)
    parser.add_argument("--freeze", type=int, default=None)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--no-tracked", action="store_true",
                        help="Takipten gelen ek gorunumleri kullanma")
    parser.add_argument("--name", default="det", help="runs/v2 altindaki ad")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "detections.csv")
    parser.add_argument("--detect-only", action="store_true", help="Egitme, eldeki agirliklarla tara")
    parser.add_argument("--zero-shot", action="store_true",
                        help="Baslangic agirligini egitmeden olc, results/openimages.csv")
    args = parser.parse_args(argv)

    folds = {r["frame"]: r["fold"] for r in read_csv(ROOT / "data" / "folds.csv")}
    if args.zero_shot:
        torch_threads(args.threads)
        rows = detect(Path(args.start), sorted(folds))
        write_csv(ROOT / "results" / "openimages.csv", HEADER, sorted(rows))
        print(f"{len(rows)} tahmin -> results/openimages.csv")
        return 0

    runs = ROOT / "runs" / "v2"
    settings = (args.start, args.epochs, args.batch, not args.no_tracked, args.rate,
                args.freeze, args.threads)
    if args.final:
        weights = train("hepsi", runs / f"{args.name}_hepsi", *settings)
        target = ROOT / "weights" / "detector.pt"
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(weights, target)
        print(f"butun veriyle egitildi -> {target}")
        return 0

    rows: list[tuple] = []
    for fold in args.folds:
        started = time.perf_counter()
        run = runs / f"{args.name}_{fold}"
        weights = run / "weights" / "last.pt"
        if not args.detect_only:
            weights = train(fold, run, *settings)
        middle = time.perf_counter()
        rows += detect(weights, sorted(f for f, k in folds.items() if k == fold))
        print(f"kat {fold}: egitim {(middle - started) / 60:.0f} dk, "
              f"tarama {(time.perf_counter() - middle) / 60:.0f} dk", flush=True)
        write_csv(args.out, HEADER, sorted(rows))
    print(f"{len(rows)} tahmin -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
