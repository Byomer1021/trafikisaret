"""Isaret bulunan anlarin etrafindan kare cikarir (Asama 2).

Duzgun zamansal ornekleme 150 karede 90 kutu verdi - kare basina 0.6. Bu
yogunlukla 700 kutuya ulasmak icin yaklasik 1166 kare etiketlemek gerekirdi ve
bu, ayrilan butcenin cok otesinde.

Ucuz yol: **nerede isaret oldugunu artik biliyoruz.** Etiketli her karenin
zaman damgasi dosya adinda; o anin birkac saniye oncesi ve sonrasi buyuk
olasilikla ayni isareti daha yakin ya da daha uzaktan iceriyor.

Bu, sinif basina ornegi cogaltmanin en verimli yolu:

- Ayni fiziksel isaret farkli olcek ve acida ayri bir egitim ornegi sayilir.
  Siniflandirici asamasi icin bu tam olarak istenen cesitlilik.
- Etiketlemesi hizli: karede ne oldugunu zaten biliyorsun, yalnizca kutuyu
  yeni olcegine tasiyorsun.
- Bos kare israfi yok - bu karelerde isaret oldugu neredeyse kesin.

Bedeli durustce: uretilen ornekler bagimsiz degil. Ayni levhanin farkli
mesafeden gorunumleri, farkli levhalar kadar bilgi tasimaz. Bu yuzden
egitim/dogrulama ayrimi KARE bazinda degil, KAYNAK AN bazinda yapilmali -
ayni isaretin bir gorunumu egitimde digeri dogrulamada olursa metrik sisirilir.
Bunu `scripts/split_dataset.py` uygulayacak.

Kullanim:
    python scripts/expand_frames.py --videos "C:/Users/<kullanici>/Videos"
    python scripts/expand_frames.py --videos <klasor> --window 3 --step 1.0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

#: Etiketli anin kac saniye once/sonrasina bakilacagi.
DEFAULT_WINDOW = 2.5
#: O pencere icinde kac saniyede bir kare alinacagi.
DEFAULT_STEP = 1.0

VIDEO_SUFFIXES = (".mkv", ".mp4", ".mov", ".avi")


def find_video(stem: str, folder: Path) -> Path | None:
    """Kare dosya adindaki govdeden kaynak videoyu bulur.

    Kare adlari uretilirken bosluklar alt cizgiye cevrilmisti
    (`istabul yagmur.mkv` -> `istabul_yagmur_00123.jpg`), burada geri cevriliyor.
    """
    candidates = {stem, stem.replace("_", " ")}
    for name in candidates:
        for suffix in VIDEO_SUFFIXES:
            path = folder / f"{name}{suffix}"
            if path.is_file():
                return path
    return None


def labelled_moments(frames: Path) -> dict[str, list[int]]:
    """Kutu iceren karelerin kaynak ve saniye bilgisi."""
    moments: dict[str, list[int]] = {}
    for image in sorted(frames.glob("*.jpg")):
        label = image.with_suffix(".txt")
        if not label.exists() or not label.read_text(encoding="utf-8").strip():
            continue
        stem, _, seconds = image.stem.rpartition("_")
        if not seconds.isdigit():
            continue
        moments.setdefault(stem, []).append(int(seconds))
    return moments


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--videos", type=Path, required=True, help="Kaynak video klasoru")
    parser.add_argument("--frames", type=Path, default=Path("data/frames"))
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW,
                        help="Etiketli anin +/- kac saniyesi")
    parser.add_argument("--step", type=float, default=DEFAULT_STEP,
                        help="Pencere icinde kare araligi")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    moments = labelled_moments(args.frames)
    if not moments:
        raise SystemExit("Kutu iceren etiketli kare bulunamadi.")

    # Cikarilacak yeni zamanlar: pencere icinde, mevcut karelerle cakismayan.
    existing = {p.stem for p in args.frames.glob("*.jpg")}
    plan: dict[str, list[float]] = {}
    offsets = []
    k = -args.window
    while k <= args.window + 1e-6:
        if abs(k) > 1e-6:
            offsets.append(k)
        k += args.step

    for stem, seconds in moments.items():
        wanted: set[int] = set()
        for base in seconds:
            for off in offsets:
                t = int(round(base + off))
                if t >= 0 and f"{stem}_{t:05d}" not in existing:
                    wanted.add(t)
        if wanted:
            plan[stem] = sorted(float(t) for t in wanted)

    total = sum(len(v) for v in plan.values())
    print(f"{sum(len(v) for v in moments.values())} etiketli an")
    print(f"{total} yeni kare cikarilacak ({len(offsets)} kayma x an, cakisanlar dustu)\n")
    for stem, times in plan.items():
        video = find_video(stem, args.videos)
        state = video.name if video else "VIDEO BULUNAMADI"
        print(f"  {stem:<20} {len(times):>4} kare   <- {state}")

    if args.dry_run:
        print("\n--dry-run: dosya yazilmadi.")
        return 0

    written = 0
    for stem, times in plan.items():
        video = find_video(stem, args.videos)
        if video is None:
            print(f"atlaniyor - kaynak yok: {stem}")
            continue
        cap = cv2.VideoCapture(str(video))
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            if frame.shape[1] != args.width:
                scale = args.width / frame.shape[1]
                frame = cv2.resize(
                    frame, (args.width, int(round(frame.shape[0] * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            cv2.imwrite(
                str(args.frames / f"{stem}_{int(t):05d}.jpg"), frame,
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            )
            written += 1
        cap.release()
        print(f"  {stem}: bitti")

    print(f"\n{written} yeni kare yazildi -> {args.frames.resolve()}")
    print("Bunlarin cogunda isaret var; etiketlemesi de hizli olacak cunku")
    print("karede ne oldugunu komsu kareden zaten biliyorsun.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
