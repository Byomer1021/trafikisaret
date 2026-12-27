"""Islenmis kareleri videodan asil cozunurlukte geri alir.

v1 her kareyi 1920 genislige kucultup saklamisti. Kayitlar ise 2560x1440
(maltepe) ve 3840x2160 (yagmur, gece). Yani modelin en zayif oldugu yagmur ve
gecede levhalar olabileceginin yarisi buyuklukteydi. Etiketler 0-1 araliginda
yazildigi icin cozunurluk degisince bozulmuyor, yeni etiketleme gerekmiyor.

Kare adindaki saniye asagi yuvarlanmis: `maltepe_02461.jpg` 2461.0 ile 2462.0
arasindaki altmis kareden biri. O saniyenin butun kareleri okunuyor ve saklanan
goruntuye en cok benzeyen seciliyor. Benzerlik yeterli degilse kare yazilmiyor,
adi soyleniyor. Sessizce yanlis kareyi almak, kutulari kaydirmak olurdu.

Cikti `data/frames_native/` (depoya girmez, plaka ve yuz iceriyor) ve
`data/frame_times.csv` (girer: hangi karenin videonun neresinde oldugu).

Kullanim:
    python scripts/native_frames.py --videos "C:/Users/<kullanici>/Videos"
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from expand_frames import find_video
from metrics import ROOT, read_csv, second_of, source_of, write_csv

#: Karsilastirma bu boyutta yapiliyor. Kucuk olmasi hem hizli hem de JPEG
#: gurultusune duyarsiz.
THUMB = (320, 180)

#: Dogru karede fark 1-2 gri seviye cikiyor (JPEG kaybi). Arac hareket
#: halindeyken bir kare oncesi bile bunun ustune cikiyor.
MAX_DIFF = 3.0

#: Siradaki hedef bu kadar saniye icindeyse videoda yeniden konumlanmak yerine
#: okumaya devam ediliyor. Kayitlarda anahtar kareler 5-6 saniyede bir ve her
#: konumlanma bir oncekinden baslayip bosa cozuyor.
READ_ON = 4.0

#: Aranan kare bazen saniye sinirinin birkac milisaniye disinda kaliyor.
EDGE = 0.03


def load_moments(frames: Path) -> list[tuple[str, int, Path]]:
    """Islenmis kareler: (kayit, saniye, yol)."""
    return [(source_of(p.stem), second_of(p.stem), p) for p in sorted(frames.glob("*.jpg"))
            if p.with_suffix(".txt").exists()]


def thumb(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, THUMB, interpolation=cv2.INTER_AREA).astype(np.int16)


def quick_thumb(image: np.ndarray) -> np.ndarray:
    """Adaylari elemek icin: seyreltip kucultur, 4K karede on kat ucuz."""
    step = max(1, image.shape[1] // 960)
    return thumb(image[::step, ::step])


def read_image(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def frames_in_second(cap: cv2.VideoCapture, second: int):
    """O saniyenin karelerini (zaman, goruntu) olarak sirayla verir."""
    begin, end = second - EDGE, second + 1 + EDGE
    now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
    if not (begin - READ_ON <= now < begin):
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, begin) * 1000)
    while cap.grab():
        now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if now < begin:
            continue
        if now > end:
            return
        ok, frame = cap.retrieve()
        if ok:
            yield now, frame


def recover(job: tuple[Path, list[tuple[int, Path]], Path, int]) -> tuple[list, list]:
    """Arka arkaya gelen bir grup kareyi tek okumada geri alir."""
    video, moments, out, quality = job
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    rows, failed = [], []
    for second, path in moments:
        stored = read_image(path)
        rough, exact = quick_thumb(stored), thumb(stored)
        best, best_diff, best_time = None, float("inf"), 0.0
        for now, frame in frames_in_second(cap, second):
            diff = float(np.abs(quick_thumb(frame) - rough).mean())
            if diff < best_diff:
                best, best_diff, best_time = frame.copy(), diff, now
        if best is not None:
            best_diff = float(np.abs(thumb(best) - exact).mean())
        if best is None or best_diff > MAX_DIFF:
            failed.append((path.stem, round(best_diff, 2)))
            continue
        _, data = cv2.imencode(".jpg", best, [cv2.IMWRITE_JPEG_QUALITY, quality])
        data.tofile(str(out / path.name))
        rows.append((path.stem, f"{best_time:.3f}", best.shape[1], best.shape[0],
                     f"{best_diff:.2f}"))
    cap.release()
    return rows, failed


def runs_of(moments: list[tuple[int, Path]]) -> list[list[tuple[int, Path]]]:
    """Aralarinda en cok READ_ON saniye olan kareleri bir arada tutar."""
    out: list[list[tuple[int, Path]]] = []
    for moment in sorted(moments):
        if out and moment[0] - out[-1][-1][0] <= READ_ON:
            out[-1].append(moment)
        else:
            out.append([moment])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--frames", type=Path, default=ROOT / "data" / "frames")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "frames_native")
    parser.add_argument("--times", type=Path, default=ROOT / "data" / "frame_times.csv")
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[tuple] = []
    if args.times.is_file():              # yarim kalan is kaldigi yerden surer
        rows = [tuple(r.values()) for r in read_csv(args.times)
                if (args.out / f"{r['frame']}.jpg").is_file()]
    done = {row[0] for row in rows}
    by_source: dict[str, list[tuple[int, Path]]] = {}
    for source, second, path in load_moments(args.frames):
        if path.stem not in done:
            by_source.setdefault(source, []).append((second, path))

    jobs = []
    for source, moments in by_source.items():
        video = find_video(source, args.videos)
        if video is None:
            raise SystemExit(f"Video bulunamadi: {source}")
        jobs += [(video, run, args.out, args.quality) for run in runs_of(moments)]

    failed: list[tuple] = []
    with ProcessPoolExecutor(args.workers) as pool:
        for n, (found, missed) in enumerate(pool.map(recover, jobs), 1):
            rows += found
            failed += missed
            if n % 25 == 0:
                print(f"  {n}/{len(jobs)} parca, {len(rows)} kare", flush=True)

    write_csv(args.times, ("frame", "seconds", "width", "height", "difference"), sorted(rows))
    print(f"{len(rows)} kare -> {args.out}")
    if failed:
        print(f"{len(failed)} karenin videodaki karsiligi bulunamadi:")
        for stem, diff in failed:
            print(f"  {stem} (en yakin fark {diff})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
