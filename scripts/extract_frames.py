"""Videodan etiketleme icin kare cikarir (Asama 1).

Ilk surum kareleri "isaret icerme olasiligina" gore siralamayi deniyordu:
doygun kirmizi/mavi, dairesel ya da ucgen, kucuk bolgeler saymak. **Calismadi
ve neden calismadigi projenin kendisi hakkinda bir bulgu.**

Olculdu: yogun sehir bolumunde taranan 200 karenin 196'sinda aday bulundu ve
kare basina medyan 22 bolge cikti - gercek isaret sayisi 1-3 iken. Onizlemede
yakalananlar minare, dukkan tabelasi, kirmizi kiosk ve bilbord parcalariydi;
kadraktaki tek gercek trafik isareti ise kacirilmisti.

Sebep: Turkiye sehir kadrajinda ticari tabelalar trafik isaretiyle ayni renk ve
sekil istatistigini paylasiyor. Renk ve sekil bunlari ayiramaz - ayirabilseydi
zaten projeye gerek kalmazdi.

Bu yuzden kare secimi **duzgun zamansal ornekleme**. Israf var (bazi karelerde
isaret olmayacak) ama israf durust; sahte bir onceliklendirmeden iyidir.

Onyukleme plani: ilk parti elle etiketlenip kucuk bir dedektor egitilecek,
sonraki partiler o modelle on-isaretlenip insan tarafindan duzeltilecek. Model
KENDI verimizden ogrenecek - baska ulkelerin isaretleriyle egitilmis
dogrulanmamis bir modele bagimlilik olmayacak.

Kullanim:
    python scripts/extract_frames.py "C:/Users/.../maltepe.mkv" --count 60
    python scripts/extract_frames.py <video> --count 60 --start 300 --end 2600
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

#: Ayni isaretin ard arda gelen karelerde tekrar cikmamasi icin en az aralik.
MIN_GAP_SECONDS = 4.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/frames"))
    parser.add_argument("--count", type=int, default=60, help="Cikarilacak kare sayisi")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=None)
    parser.add_argument(
        "--skip-labelled", action="store_true",
        help="Etiketi olan kareleri yeniden yazma",
    )
    parser.add_argument("--width", type=int, default=1920, help="Kaydedilecek genislik")
    args = parser.parse_args(argv)

    if not args.video.is_file():
        raise SystemExit(f"Video bulunamadi: {args.video}")

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    end = min(args.end or duration, duration)
    span = end - args.start
    if span <= 0:
        cap.release()
        raise SystemExit("Gecersiz zaman araligi.")

    gap = max(MIN_GAP_SECONDS, span / max(1, args.count))
    times = [args.start + i * gap for i in range(args.count)]
    times = [t for t in times if t < end]

    print(f"{args.video.name}: {duration / 60:.1f} dk, {fps:.1f} fps")
    print(f"{len(times)} kare, aralarinda {gap:.1f} saniye")

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.video.stem.replace(" ", "_")
    written = korunan = 0
    for t in times:
        # Etiketli bir karenin goruntusunu yeniden yazmak icerik olarak
        # zararsiz (ayni kare, ayni piksel), ama emek orada duruyor ve ona
        # dokunmamak dogru varsayilan. Yeniden cozumleme zamani da bosa gider.
        if args.skip_labelled and (args.out / f"{stem}_{int(t):05d}.txt").exists():
            korunan += 1
            continue
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        if frame.shape[1] != args.width:
            scale = args.width / frame.shape[1]
            frame = cv2.resize(
                frame,
                (args.width, int(round(frame.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
        cv2.imwrite(
            str(args.out / f"{stem}_{int(t):05d}.jpg"), frame,
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )
        written += 1
    cap.release()

    print(f"{written} kare yazildi -> {args.out.resolve()}")
    if korunan:
        print(f"{korunan} kare atlandi (etiketi var, dokunulmadi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
