"""Karedeki levhalari bulur ve adlarini soyler.

Iki model var. Dedektor kareden kutulari cikariyor. Siniflandirici her kutuya
bakip once orada gercekten levha olup olmadigini, sonra levhanin adini soyluyor.
Ikisi de kareyi kucultmeden goruyor. Kutunun puani dedektorun guveni ile "burada
levha var" olasiliginin carpimi, esigi gecemeyen kutu gosterilmiyor.

"Bilmiyorum" bir cevap
----------------------
Siniflandiricinin cikislarindan biri `?`. Listede olmayan levhalarla egitildi:
`diger` diye etiketlenenler ve yeterince ornegi olmayan siniflar. Yani "emin
degilim" kadar "bu levha listemde yok" da diyebiliyor.

Esikler olcumden geliyor. `evaluate.py` onlari gorulmemis karelerdeki
tahminlerden hesapliyor ve `results/findings.json` dosyasina yaziyor, buradaki
degerlerin ayni kaldigini `tests/test_findings.py` kontrol ediyor.

Kullanim:
    python scripts/detect_signs.py kare.jpg
    python scripts/detect_signs.py video.mkv --out cikti.mp4 --start 60 --end 90
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # bos deger Windows'ta yok sayiliyor

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from metrics import ROOT  # noqa: E402

DETECTOR = ROOT / "weights" / "detector.pt"
CLASSIFIER = ROOT / "weights" / "classifier.pt"

#: Ortak puani bunun altinda kalan kutu gosterilmiyor.
CONF = 0.379

KNOWN, UNKNOWN = (60, 220, 60), (60, 170, 235)
DARK = (18, 18, 18)


@dataclass
class Sign:
    """Bulunan levha. Kutu 0-1 araliginda, `score` iki modelin ortak puani, `name` bos ise model adini bilmiyor."""

    box: tuple[float, float, float, float]
    score: float
    name: str | None
    chance: float

    @property
    def text(self) -> str:
        return f"{self.name.replace('_', ' ') if self.name else '?'} {self.chance:.2f}"


def decide(found: list, answers: np.ndarray, kinds: list[str], conf: float) -> list[Sign]:
    """Iki modelin cevabini birlestirir. Ikinci modelin levha saymadigi kutu burada dusuyor."""
    from train_classifier import OTHER, read

    out = []
    for (box, score), row in zip(found, answers):
        sign, ((name, chance), *_) = read(row, kinds)
        if score * sign >= conf:
            out.append(Sign(tuple(box), score * sign, None if name == OTHER else name, chance))
    return out


class SignReader:
    """Kareyi alir, icindeki levhalari verir."""

    def __init__(self, detector: Path = DETECTOR, classifier: Path = CLASSIFIER,
                 conf: float = CONF) -> None:
        from ultralytics import YOLO

        from train_classifier import load_model

        for path in (detector, classifier):
            if not path.is_file():
                raise SystemExit(f"Agirlik yok: {path}")
        self.detector = YOLO(str(detector))
        self.classifier, self.kinds = load_model(classifier)
        self.conf = conf

    def __call__(self, frame: np.ndarray) -> list[Sign]:
        from train_classifier import cut, name_all
        from train_detector import scan

        # Ortak puan dedektorun guvenini gecemez, esigin altindaki kutuya bakmaya gerek yok.
        found = scan(self.detector, frame, self.conf)
        if not found:
            return []
        answers = name_all(self.classifier, np.stack([cut(frame, np.array(b)) for b, _ in found]))
        return decide(found, answers, self.kinds, self.conf)


def draw(frame: np.ndarray, signs: list[Sign]) -> np.ndarray:
    """Kutulari ve adlari karenin kopyasina cizer. Ayni direkteki levhalarin yazisi cakismaz."""
    out = frame.copy()
    height, width = out.shape[:2]
    size = width / 1920                      # yazi 1080p'de de 4K'da da ayni gorunsun
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.7 * size, max(1, round(2 * size))
    taken: list[tuple[int, int, int, int]] = []

    def free(r) -> bool:
        return 0 <= r[1] and r[3] < height and all(
            r[2] < t[0] or r[0] > t[2] or r[3] < t[1] or r[1] > t[3] for t in taken)

    for sign in sorted(signs, key=lambda s: s.box[1]):
        x1, y1, x2, y2 = (int(v) for v in np.array(sign.box) * (width, height, width, height))
        color = KNOWN if sign.name else UNKNOWN
        cv2.rectangle(out, (x1, y1), (x2, y2), color, max(1, round(3 * size)))
        (tw, th), _ = cv2.getTextSize(sign.text, font, scale, thick)
        gap = round(8 * size)
        x = min(x1, width - tw - gap)
        for base in [y1 - gap] + [y2 + th + gap + k * (th + 2 * gap) for k in range(5)]:
            area = (x - gap // 2, base - th - gap // 2, x + tw + gap // 2, base + gap // 2)
            if free(area):
                break
        taken.append(area)
        cv2.rectangle(out, area[:2], area[2:], DARK, -1)
        cv2.putText(out, sign.text, (x, base), font, scale, color, thick, cv2.LINE_AA)
    return out


def read_image(path: Path) -> np.ndarray:
    """cv2.imread Turkce karakterli yollari Windows'ta acamiyor."""
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Goruntu okunamadi: {path}")
    return image


def write_image(target: Path, image: np.ndarray) -> None:
    """cv2.imwrite yazamayinca istisna atmaz, False doner ve cikti sessizce eksik kalir."""
    target.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(target.suffix, image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise SystemExit(f"Yazilamadi: {target}")
    data.tofile(str(target))


def on_image(reader: SignReader, source: Path, target: Path) -> None:
    frame = read_image(source)
    signs = reader(frame)
    write_image(target, draw(frame, signs))
    for s in signs:
        print(f"  {s.name or '? (listede yok ya da emin degil)':<34} "
              f"ad {s.chance:.2f}  kutu {s.score:.2f}")
    print(f"{len(signs)} levha -> {target}")


def on_video(reader: SignReader, source: Path, target: Path, start: float, end: float | None,
             every: int) -> None:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise SystemExit(f"Video acilamadi: {source}")
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"),
                             (capture.get(cv2.CAP_PROP_FPS) or 30.0) / every, size)
    if not writer.isOpened():
        raise SystemExit(f"Video yazilamadi: {target}")
    began, index, done, boxes, unknown = time.perf_counter(), 0, 0, 0, 0
    while capture.grab():
        if end is not None and capture.get(cv2.CAP_PROP_POS_MSEC) / 1000 > end:
            break
        index += 1
        if (index - 1) % every:
            continue
        ok, frame = capture.retrieve()
        if not ok:
            break
        signs = reader(frame)
        writer.write(draw(frame, signs))
        done, boxes = done + 1, boxes + len(signs)
        unknown += sum(s.name is None for s in signs)
        if done % 20 == 0:
            print(f"  {done} kare, {boxes} kutu", flush=True)
    capture.release()
    writer.release()
    print(f"{done} kare, {boxes} kutu ({unknown} tanesi `?`), "
          f"kare basina {(time.perf_counter() - began) / max(done, 1):.2f} sn -> {target}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="Goruntu ya da video")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--detector", type=Path, default=DETECTOR)
    parser.add_argument("--classifier", type=Path, default=CLASSIFIER)
    parser.add_argument("--conf", type=float, default=CONF)
    parser.add_argument("--start", type=float, default=0.0, help="Video: baslangic saniyesi")
    parser.add_argument("--end", type=float, default=None, help="Video: bitis saniyesi")
    parser.add_argument("--every", type=int, default=1, help="Video: kac karede bir islensin")
    args = parser.parse_args(argv)

    if not args.source.is_file():
        raise SystemExit(f"Kaynak yok: {args.source}")
    reader = SignReader(args.detector, args.classifier, args.conf)
    still = args.source.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    target = args.out or args.source.with_name(
        f"{args.source.stem}_isaretli{'.jpg' if still else '.mp4'}")
    if still:
        on_image(reader, args.source, target)
    else:
        on_video(reader, args.source, target, args.start, args.end, args.every)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
