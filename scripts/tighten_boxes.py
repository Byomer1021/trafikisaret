"""Yeni isaretlenen kutulari levhanin kenarina oturtur ve her kutunun kaynagini yazar.

Neden gerekli
-------------
`maltepe_02039` ile `maltepe_02040` ayni video karesi. v1'de iki ayri adla
saklanmis ve ikisi de etiketlenmisti. Uzerindeki iki levhanin kutulari kendi
aralarinda yalnizca 0.29 ve 0.39 ortusuyordu. Dedektoru olcen kural 0.50
istedigine gore etiketleyenin kendisi o kareden kalirdi. Levhalar kucuk
(medyan 37 piksel) ve elle cizilen kutunun birkac piksel kaymasi ortusmeyi
yariya indiriyor.

Ne yapiyor
----------
Kutunun cevresi buyutulup SAM'a veriliyor, kutunun kendisi de "su nesne" diye
gosteriliyor. SAM o nesnenin kenarini cikariyor. Hangi nesnenin levha oldugu
kutuyla zaten soylenmis oluyor, betik yalnizca kenari buluyor. SAM bu veriyle
egitilmedi ve dedektorden haberi yok, yani olcu modele gore egilmiyor.

Kutu yerinde degisir (`data/frames/*.txt`), ne oldugu `data/sources.csv`
tablosuna yazilir. Tablodaki satiri duran kutuya bir daha dokunulmaz:

    source   elle (v1'de cizilmis), takip (videoda baska karede cizilmis kutu
             bu kareye tasinmis), denetimN (audit.py'nin N. turu)
    v1_box   v1_labels.csv'deki sirasi, v1'de yoksa bos
    edge     sam (kenari SAM buldu), cizim (cizildigi gibi), goz (kontrolde
             gozle duzeltildi)

SAM yanilabiliyor. Bir levhanin kutusu yanindaki pencereye kaydi, birkaci
levhayla birlikte direkteki ek plakayi da aldi. O yuzden betikten sonra
`audit.py show` ile tablolara bakmak gerekiyor. Ilk turda oyle yapildi ve 79
kutu gozle duzeltildi.

Kullanim:
    python scripts/tighten_boxes.py --weights mobile_sam.pt
"""

from __future__ import annotations

import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # bos deger Windows'ta yok sayiliyor

import numpy as np  # noqa: E402

from metrics import (FRAMES, ROOT, iou_matrix, neutral_classes, read_csv, read_labels,  # noqa: E402
                     write_csv, write_label)

SOURCES = ROOT / "data" / "sources.csv"
HEADER = ("frame", "box", "x1", "y1", "x2", "y2", "source", "v1_box", "edge")
#: Tablodaki satir ile etiket dosyasindaki kutu bu kadar yakinsa ayni kutudur.
SAME = 2e-5

#: SAM'a verilen parca, kutunun uzun kenarinin bu kati. Cevre gorunmezse kenar secilemiyor.
CONTEXT = 4.0
#: Elle cizilen kutu bir de bu oranda genisletilip soruluyor (levha disari tasmis olabilir).
PROMPTS = (1.0, 1.2)
#: Yeni kutu eskisiyle bu kadar ortusuyorsa ayni nesnedir.
MIN_OVERLAP = 0.3
#: Ortusmuyorsa bile buyuk kismi elle cizilenin icindeyse yine odur: kutu genis cizilmis.
#: Alan sinirlari, levhanin uzerindeki bir harfi ya da arkasindaki duvari secmesini engelliyor.
MIN_INSIDE = 0.6
AREA = (0.12, 3.0)
#: Levhanin bicimi, maskenin kendi kutusunu ne kadar doldurdugundan okunuyor:
#: daire pi/4 = 0.785, sekizgen 0.83, kare 1, ucgen 0.5. Bundan azi parca parca maskedir.
MIN_FILL = 0.42
#: Kisa kenarin uzun kenara orani. Yola yan duran yuvarlak levha ince bir elips
#: goruluyor, o yuzden dusuk. Yalniz direk gibi cizgileri eliyor.
MIN_ASPECT = 0.2

SIDE = 1024


def load(weights: str, threads: int):
    import torch
    from ultralytics.models.sam import Predictor, SAM2Predictor

    torch.set_num_threads(threads)
    kind = SAM2Predictor if "sam2" in Path(weights).name else Predictor
    return kind(overrides=dict(conf=0.0, task="segment", mode="predict", imgsz=SIDE,
                               model=weights, device="cpu", save=False, verbose=False))


def surround(image: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Kutunun cevresini kare bir parca olarak keser, kadraj disini kenar pikseliyle doldurur."""
    import cv2

    side = int(max(CONTEXT * (box[2:] - box[:2]).max(), 96))
    left, top = np.round((box[:2] + box[2:]) / 2 - side / 2).astype(int)
    height, width = image.shape[:2]
    x = np.clip(np.arange(left, left + side), 0, width - 1)
    y = np.clip(np.arange(top, top + side), 0, height - 1)
    patch = cv2.resize(image[y[:, None], x[None]], (SIDE, SIDE), interpolation=cv2.INTER_CUBIC)
    return patch, np.array([left, top]), SIDE / side


def outline(mask: np.ndarray) -> tuple[np.ndarray, float] | None:
    """En buyuk parcanin kutusu ve o kutuyu ne kadar doldurdugu."""
    import cv2

    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count < 2:
        return None
    x, y, w, h, area = stats[1 + int(stats[1:, 4].argmax())]
    return np.array([x, y, x + w, y + h], float) * SIDE / mask.shape[1], area / (w * h)


def judge(drawn: np.ndarray, new: np.ndarray, fill: float) -> str:
    """Yeni kutu kabul edilir mi? Edilmiyorsa sebebi. Kutular piksel."""
    size = new[2:] - new[:2]
    shared = np.clip(np.minimum(new[2:], drawn[2:]) - np.maximum(new[:2], drawn[:2]), 0, None).prod()
    ratio = size.prod() / (drawn[2:] - drawn[:2]).prod()
    wide = shared >= MIN_INSIDE * size.prod() and ratio >= AREA[0]
    if not (wide or iou_matrix(drawn[None], new[None])[0, 0] >= MIN_OVERLAP) or ratio > AREA[1]:
        return "baska_nesne"
    if fill < MIN_FILL:
        return "parcali"
    if size.min() / size.max() < MIN_ASPECT:
        return "ince_uzun"
    return "kabul"


def tighten(model, image: np.ndarray, drawn: np.ndarray) -> tuple[np.ndarray, str]:
    """0-1 araliginda bir kutu icin (yeni kutu, hukum). Kabul edilmediyse kutu aynen doner."""
    scale = np.array([image.shape[1], image.shape[0]] * 2)
    patch, corner, zoom = surround(image, drawn * scale)
    model.set_image(patch)
    best = (drawn, 0.0, "maske_yok")
    for grow in PROMPTS:
        box = drawn * scale
        middle, half = (box[:2] + box[2:]) / 2, (box[2:] - box[:2]) / 2 * grow
        prompt = (np.concatenate([middle - half, middle + half]) - np.tile(corner, 2)) * zoom
        found = model(bboxes=[prompt.tolist()])[0]
        if found.masks is None or not len(found.masks):
            continue
        i = int(found.boxes.conf.argmax())
        shape = outline(found.masks.data[i].cpu().numpy())
        if shape is None:
            continue
        new = (shape[0] / zoom + np.tile(corner, 2)) / scale
        verdict, sure = judge(box, new * scale, shape[1]), float(found.boxes.conf[i])
        # Kabul edilen kabul edilmeyene, emin olan emin olmayana tercih edilir.
        if (verdict == "kabul", sure) > (best[2] == "kabul", best[1]):
            best = (new, sure, verdict)
    return (np.clip(best[0], 0, 1), "kabul") if best[2] == "kabul" else (drawn, best[2])


def origin_of(frame: str, box: np.ndarray, judged: dict[str, list]) -> str:
    """Tabloda olmayan kutu nereden geldi: denetimden mi, etiketleme aracindan mi?"""
    for number, asked in judged.get(frame, []):
        if np.abs(asked - box).max() < SAME:
            return f"denetim{number}"
    return "elle"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--weights", default="mobile_sam.pt", help="SAM ya da SAM 2 agirligi")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args(argv)

    corners = lambda r: np.array([float(r[c]) for c in ("x1", "y1", "x2", "y2")])  # noqa: E731
    labels, known, judged = read_labels(), defaultdict(list), defaultdict(list)
    for r in read_csv(SOURCES):
        known[r["frame"]].append((corners(r), r))
    for r in read_csv(ROOT / "data" / "audit.csv"):
        judged[r["frame"]].append((int(r["round"]), corners(r)))

    rows, todo = {}, []
    for frame, boxes in labels.items():
        for k, (_, *box) in enumerate(boxes):
            same = [r for old, r in known[frame] if np.abs(old - box).max() < SAME]
            if same:
                rows[frame, k] = (same[0]["source"], same[0]["v1_box"], same[0]["edge"])
            else:
                todo.append((frame, k))
    print(f"{len(rows)} kutu tabloda, {len(todo)} yeni kutu")

    import cv2

    model, verdicts, changed = None, Counter(), set()
    for frame, k in todo:
        kind, *box = labels[frame][k]
        origin = origin_of(frame, np.array(box), judged)
        if kind in neutral_classes():               # puanlanmiyor, kenari onemli degil
            rows[frame, k] = (origin, "", "cizim")
            verdicts["puanlanmayan"] += 1
            continue
        model = model or load(args.weights, args.threads)
        image = cv2.imdecode(np.fromfile(str(ROOT / "data" / "frames_native" / f"{frame}.jpg"),
                                         np.uint8), cv2.IMREAD_COLOR)
        new, verdict = tighten(model, image, np.array(box))
        verdicts[verdict] += 1
        rows[frame, k] = (origin, "", "sam" if verdict == "kabul" else "cizim")
        if verdict == "kabul":
            labels[frame][k] = (kind, *new.tolist())
            changed.add(frame)
        else:
            print(f"  {frame} kutu {k}: {verdict}, cizildigi gibi kaldi")
    for frame in changed:
        write_label(FRAMES / f"{frame}.txt", labels[frame])
    labels = read_labels()                          # dosyadaki yuvarlanmis hali
    write_csv(SOURCES, HEADER, [(f, k, *(f"{v:.6f}" for v in labels[f][k][1:]), *rows[f, k])
                                for f, k in sorted(rows)])
    if verdicts:
        print(", ".join(f"{k}: {n}" for k, n in verdicts.most_common()))
    print(f"{len(rows)} satir -> {SOURCES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
