r"""Bolme butunlugu testi.

Bir kare ayni anda hem egitimde hem dogrulamada olamaz. Bu, veri setinin
tamamen dayandigi kural: model dogrulama karesini egitimde gorurse olculen sey
genelleme degil ezber olur ve skor yukselirken model kotulesir.

Kural bir kez ihlal edildi ve gurultusuzce oldu. split_dataset.py cikti
klasorlerine yaziyordu ama ONCE SILMIYORDU. Veri seti buyuyunce yeniden
bolundu, bir kare onceki bolmede val iken yenisinde train'e gecti - ve eski
kopyasi val klasorunde durdugu icin iki yerde birden bulundu. Sonuc: train ile
val 66 karede, train ile test 34 karede kesisti, ve o bolmeyle egitilen model
0.694 mAP50 bildirdi. Sayi anlamsizdi; hicbir hata mesaji cikmadi.

Bu test tam o senaryoyu kuruyor: once bir bolme yaz, sonra etiketleri
degistirip yeniden bolt, ve iki bolumun kesismedigini dogrula.

Calistirmak icin:

    .venv\Scripts\python.exe tests\test_split.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from tmpdir import temp_dir  # noqa: E402

import split_dataset  # noqa: E402

SPLITS = ("train", "val", "test")


def build_frames(folder: Path, moments: int, per_moment: int = 3) -> None:
    """Gercek veriyi taklit eder: her 'an'in etrafinda birkac kare.

    Zaman damgalari arasi 20 saniye, yani anlar ayri gruplara duser;
    an icindeki kareler 1 saniye arayla, yani ayni grupta kalir.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for m in range(moments):
        for k in range(per_moment):
            second = m * 20 + k
            stem = f"kaynak_{second:05d}"
            cv2.imwrite(str(folder / f"{stem}.jpg"),
                        np.full((120, 160, 3), 40, dtype=np.uint8))
            # Her karede iki kutu; sinif 0 ve 1 donusumlu.
            (folder / f"{stem}.txt").write_text(
                f"{m % 2} 0.5 0.5 0.2 0.2\n{(m + 1) % 2} 0.3 0.3 0.1 0.1\n",
                encoding="utf-8",
            )


def stems(out: Path, split: str) -> set[str]:
    folder = out / split / "images"
    return {p.stem for p in folder.glob("*.jpg")} if folder.is_dir() else set()


def run_split(frames: Path, out: Path, classes: Path) -> None:
    split_dataset.main([
        "--frames", str(frames), "--out", str(out), "--classes", str(classes),
        "--agnostic", "--seed", "0",
    ])


def check(out: Path, failures: list[str], etiket: str) -> None:
    parts = {s: stems(out, s) for s in SPLITS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        ortak = parts[a] & parts[b]
        if ortak:
            failures.append(
                f"{etiket}: {a} ile {b} {len(ortak)} karede kesisiyor "
                f"(ornek: {sorted(ortak)[0]})"
            )
    # Goruntusu olan her karenin etiketi de olmali, tersi de.
    for s in SPLITS:
        images = stems(out, s)
        labels = {p.stem for p in (out / s / "labels").glob("*.txt")} \
            if (out / s / "labels").is_dir() else set()
        if images != labels:
            failures.append(f"{etiket}: {s} icinde goruntu/etiket eslesmiyor "
                            f"({len(images)} - {len(labels)})")


def main() -> int:
    failures: list[str] = []

    with temp_dir() as tmp:
        frames, out = tmp / "frames", tmp / "dataset"
        classes = tmp / "classes.txt"
        classes.write_text("bir\niki\n", encoding="utf-8")

        # 1) Ilk bolme temiz olmali.
        build_frames(frames, moments=20)
        run_split(frames, out, classes)
        check(out, failures, "ilk bolme")
        ilk = {s: stems(out, s) for s in SPLITS}

        # 2) Veri buyuyor ve YENIDEN bolunuyor. Asil senaryo bu: kutu sayilari
        #    degistigi icin dagitim degisir ve bazi kareler bolum degistirir.
        build_frames(frames, moments=34)
        run_split(frames, out, classes)
        check(out, failures, "yeniden bolme")

        # 3) Gercekten bolum degistiren kare oldu mu? Olmadiysa test bu
        #    kusuru yakalayamaz ve yesil yanmasi yaniltici olur.
        sonra = {s: stems(out, s) for s in SPLITS}
        tasinan = sum(
            len(ilk[a] & sonra[b])
            for a in SPLITS for b in SPLITS if a != b
        )
        if not tasinan:
            failures.append(
                "hicbir kare bolum degistirmedi - test asil senaryoyu "
                "kurmuyor, kosullari degistir"
            )

        # 4) Eski bolmeden artakalan dosya kalmamali: toplam kare sayisi
        #    etiketli kare sayisina esit olmali.
        toplam = sum(len(sonra[s]) for s in SPLITS)
        etiketli = len(list(frames.glob("*.txt")))
        if toplam != etiketli:
            failures.append(
                f"yeniden bolmede {toplam} kare var ama {etiketli} etiketli "
                f"kare bekleniyordu - eski bolmeden artik kalmis"
            )

    if failures:
        print("BASARISIZ")
        for f in failures:
            print("  -", f)
        return 1
    print("hepsi gecti - yeniden bolmede bolumler kesismiyor, artik kalmiyor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
