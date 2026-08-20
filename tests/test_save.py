r"""Etiket yazma semantigi testi.

Bos bir .txt "bu kare incelendi, isaret yok" demek ve egitimde NEGATIF ORNEK
olarak kullaniliyor. Bu yuzden bos dosyanin ne zaman yazildigi veri kalitesi
meselesi, konfor meselesi degil.

Onceki surumde _step() her gecişte save() cagiriyordu ve save() kutu yoksa
kosulsuz bos dosya yaziyordu. Sonuc: `n` ile hizlica sayfalanan bir kare, hic
bakilmadigi halde "isaretsiz" diye kayda geciyordu. Icinde levha varsa bu bir
YANLIS NEGATIF - model o levhayi gormemeyi ogrenir. 278 karenin 145'i bos
isaretli ve hangilerinin gercekten incelendigi geriye donuk ayirt edilemiyor.

Calistirmak icin:

    .venv\Scripts\python.exe tests\test_save.py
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
sys.argv = ["label.py"]

import label  # noqa: E402

CLASSES = ["dur", "yol_ver", "viraj"]


def build(tmp: Path, count: int = 3) -> label.Labeller:
    images = []
    for i in range(count):
        path = tmp / f"kare_{i:05d}.jpg"
        cv2.imwrite(str(path), np.full((240, 320, 3), 40, dtype=np.uint8))
        images.append(path)
    return label.Labeller(images, CLASSES)


def main() -> int:
    failures: list[str] = []

    with temp_dir() as tmp:
        tool = build(tmp)

        # 1) Sadece sayfalamak kareyi negatife cevirmemeli.
        tool.handle_key(ord("n"))
        if tool.images[0].with_suffix(".txt").exists():
            failures.append(
                "sadece 'n' ile gecilen kare bos etiket aldi - yanlis negatif"
            )

        # 2) 'd' ise acikca negatif isaretlemeli.
        tool.handle_key(ord("d"))
        marked = tool.images[1].with_suffix(".txt")
        if not marked.exists():
            failures.append("'d' bos etiket dosyasi yazmadi")
        elif marked.read_text(encoding="utf-8").strip():
            failures.append("'d' bos olmayan dosya yazdi")

        # 3) Kutu cizilmisse normal yazilmali.
        tool.boxes = [(10, 10, 40, 40, 2)]
        tool.save()
        written = tool.label_path.read_text(encoding="utf-8").strip()
        if not written.startswith("2 "):
            failures.append(f"kutu yanlis yazildi: {written!r}")

        # 4) Once incelenmis bir karenin kutulari silinirse negatife DONEBILMELI.
        #    Dosya zaten var; bu mesru bir duzeltme, kazara sayfalama degil.
        tool.boxes = []
        tool.save()
        if tool.label_path.read_text(encoding="utf-8").strip():
            failures.append("kutulari silinen kare negatife cevrilemedi")

        # 5) Yeniden yuklendiginde bayrak sifirlanmali, yoksa 'd' karari
        #    sonraki karelere sizar ve hepsini negatif yapar.
        tool.handle_key(ord("d"))
        tool._load()
        if tool.explicit_empty:
            failures.append("explicit_empty kare degisiminde sifirlanmadi")

    if failures:
        print("BASARISIZ")
        for f in failures:
            print("  -", f)
        return 1
    print("hepsi gecti - bos etiket yalnizca acik kararla yaziliyor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
