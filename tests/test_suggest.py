r"""Model onerisi akisi testi.

On-isaretlemenin tek gercek riski su: modelin tahmini insan onayindan gecmeden
etiket dosyasina sizarsa, model bir sonraki turda kendi ciktisiyla egitilir.
O noktadan sonra ogrendigi sey veri degil kendi onyargisi olur ve olculen mAP
bunu GOSTERMEZ, cunku ayni hata hem tahminde hem "gercekte" bulunur. Metrik
yukselirken model kotulesir.

Bu yuzden onaylanmamis oneri diske yazilmamali, ve kabul edilen oneri her zaman
insanin sectigi sinifi almali - dedektor sinif bagimsiz, sinif bilgisi
tasimiyor.

Calistirmak icin:

    .venv\Scripts\python.exe tests\test_suggest.py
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

#: preannotate.py formati: <cx> <cy> <w> <h> <skor> - sinif alani YOK.
SUGGESTIONS = "0.500000 0.500000 0.100000 0.100000 0.9100\n" \
              "0.250000 0.300000 0.080000 0.060000 0.4200\n"


def build(tmp: Path):
    frames, sugg = tmp / "frames", tmp / "sugg"
    frames.mkdir()
    sugg.mkdir()
    images = []
    for i in range(3):
        path = frames / f"kare_{i:05d}.jpg"
        cv2.imwrite(str(path), np.full((240, 320, 3), 40, dtype=np.uint8))
        images.append(path)
    (sugg / "kare_00000.txt").write_text(SUGGESTIONS, encoding="utf-8")
    (sugg / "kare_00001.txt").write_text(SUGGESTIONS, encoding="utf-8")
    return label.Labeller(images, CLASSES, suggest_dir=sugg), images


def main() -> int:
    failures: list[str] = []

    with temp_dir() as tmp:
        tool, images = build(tmp)

        # 1) Oneriler yuklenmeli ve skora gore siralanmali.
        if len(tool.suggestions) != 2:
            failures.append(f"oneri yuklenmedi: {len(tool.suggestions)}")
        elif tool.suggestions[0][4] < tool.suggestions[1][4]:
            failures.append("oneriler skora gore siralanmadi")

        # 2) Oneri gercek kutu sayilmamali.
        if tool.boxes:
            failures.append("oneri dogrudan kutu listesine girdi")

        # 3) Onaylanmadan gecilirse diske HICBIR SEY yazilmamali.
        tool.handle_key(ord("n"))
        if images[0].with_suffix(".txt").exists():
            failures.append("onaylanmamis oneri etiket dosyasi olarak yazildi")

        # 4) Kabul secili sinifi vermeli; oneride sinif bilgisi yok.
        tool.class_id = 2
        tool.handle_key(ord("a"))
        if len(tool.boxes) != 1:
            failures.append(f"'a' kutu eklemedi: {len(tool.boxes)}")
        elif tool.boxes[0][4] != 2:
            failures.append(f"kabul edilen kutu yanlis sinif aldi: {tool.boxes[0][4]}")
        if len(tool.suggestions) != 1:
            failures.append("kabul edilen oneri listeden dusmedi")

        # 5) Red diske dokunmadan oneriyi atmali.
        tool.handle_key(ord("r"))
        if tool.suggestions:
            failures.append("'r' oneriyi atmadi")

        # 6) Kabul edilen kutu normal etiket olarak yazilmali.
        tool.save()
        written = images[1].with_suffix(".txt").read_text(encoding="utf-8").strip()
        if not written.startswith("2 "):
            failures.append(f"kabul edilen kutu yazilmadi: {written!r}")
        if len(written.split()) != 5:
            failures.append(f"etiket satiri YOLO formatinda degil: {written!r}")

        # 7) Kare degisince oneriler yeniden yuklenmeli, oncekiler sizmamali.
        tool._load()
        if len(tool.suggestions) != 2:
            failures.append("kare yeniden yuklenince oneriler tazelenmedi")

        # 8) Onerisi olmayan karede liste bos olmali.
        tool.index = 2
        tool._load()
        if tool.suggestions:
            failures.append("onerisiz karede oneri gorundu")

        # 9) Oneri klasoru verilmediginde arac eskisi gibi calismali.
        plain = label.Labeller(images, CLASSES)
        plain.handle_key(ord("a"))
        plain.handle_key(ord("r"))
        plain.handle_key(ord("t"))
        if plain.boxes:
            failures.append("oneri kapaliyken a/r/t kutu uretti")

    if failures:
        print("BASARISIZ")
        for f in failures:
            print("  -", f)
        return 1
    print("hepsi gecti - oneri ancak insan onayiyla etikete donuyor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
