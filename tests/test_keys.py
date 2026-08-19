r"""Tus haritasi testi.

Tus haritasi uc kez bozuldu ve ucu de ancak elle denenince fark edildi:

1. Sinif harfleri komut tuslariyla carpisti - 'd' hem sinif hem "isaret yok",
   'n' hem sinif hem "sonraki kare". Yonlendirme tabelasi secmeye calisan her
   tus basisi kareyi atladi ve 25 sinifin 15'i erisilemez kaldi.
2. Yerine konan [ ve ] Turkce klavyede AltGr gerektiriyor; pratikte basilamadi.
3. Ok tuslarinda char bos kaliyor ve Python'da bos dize her dizenin alt
   dizesi: `"" in "+="` True donuyordu, yani ok tuslari zoom dalina dusup
   hic kaydirma yapmiyordu.

Ucuncusunu bu test yakaladi. Calistirmak icin:

    .venv\Scripts\python.exe tests\test_keys.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.argv = ["label.py"]

import label  # noqa: E402

#: Windows waitKeyEx ok tusu kodlari: (kod, eksen, yon)
ARROWS = [(2555904, 0, +1), (2424832, 0, -1), (2621440, 1, +1), (2490368, 1, -1)]


def build() -> label.Labeller:
    images = sorted((ROOT / "data" / "frames").glob("*.jpg"))
    if not images:
        raise SystemExit("Kare bulunamadi - once extract_frames.py calistirin.")
    classes = label.load_classes(ROOT / "data" / "classes.txt")
    return label.Labeller(images, classes)


def main() -> int:
    tool = build()
    total = len(tool.classes)
    failures: list[str] = []

    # Butun siniflara ulasilabilmeli - ilk iki hata tam buradaydi.
    tool.class_id = 0
    reached = {0}
    for _ in range(total * 2):
        tool.handle_key(ord("s"))
        reached.add(tool.class_id)
    if len(reached) != total:
        failures.append(f"s ile {len(reached)}/{total} sinifa ulasildi")

    tool.class_id = 0
    tool.handle_key(ord("w"))
    if tool.class_id != total - 1:
        failures.append("w listenin basinda sarmalamadi")

    for digit in range(min(10, total)):
        tool.handle_key(ord(str(digit)))
        if tool.class_id != digit:
            failures.append(f"rakam {digit} -> {tool.class_id}")

    # Komut tuslari sinif secimine dokunmamali.
    for command in "npdz+-":
        tool.index = 0
        tool._load()
        tool.class_id = 14
        tool.handle_key(ord(command))
        if tool.class_id != 14:
            failures.append(f"komut '{command}' sinifi degistirdi")

    # Ok tuslari kaydirmali - ucuncu hata.
    tool.zoom = 3.0
    for code, axis, sign in ARROWS:
        tool.offset = [500, 400]
        expected = tool.offset[axis] + sign * label.PAN_STEP
        tool.handle_key(code)
        if tool.offset[axis] != expected:
            failures.append(f"ok tusu {code} kaydirmadi")

    tool.zoom = 1.0
    tool.handle_key(ord("+"))
    if tool.zoom <= 1.0:
        failures.append("+ yakinlastirmadi")

    if tool.handle_key(ord("q")) is not True:
        failures.append("q dongunun bitmesini istemedi")

    if failures:
        print("BASARISIZ")
        for line in failures:
            print("  -", line)
        return 1
    print(f"hepsi gecti - {total} sinif, w/s ile hepsine ulasiliyor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
