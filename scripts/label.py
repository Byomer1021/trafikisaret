"""Trafik isareti etiketleme araci (Asama 1).

Hazir araclar (labelImg, Label Studio) bu makinede kurulamadi: pip derleme
yalitimi %TEMP% altina yazamiyor - ayni WinError 5 ilk projede editable
kurulumu da kirmisti.

Ama asil gerekce ortam degil **is**: bu kayitlarda isaretler 20-60 piksel
geliyor ve yakinlastirmasi olmayan bir araçla dogru kutu cizmek hem yavas hem
hatali olurdu. Yakinlastirma bu veri seti icin gereklilik, konfor degil.

Etiketler YOLO formatinda, goruntunun yanina .txt olarak yazilir:

    <sinif_no> <merkez_x> <merkez_y> <genislik> <yukseklik>    (0-1 normalize)

BOS bir .txt dosyasi "bu kare islendi, isaret yok" demektir ve hic dosya
olmamasindan farklidir. Negatif ornekler egitim icin degerli: modelin ticari
tabelayi trafik isaretinden ayirmasi tam da bu karelerden ogrenilecek.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

#: Dogrudan tusla secilebilen sinif sayisi. YALNIZCA RAKAMLAR.
#: Ilk surumde harfler de sinif tusuydu ve komutlarla CAKISIYORDU: 13. sinif
#: 'd' (isaret yok, ilerle), 23. sinif 'n' (sonraki kare). Yonlendirme
#: tabelasi secmeye calisan her tus basisi kareyi atliyordu ve bu, ilk
#: etiketleme oturumunda 10 ustu hicbir sinifin kullanilamamasina yol acti.
#: Sinif tuslari ile komut tuslari artik ayri uzaylarda.
KEYS = "0123456789"

WINDOW = "etiketleme"

#: Bu kenar uzunlugunun altindaki kutular kabul edilmez. Okunamayacak kadar
#: kucuk bir isaret siniflandirilamaz ve egitimi bozar.
MIN_BOX_PX = 12

#: Ok tuslariyla bir adimda kaydirilan piksel.
PAN_STEP = 120

#: Goruntunun ekranda kaplayacagi genislik.
VIEW_WIDTH = 1280


class Labeller:
    """Kare kare gezinip kutu ciziliyor; her gecişte etiket diske yaziliyor."""

    def __init__(self, images: list[Path], classes: list[str], start: int = 0) -> None:
        self.images = images
        self.classes = classes
        self.index = max(0, min(start, len(images) - 1))
        self.class_id = 0
        self.zoom = 1.0
        self.offset = [0, 0]
        self.boxes: list[tuple[int, int, int, int, int]] = []
        self.drag_start: tuple[int, int] | None = None
        self.cursor = (0, 0)
        self.frame: np.ndarray | None = None
        self.view_scale = 1.0
        self._load()

    # ---------- dosya ----------

    @property
    def label_path(self) -> Path:
        return self.images[self.index].with_suffix(".txt")

    def _load(self) -> None:
        """Kareyi ve varsa onceki etiketlerini yukler."""
        self.frame = cv2.imread(str(self.images[self.index]))
        self.boxes = []
        self.zoom, self.offset = 1.0, [0, 0]

        path = self.label_path
        if not path.exists() or self.frame is None:
            return

        height, width = self.frame.shape[:2]
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:])
            self.boxes.append((
                int((cx - bw / 2) * width),
                int((cy - bh / 2) * height),
                int(bw * width),
                int(bh * height),
                class_id,
            ))

    def save(self) -> None:
        if self.frame is None:
            return
        height, width = self.frame.shape[:2]
        lines = [
            f"{cid} {(x + bw / 2) / width:.6f} {(y + bh / 2) / height:.6f} "
            f"{bw / width:.6f} {bh / height:.6f}"
            for x, y, bw, bh, cid in self.boxes
        ]
        text = "\n".join(lines)
        self.label_path.write_text(text + "\n" if text else "", encoding="utf-8")

    # ---------- goruntu ----------

    def _visible(self) -> tuple[np.ndarray, float, tuple[int, int]]:
        """Ekranda gosterilecek kesiti, olcegini ve kaydirmasini dondurur."""
        height, width = self.frame.shape[:2]
        crop_w, crop_h = int(width / self.zoom), int(height / self.zoom)

        ox = max(0, min(self.offset[0], width - crop_w))
        oy = max(0, min(self.offset[1], height - crop_h))
        self.offset = [ox, oy]

        crop = self.frame[oy:oy + crop_h, ox:ox + crop_w]
        scale = VIEW_WIDTH / crop.shape[1]
        view = cv2.resize(
            crop, (VIEW_WIDTH, int(crop.shape[0] * scale)), interpolation=cv2.INTER_LINEAR
        )
        return view, scale, (ox, oy)

    def render(self) -> np.ndarray:
        view, scale, (ox, oy) = self._visible()
        self.view_scale = scale

        for x, y, bw, bh, cid in self.boxes:
            p1 = (int((x - ox) * scale), int((y - oy) * scale))
            p2 = (int((x + bw - ox) * scale), int((y + bh - oy) * scale))
            cv2.rectangle(view, p1, p2, (60, 220, 60), 2)
            label = self.classes[cid] if cid < len(self.classes) else str(cid)
            cv2.putText(
                view, label[:18], (p1[0], max(12, p1[1] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 220, 60), 1, cv2.LINE_AA,
            )

        if self.drag_start:
            cv2.rectangle(view, self.drag_start, self.cursor, (0, 200, 255), 2)

        panel = self._class_panel(view.shape[0])
        view = np.hstack([view, panel])
        return np.vstack([view, self._status_bar(view.shape[1])])

    def _class_panel(self, height: int) -> np.ndarray:
        """Sinif listesi kenar paneli.

        Terminal ciktisi kayboluyor ve 10 ustu siniflar artik dogrudan tusla
        secilemiyor; hangi siniflar oldugunu ve nerede oldugunu ekranda gormek
        sart.
        """
        panel = np.full((height, 250, 3), 24, np.uint8)
        row = 22
        for i, name in enumerate(self.classes):
            if row > height - 8:
                break
            selected = i == self.class_id
            key = KEYS[i] if i < len(KEYS) else " "
            color = (60, 220, 60) if selected else (150, 150, 155)
            if selected:
                cv2.rectangle(panel, (2, row - 13), (248, row + 5), (40, 70, 40), -1)
            cv2.putText(panel, f"{key} {name}"[:30], (8, row),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
            row += 19
        return panel

    def _status_bar(self, width: int) -> np.ndarray:
        done = sum(1 for p in self.images if p.with_suffix(".txt").exists())
        key = KEYS[self.class_id] if self.class_id < len(KEYS) else "[ ]"
        bar = np.zeros((72, width, 3), np.uint8)

        cv2.putText(
            bar, f"[{key}] {self.classes[self.class_id]}", (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 220, 60), 2, cv2.LINE_AA,
        )
        cv2.putText(
            bar,
            f"kare {self.index + 1}/{len(self.images)}   islenen {done}   "
            f"kutu {len(self.boxes)}   zoom {self.zoom:.1f}x   "
            f"{self.images[self.index].name}",
            (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
        )
        cv2.putText(
            bar,
            "0-9 sinif   w/s sinif gez   z geri al   n/p kare   d isaret yok   "
            "+/- zoom   oklar kaydir   q cik",
            (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (135, 135, 145), 1, cv2.LINE_AA,
        )
        return bar

    # ---------- fare ----------

    def on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        # Kenar paneli goruntunun disi; orada cizilen kutu kare sinirlarinin
        # disina dusen koordinat uretirdi.
        if x > VIEW_WIDTH:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            self.cursor = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start:
            x0, y0 = self.drag_start
            self.drag_start = None
            ox, oy = self.offset
            bx = int(min(x0, x) / self.view_scale) + ox
            by = int(min(y0, y) / self.view_scale) + oy
            bw = int(abs(x - x0) / self.view_scale)
            bh = int(abs(y - y0) / self.view_scale)
            if bw >= MIN_BOX_PX and bh >= MIN_BOX_PX:
                self.boxes.append((bx, by, bw, bh, self.class_id))

    # ---------- dongu ----------

    def _step(self, delta: int) -> None:
        self.save()
        self.index = max(0, min(self.index + delta, len(self.images) - 1))
        self._load()

    def run(self) -> None:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.on_mouse)

        while True:
            cv2.imshow(WINDOW, self.render())
            # waitKeyEx: ok tuslari & 0xFF ile ezilince ayirt edilemiyordu.
            key = cv2.waitKeyEx(20)
            if key in (-1, 255):
                continue
            if self.handle_key(key):
                break

        cv2.destroyAllWindows()
        self.report()


    def handle_key(self, key: int) -> bool:
        """Tek tus islemi. True donerse dongu biter.

        Ayri metot: tus haritasi iki kez bozuldu (once sinif harfleri
        komutlarla carpisti, sonra [ ve ] Turkce klavyede basilamadi),
        ve ikisi de ancak elle denenince fark edildi. Burada GUI
        acmadan test edilebiliyor.
        """
        # Ok tuslari icin char bos kalir; asagidaki `char and ...`
        # korumalari olmadan bos dize her dizeye ait sayilir.
        char = chr(key) if 32 <= key < 127 else ""

        if char == "q":
            self.save()
            return True
        elif char == "n":
            self._step(1)
        elif char == "p":
            self._step(-1)
        elif char == "d":
            # Bu karede isaret yok: bos etiket dosyasi negatif ornek demek.
            self.boxes = []
            self._step(1)
        elif char == "z" and self.boxes:
            self.boxes.pop()
        elif char and char in "+=":
            self.zoom = min(6.0, self.zoom * 1.5)
        elif char and char in "-_":
            self.zoom = max(1.0, self.zoom / 1.5)
        elif char.isdigit() and int(char) < len(self.classes):
            self.class_id = KEYS.index(char)
        elif char and char in "w[":
            # Turkce klavyede [ ve ] AltGr gerektiriyor ve pratikte
            # basilamiyor; duz harfler her duzende calisiyor.
            self.class_id = (self.class_id - 1) % len(self.classes)
        elif char and char in "s]":
            self.class_id = (self.class_id + 1) % len(self.classes)
        elif key in (81, 2, 2424832):
            self.offset[0] -= PAN_STEP
        elif key in (83, 3, 2555904):
            self.offset[0] += PAN_STEP
        elif key in (82, 0, 2490368):
            self.offset[1] -= PAN_STEP
        elif key in (84, 1, 2621440):
            self.offset[1] += PAN_STEP

        return False

    def report(self) -> None:
        labelled = [p.with_suffix(".txt") for p in self.images if p.with_suffix(".txt").exists()]
        boxes = 0
        empty = 0
        for path in labelled:
            lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            boxes += len(lines)
            empty += not lines
        print(f"\n{len(labelled)}/{len(self.images)} kare islendi")
        print(f"{boxes} kutu, {empty} kare isaretsiz (negatif ornek)")


def load_classes(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--frames", type=Path, default=Path("data/frames"))
    parser.add_argument("--classes", type=Path, default=Path("data/classes.txt"))
    parser.add_argument("--start", type=int, default=0, help="Kacinci kareden basla")
    parser.add_argument(
        "--only-empty", action="store_true",
        help="Yalnizca isaretsiz isaretlenmis kareleri gez - gozden gecirme icin",
    )
    args = parser.parse_args(argv)

    images = sorted(args.frames.glob("*.jpg"))
    if args.only_empty:
        images = [
            p for p in images
            if p.with_suffix(".txt").exists()
            and not p.with_suffix(".txt").read_text(encoding="utf-8").strip()
        ]
    if not images:
        raise SystemExit(f"Kare bulunamadi: {args.frames}")

    classes = load_classes(args.classes)
    print(f"{len(images)} kare, {len(classes)} sinif\n")
    print("  sol tik + surukle : kutu ciz")
    print("  0-9 / a-p         : sinif sec")
    print("  z                 : son kutuyu geri al")
    print("  + / -             : yakinlastir / uzaklastir")
    print("  ok tuslari        : kaydir")
    print("  n / p             : sonraki / onceki kare")
    print("  d                 : bu karede isaret yok, ilerle")
    print("  q                 : kaydet ve cik\n")
    for i, name in enumerate(classes):
        if i < len(KEYS):
            print(f"  [{KEYS[i]}] {name}")
    print()

    Labeller(images, classes, args.start).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
