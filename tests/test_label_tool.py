"""Etiketleme araci: tuslar, kayit ve model onerileri.

Uc grup da gercek bir hatadan dogdu.

Tuslar: sinif harfleri komut tuslariyla carpismis, 25 sinifin 15'i secilemez
olmustu. Yerine konan [ ve ] Turkce klavyede AltGr istiyordu. Ok tuslarinda da
char bos geliyor ve Python'da `"" in "+="` dogru oldugu icin zoom calisiyordu.

Kayit: bos .txt "bu kareye bakildi, levha yok" demek ve egitimde negatif ornek.
Arac `n` ile hizlica gecilen kareyi de bos kaydediyordu.

Oneri: modelin onerisi insan onayindan gecmeden etikete donerse, model bir sonraki
turda kendi ciktisiyla egitilir. Olcum bunu gostermez, cunku ayni korluk hem
tahminde hem "gercekte" bulunur.
"""

import cv2
import label
import numpy as np
import pytest
from metrics import read_classes

CLASSES = ["dur", "yol_ver", "viraj"]
#: Windows waitKeyEx ok tusu kodlari: (kod, eksen, yon)
ARROWS = [(2555904, 0, +1), (2424832, 0, -1), (2621440, 1, +1), (2490368, 1, -1)]
#: preannotate.py bicimi: cx cy w h skor. Sinif alani yok.
SUGGESTIONS = ("0.500000 0.500000 0.100000 0.100000 0.9100\n"
               "0.250000 0.300000 0.080000 0.060000 0.4200\n")


@pytest.fixture
def images(tmp_path):
    out = []
    for i in range(3):
        path = tmp_path / f"kare_{i:05d}.jpg"
        cv2.imwrite(str(path), np.full((240, 320, 3), 40, dtype=np.uint8))
        out.append(path)
    return out


def press(tool, keys: str) -> None:
    for key in keys:
        tool.handle_key(ord(key))


# ---------------------------------------------------------------- tuslar

def test_secili_sinif_panelde_hep_gorunuyor(images):
    classes = read_classes()
    tool = label.Labeller(images, classes)
    for height in (240, 720):
        for tool.class_id in range(len(classes)):
            assert (tool._class_panel(height) == (40, 70, 40)).all(2).any()


def test_butun_siniflara_ulasiliyor(images):
    classes = read_classes()
    tool = label.Labeller(images, classes)
    tool.class_id, reached = 0, {0}
    for _ in range(len(classes)):
        press(tool, "s")
        reached.add(tool.class_id)
    assert reached == set(range(len(classes)))
    tool.class_id = 0
    press(tool, "w")
    assert tool.class_id == len(classes) - 1
    for digit in range(10):
        press(tool, str(digit))
        assert tool.class_id == digit


@pytest.mark.parametrize("command", "npdz+-")
def test_komut_tusu_sinifi_degistirmiyor(images, command):
    tool = label.Labeller(images, read_classes())
    tool.class_id = 14
    press(tool, command)
    assert tool.class_id == 14


@pytest.mark.parametrize("code, axis, sign", ARROWS)
def test_ok_tusu_kaydiriyor(images, code, axis, sign):
    tool = label.Labeller(images, CLASSES)
    tool.zoom, tool.offset = 3.0, [500, 400]
    before = tool.offset[axis]
    tool.handle_key(code)
    assert tool.offset[axis] == before + sign * label.PAN_STEP


def test_zoom_ve_cikis(images):
    tool = label.Labeller(images, CLASSES)
    tool.zoom = 1.0
    press(tool, "+")
    assert tool.zoom > 1.0
    assert tool.handle_key(ord("q")) is True


# ---------------------------------------------------------------- kayit

def test_sayfalamak_negatif_yazmaz(images):
    tool = label.Labeller(images, CLASSES)
    press(tool, "n")
    assert not images[0].with_suffix(".txt").exists()


def test_levha_yok_karari_bos_dosya_yazar(images):
    tool = label.Labeller(images, CLASSES)
    press(tool, "d")
    assert images[0].with_suffix(".txt").read_text(encoding="utf-8").strip() == ""


def test_kutular_yaziliyor_ve_silinince_negatife_donuyor(images):
    tool = label.Labeller(images, CLASSES)
    tool.boxes = [(10, 10, 40, 40, 2)]
    tool.save()
    assert tool.label_path.read_text(encoding="utf-8").startswith("2 ")
    tool.boxes = []
    tool.save()
    assert tool.label_path.read_text(encoding="utf-8").strip() == ""


def test_levha_yok_karari_sonraki_kareye_sizmiyor(images):
    tool = label.Labeller(images, CLASSES)
    press(tool, "d")
    tool._load()
    assert not tool.explicit_empty


# ---------------------------------------------------------------- oneriler

@pytest.fixture
def suggested(images, tmp_path):
    folder = tmp_path / "oneri"
    folder.mkdir()
    for i in range(2):
        (folder / f"kare_{i:05d}.txt").write_text(SUGGESTIONS, encoding="utf-8")
    return label.Labeller(images, CLASSES, suggest_dir=folder)


def test_oneri_kutu_degildir_ve_onaysiz_yazilmaz(suggested, images):
    assert [round(s[4], 2) for s in suggested.suggestions] == [0.91, 0.42]
    assert not suggested.boxes
    press(suggested, "n")
    assert not images[0].with_suffix(".txt").exists()


def test_kabul_edilen_oneri_insanin_sectigi_sinifi_alir(suggested, images):
    suggested.class_id = 2
    press(suggested, "a")
    assert [b[4] for b in suggested.boxes] == [2]
    press(suggested, "r")                             # ikinci oneri reddedildi
    assert not suggested.suggestions
    suggested.save()
    written = images[0].with_suffix(".txt").read_text(encoding="utf-8").split()
    assert written[0] == "2" and len(written) == 5


def test_oneriler_kareye_ait(suggested):
    press(suggested, "a")
    suggested._load()
    assert len(suggested.suggestions) == 2
    suggested.index = 2
    suggested._load()
    assert not suggested.suggestions


def test_oneri_klasoru_yoksa_arac_eskisi_gibi(images):
    tool = label.Labeller(images, CLASSES)
    press(tool, "art")
    assert not tool.boxes
