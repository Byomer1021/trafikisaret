"""Kareden cevaba giden yolun modelsiz parcalari: kirpma, cizim, dosya yazma."""

import numpy as np
import pytest
from detect_signs import Sign, decide, draw, read_image, write_image
from metrics import read_classes
from train_classifier import KEEP, MIRROR, SIDE, center, cut, distort


def test_cizim_kareyi_degistirmiyor():
    """v1 kirpmayi uzerine cizilmis kareden aliyordu: ikinci levha birincinin yazisini goruyordu."""
    frame = np.full((1080, 1920, 3), 90, np.uint8)
    out = draw(frame, [Sign((.5, .5, .52, .54), .9, "dur", .98)])
    assert (frame == 90).all() and (out != frame).any()


def test_ust_uste_levhalarin_yazisi_cakismiyor():
    frame = np.full((1080, 1920, 3), 90, np.uint8)
    boxes = [(.5, .50, .52, .54), (.5, .505, .52, .545)]
    both = draw(frame, [Sign(b, .9, "dur", .98) for b in boxes])
    dark = lambda image: int((image == 18).all(2).sum())  # noqa: E731
    one = dark(draw(frame, [Sign(boxes[0], .9, "dur", .98)]))
    assert dark(both) > 1.8 * one


def test_kenardaki_levhanin_yazisi_karede_kaliyor():
    frame = np.full((1080, 1920, 3), 90, np.uint8)
    out = draw(frame, [Sign((.985, .001, .999, .03), .9, "yaya_gecidi_uyari", .98)])
    assert (out[:, -200:] == 18).all(2).any()


def test_ikinci_model_levha_saymadigi_kutuyu_dusuruyor():
    box = (.5, .5, .52, .54)
    # Cikislar: dur, yol_ver, `?`, burada levha yok.
    answers = np.array([[.90, .02, .03, .05], [.04, .01, .05, .90], [.05, .05, .80, .10], [.30, .20, .05, .45]])
    signs = decide([(box, .8)] * 4, answers, ["dur", "yol_ver"], .5)
    assert [s.name for s in signs] == ["dur", None]
    assert signs[0].score == pytest.approx(.8 * .95) and signs[0].chance == pytest.approx(.90 / .95)


def test_kirpma_kutunun_ortasindan():
    image = np.zeros((1440, 2560, 3), np.uint8)
    image[700:740, 1000:1040] = 255
    patch = center(cut(image, np.array([1000 / 2560, 700 / 1440, 1040 / 2560, 740 / 1440]))[None])[0]
    assert patch.shape == (SIDE, SIDE, 3)
    ys, xs = np.nonzero(patch[..., 0] > 127)
    # %20 payli karede levha ortada ve kenarin 1 / 1.2'si kadar.
    assert abs(ys.mean() - (SIDE - 1) / 2) < 1 and abs(xs.mean() - (SIDE - 1) / 2) < 1
    assert np.ptp(xs) + 1 == pytest.approx(SIDE / 1.2, abs=2)


@pytest.mark.parametrize("box", [(0, 0, .01, .02), (.99, .98, 1, 1), (.4, .0, .6, 1.0)])
def test_kenardan_tasan_kirpma_da_tam_boy(box):
    image = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), np.uint8)
    assert cut(image, np.array(box, float)).shape == (KEEP, KEEP, 3)


def test_ayna_sozlugu_kendi_tersi():
    assert all(MIRROR[MIRROR[k]] == k for k in MIRROR)
    # Yazili, rakamli ya da tek yonlu levhanin aynasi gercekte yok.
    assert not {"dur", "hiz_siniri", "u_donusu_yasak", "kasis_paneli", "tek_yon"} & set(MIRROR)
    assert set(MIRROR) <= set(read_classes())


def test_bozma_boyutu_ve_turu_koruyor():
    pixels = np.random.default_rng(0).integers(0, 255, (5, KEEP, KEEP, 3), np.uint8)
    out = distort(pixels, np.random.default_rng(1))
    assert out.shape == (5, SIDE, SIDE, 3) and out.dtype == np.uint8


def test_turkce_yola_yaziyor(tmp_path):
    target = tmp_path / "çıktı" / "levha ğüş.png"
    image = np.random.default_rng(0).integers(0, 255, (20, 30, 3), np.uint8)
    write_image(target, image)
    assert (read_image(target) == image).all()
