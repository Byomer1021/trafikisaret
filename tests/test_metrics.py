"""Olcunun kendisi: cevabi elle hesaplanabilen kucuk durumlar."""

import numpy as np
import pytest
from evaluate import best_threshold, outer_thresholds, weighted_ap
from metrics import (Evaluation, average_precision, bootstrap_groups, iou_matrix, match, neutral_classes,
                     read_label, write_label)


def row(frame, x1, y1, x2, y2, score):
    return dict(zip(("frame", "x1", "y1", "x2", "y2", "score"), (frame, x1, y1, x2, y2, score)))


def test_ortusme():
    a = np.array([[0.0, 0.0, 2.0, 2.0]])
    b = np.array([[1.0, 0.0, 3.0, 2.0], [5.0, 5.0, 6.0, 6.0]])
    assert iou_matrix(a, b).tolist() == [[pytest.approx(1 / 3), 0.0]]


def test_ayni_levhaya_ikinci_kutu_yanlis_sayilir():
    truth = np.array([[0.0, 0.0, 1.0, 1.0]])
    boxes = np.array([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 0.9]])
    assert match(boxes, np.array([0.6, 0.9]), truth).tolist() == [-1, 0]


def test_ap_elle_hesaplanan_ornekle_ayni():
    # 4 gercek kutu, tahminler sirasiyla dogru, yanlis, dogru. Kesinlik, duyarlik 0.25'e
    # gelene kadar 1, oradan 0.50'ye kadar 2/3, sonrasi 0.
    hits, scores = np.array([True, False, True]), np.array([0.9, 0.8, 0.7])
    assert average_precision(hits, scores, 4) == pytest.approx(0.25 + 0.25 * 2 / 3, abs=0.012)
    # Kusursuz tahminde bile tavan 0.995. Ultralytics de boyle hesapliyor, sayilar onunla kiyaslanabilir.
    assert average_precision(np.ones(4, bool), np.arange(4.0), 4) == pytest.approx(0.995)
    assert average_precision(np.zeros(0, bool), np.zeros(0), 4) == 0.0


@pytest.fixture
def small():
    labels = {"a_1": [(0, .1, .1, .2, .2), (1, .5, .5, .6, .6)], "a_2": [(0, .3, .3, .4, .4)], "b_1": []}
    found = [row("a_1", .1, .1, .2, .2, .9), row("a_1", .7, .7, .8, .8, .8), row("a_2", .3, .3, .4, .4, .7),
             row("b_1", .1, .1, .2, .2, .6), row("a_1", .5, .5, .6, .6, .5)]
    return Evaluation(labels, found)


def test_esikteki_sayilar(small):
    at = small.at(0.65)
    assert (at["boxes"], at["found"], at["false"]) == (3, 2, 1)
    assert at["recall"] == pytest.approx(2 / 3) and at["precision"] == pytest.approx(2 / 3)
    assert small.at(0.1, {"b_1"})["false"] == 1
    assert small.found(0.8) == {("a_1", 0)}


def test_puanlanmayan_kutuya_ve_kucuk_levhaya_atilan_kutu_yanlis_sayilmaz():
    board = next(iter(neutral_classes()))
    tiny = (0, .1, .1, .1 + 9 / 1920, .1 + 9 / 1080)
    labels = {"a_1": [(0, .5, .5, .6, .6), (board, .2, .2, .4, .4), tiny]}
    found = [row("a_1", .5, .5, .6, .6, .9), row("a_1", .25, .25, .35, .35, .8),
             row("a_1", *tiny[1:], .7), row("a_1", .7, .7, .8, .8, .6)]
    at = Evaluation(labels, found).at(0.5)
    assert (at["boxes"], at["found"], at["false"]) == (1, 1, 1)
    at = Evaluation(labels, found, forgive=False).at(0.5)
    assert (at["boxes"], at["found"], at["false"]) == (1, 1, 3)
    at = Evaluation(labels, found, everything=True).at(0.5)         # v1'in olcusu
    assert (at["boxes"], at["found"], at["false"]) == (3, 2, 2)


def test_agirlikli_ap_bir_agirlikla_ayni_ve_kopyalamakla_esdeger(small):
    assert weighted_ap(small, small.frame, {"a_1": 1, "a_2": 1, "b_1": 1}) == pytest.approx(small.ap())
    # a_2'yi iki kez secmek, o karenin bir kopyasini veri setine koymakla ayni.
    labels = {"a_1": [(0, .1, .1, .2, .2), (1, .5, .5, .6, .6)], "a_2": [(0, .3, .3, .4, .4)],
              "a_3": [(0, .3, .3, .4, .4)], "b_1": []}
    rows = small.rows + [row("a_3", .3, .3, .4, .4, .7)]
    assert weighted_ap(small, small.frame, {"a_1": 1, "a_2": 2, "b_1": 1}) == pytest.approx(
        Evaluation(labels, rows).ap(), abs=0.01)


def test_esik_olculen_kattan_secilmiyor(small):
    fold = {"a_1": "0", "a_2": "1", "b_1": "1"}
    cut = outer_thresholds(small, fold)
    assert cut["0"] == best_threshold(small, {"a_2", "b_1"}) == 0.7
    assert cut["1"] == best_threshold(small, {"a_1"})


def test_gruplar_butun_olarak_ornekleniyor():
    def measure(weight):
        assert weight.get("x_1", 0) == weight.get("x_2", 0)
        return sum(weight.values())

    assert len(bootstrap_groups({"x_1": "x", "x_2": "x", "y_1": "y"}, measure, rounds=50)) == 50


def test_etiket_okuma(tmp_path):
    path = tmp_path / "k.txt"
    path.write_text("3 0.5 0.5 0.2 0.1\nbozuk satir\n", encoding="utf-8")
    boxes = read_label(path)
    assert boxes == [(3, pytest.approx(.4), pytest.approx(.45), pytest.approx(.6), pytest.approx(.55))]
    write_label(path, boxes)
    assert path.read_text(encoding="utf-8") == "3 0.500000 0.500000 0.200000 0.100000\n"
