"""Etiket dosyalari ve bolme: sizinti, kayip kutu, bozuk kutu yok mu?

v1'de bolme betigi cikti klasorunu temizlemeden yaziyordu ve 66 kare hem egitimde
hem dogrulamada bulundu. O bolmeyle egitilen model bir sayi bildirdi, hicbir hata
cikmadi. Simdi bolme bir klasor degil tek bir tablo, kurali da burada.
"""

from collections import defaultdict

import make_folds
import numpy as np
import pytest
from audit import DUPLICATE, NOT_A_SIGN
from evaluate import carry
from make_tiles import SIZE, around, cut, inside
from metrics import (ROOT, iou_matrix, neutral_classes, read_boxes, read_classes, read_csv, read_labels,
                     signs_of, source_of)
from tighten_boxes import SAME

DATA = ROOT / "data"


@pytest.fixture(scope="module")
def truth():
    return read_labels()


@pytest.fixture(scope="module")
def sources():
    return read_csv(DATA / "sources.csv")


def test_kutular_karenin_icinde(truth):
    count = len(read_classes())
    for frame, boxes in truth.items():
        for kind, x1, y1, x2, y2 in boxes:
            assert 0 <= kind < count
            assert -1e-6 <= x1 < x2 <= 1 + 1e-6 and -1e-6 <= y1 < y2 <= 1 + 1e-6, frame


def test_her_kutunun_kaynagi_yazili(truth, sources):
    assert [(r["frame"], int(r["box"])) for r in sources] == [
        (f, k) for f in sorted(truth) for k in range(len(truth[f]))]
    for r in sources:
        written = [float(r[c]) for c in ("x1", "y1", "x2", "y2")]
        assert np.abs(np.array(written) - truth[r["frame"]][int(r["box"])][1:]).max() < SAME, r


def test_v1in_hicbir_kutusu_sessizce_kaybolmadi(sources):
    """Silinenler yalnizca ayni levhaya ikinci kez cizilmis kutular."""
    kept = {(r["frame"], int(r["v1_box"])) for r in sources if r["v1_box"]}
    for frame, boxes in read_boxes().items():
        stayed = np.array([b[1:] for k, b in enumerate(boxes) if (frame, k) in kept]).reshape(-1, 4)
        for k, box in enumerate(boxes):
            assert (frame, k) in kept or iou_matrix(np.array([box[1:]]), stayed).max() > 0.7, (frame, k)


def test_ayni_levha_iki_kez_kutulanmamis(truth):
    for frame, boxes in truth.items():
        signs = np.array([boxes[k][1:] for k in signs_of(boxes)]).reshape(-1, 4)
        shared = iou_matrix(signs, signs) - np.eye(len(signs))
        assert not len(signs) or shared.max() < 0.45, frame


def test_denetimde_levha_denen_yerde_kutu_var(truth):
    names = read_classes()
    for r in read_csv(DATA / "audit.csv"):
        if r["decision"] not in (NOT_A_SIGN, DUPLICATE):
            here = {names[b[0]] for b in truth[r["frame"]]}
            assert set(r["decision"].split("+")) <= here, r


def test_puanlanmayan_kutuya_numara_verilmiyor(truth):
    signs = [(r["frame"], int(r["box"])) for r in read_csv(DATA / "signs.csv")]
    assert sorted(signs) == [(f, k) for f in sorted(truth) for k in signs_of(truth[f])]
    assert not neutral_classes() & {truth[f][k][0] for f, k in signs}


def test_grup_ve_levha_tek_katta():
    fold, folds_of_group, folds_of_sign = {}, defaultdict(set), defaultdict(set)
    for r in read_csv(DATA / "folds.csv"):
        fold[r["frame"]] = r["fold"]
        folds_of_group[r["group"]].add(r["fold"])
    for r in read_csv(DATA / "signs.csv"):
        folds_of_sign[r["sign"]].add(fold[r["frame"]])
    assert all(len(k) == 1 for k in folds_of_group.values())
    assert all(len(k) == 1 for k in folds_of_sign.values())


def test_takiple_bagli_kareler_ayni_katta():
    fold = {r["frame"]: r["fold"] for r in read_csv(DATA / "folds.csv")}
    for r in read_csv(DATA / "track_meetings.csv"):
        assert fold[r["origin"]] == fold[r["frame"]]


def test_her_katta_her_kosul_var(truth):
    fold = {r["frame"]: r["fold"] for r in read_csv(DATA / "folds.csv")}
    boxes = defaultdict(int)
    for frame, found in truth.items():
        boxes[fold[frame], source_of(frame)] += len(signs_of(found))
    assert len(boxes) == 15 and min(boxes.values()) >= 10


def test_katlar_yeniden_uretilebiliyor(truth):
    meetings = read_csv(DATA / "track_meetings.csv")
    signs = make_folds.identify(truth, meetings, read_csv(DATA / "scene_matches.csv"))
    kept = {r["frame"]: int(r["fold"]) for r in read_csv(DATA / "folds.csv")}
    groups = make_folds.group(truth, signs, meetings, kept)
    folds = make_folds.assign(truth, groups, kept)
    assert [(r["frame"], r["group"], int(r["fold"])) for r in read_csv(DATA / "folds.csv")] == [
        (f, groups[f], folds[f]) for f in sorted(truth)]


def test_takip_hareketi_kutuya_uygulaniyor():
    hand, moved = np.array([10., 10., 20., 20.]), np.array([30., 40., 50., 60.])   # iki kat buyudu
    assert carry(moved, hand, hand).tolist() == moved.tolist()
    assert carry(moved, hand, np.array([12., 12., 18., 18.])).tolist() == [34., 44., 46., 56.]


# ---------------------------------------------------------------- parcalar

def picture(boxes: np.ndarray, size=(1000, 1400)) -> np.ndarray:
    image = np.zeros((*size, 3), np.uint8)
    for x1, y1, x2, y2 in boxes.astype(int):
        image[y1:y2, x1:x2] = 255
    return image


def test_parcadaki_etiket_levhanin_ustunde():
    boxes = np.array([[600., 500., 640., 550.]])
    tile, lines = cut(picture(boxes), boxes, 500, 400)
    _, cx, cy, w, h = (float(v) for v in lines[0].split())
    x1, y1, x2, y2 = (round(v * SIZE) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    assert (x1, y1, x2, y2) == (100, 100, 140, 150)
    assert tile[y1:y2, x1:x2].min() == 255 and tile.sum() == 40 * 50 * 3 * 255


def test_yarim_kalan_levha_etiketlenmez_ve_ortulur():
    boxes = np.array([[600., 500., 640., 550.]])
    tile, lines = cut(picture(boxes), boxes, 620, 400)        # levhanin sol yarisi disarida
    assert lines == []
    assert tile.max() == 114


def test_puanlanmayan_kutu_griye_boyanir_icindeki_levha_kalir():
    """Panonun kendisi ogretilmiyor ama uzerindeki levha ogretiliyor."""
    sign, board = np.array([[600., 500., 640., 550.]]), np.array([[560., 460., 700., 600.]])
    tile, lines = cut(np.full((1000, 1400, 3), 200, np.uint8), sign, 500, 400, board)
    assert len(lines) == 1
    assert (tile[60:90, 60:90] == 114).all() and (tile[100:150, 100:140] == 200).all()
    assert (tile[:50] == 200).all()


def test_parca_yeri_levhayi_tam_iceriyor_kimseyi_bolmuyor():
    rng = np.random.default_rng(0)
    boxes = np.array([[600., 500., 640., 550.], [980., 520., 1010., 560.]])
    for _ in range(50):
        x, y = around(rng, boxes, 0, 1400, 1000)
        seen = inside(boxes, x, y)
        assert seen[0] == 1.0
        assert seen[1] <= 0.05 or seen[1] >= 0.75
