"""Etiketi olmayan levhalari arama ve kutuyu kenara oturtma. Model istemeyen kisimlar."""

import audit
import numpy as np
import pytest
import tighten_boxes


def row(frame, x1, y1, x2, y2, score):
    return dict(zip(("frame", "x1", "y1", "x2", "y2", "score"), (frame, x1, y1, x2, y2, score)))


def test_etiketli_ve_karari_verilmis_yer_yeniden_sorulmaz():
    labels = {"a_1": [(0, .1, .1, .2, .2)], "a_2": []}
    judged = [{"frame": "a_1", "x1": .5, "y1": .5, "x2": .6, "y2": .6, "decision": "degil"}]
    found = [row("a_1", .1, .1, .2, .2, .9), row("a_1", .5, .5, .6, .6, .9),      # etiketli, karari var
             row("a_1", .8, .8, .9, .9, .6), row("a_1", .8, .8, .9, .91, .7),     # ayni yer, iki tahmin
             row("a_2", .3, .3, .4, .4, .05), row("a_2", .3, .3, .303, .4, .9)]   # zayif, cok kucuk
    todo = audit.candidates(labels, found, judged, least=0.1)
    assert [(f, s) for f, _, s in todo] == [("a_1", .7)]


def test_kararlar(tmp_path):
    path = tmp_path / "decisions.txt"
    path.write_text("dur 0 2   # ikisi de ayni kavsakta\n\nmukerrer 3\n", encoding="utf-8")
    assert audit.read_decisions(path, ["dur", "viraj"], 5) == {0: "dur", 2: "dur", 3: "mukerrer"}
    for bad in ("drr 1", "dur 1 1", "dur 9"):
        path.write_text(bad, encoding="utf-8")
        with pytest.raises(SystemExit):
            audit.read_decisions(path, ["dur", "viraj"], 5)


def test_sam_yanlis_nesneyi_secerse_kutu_oldugu_gibi_kalir():
    drawn = np.array([100., 100., 150., 150.])
    assert tighten_boxes.judge(drawn, np.array([108., 104., 141., 139.]), .78) == "kabul"
    assert tighten_boxes.judge(drawn, np.array([300., 100., 350., 150.]), .78) == "baska_nesne"
    assert tighten_boxes.judge(drawn, np.array([0., 0., 400., 400.]), .9) == "baska_nesne"     # duvar
    assert tighten_boxes.judge(drawn, np.array([120., 120., 125., 126.]), .9) == "baska_nesne"  # harf
    assert tighten_boxes.judge(drawn, np.array([105., 100., 148., 150.]), .2) == "parcali"


def test_kutunun_nereden_geldigi_koordinattan_bulunuyor():
    judged = {"a_1": [(2, np.array([.1, .1, .2, .2]))]}
    assert tighten_boxes.origin_of("a_1", np.array([.1, .1, .2, .200001]), judged) == "denetim2"
    assert tighten_boxes.origin_of("a_1", np.array([.1, .1, .2, .21]), judged) == "elle"
    assert tighten_boxes.origin_of("a_2", np.array([.1, .1, .2, .2]), judged) == "elle"
