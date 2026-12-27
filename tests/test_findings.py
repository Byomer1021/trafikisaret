"""Belgelerdeki sayilar depodaki tablolardan mi cikiyor?"""

import json

import pytest
from detect_signs import CONF
from evaluate import findings
from metrics import ROOT
from tables import DOCUMENTS, filled


@pytest.fixture(scope="module")
def written():
    return json.loads((ROOT / "results" / "findings.json").read_text(encoding="utf-8"))


def test_bulgular_yeniden_hesaplaninca_ayni(written):
    assert json.loads(json.dumps(findings())) == written


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda p: p.name)
def test_tablolar_bulgulardan(path, written):
    text = path.read_text(encoding="utf-8")
    assert "@@" not in text and "<!-- tablo:" in text
    assert filled(text, written) == text


def test_cumlelerdeki_sayilar(written):
    """README'de tablolarin disinda, cumle icinde gecenler."""
    d, e, s = written["bulma"], written["etiket"], written["siniflandirici"]
    refused = sum(turn.get("degil", 0) for turn in e["denetim"].values())
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    for claim in (
        f"788 kare, {d['hepsi']['kutu']} levha",
        f"{s['sinif']} sınıfın {s['kutu']} levhasında adların doğruluğu **{s['dogruluk']:.3f}**",
        f"Denetimde {refused} yere",
        f"AP50'deki kazanç {written['eleme']['kazanc']:.3f}",
        f"{d['hepsi']['kutu']} levhanın {e['puanlanan']['v1de_yoktu']} tanesi ilk sürümde yoktu",
        f"ortanca örtüşme {e['ayni_levha_iki_kare']['elle']['medyan']:.2f}",
        f"717 kutunun {e['v1_kutularinin_adi']['listede_yoktu']} tanesinde",
        f"düzeltilmiş etiketler: {written['ayni_kareler']['v1']['ap50']:.3f}",
        f"{e['levha_kutusu']} kutu, {e['ayri_levha']} ayrı levha",
        f"AP50 {d['ap50_hosgorusuz']:.3f} çıkardı",
    ):
        assert claim in text, claim


def test_gosterme_esigi_olcumden(written):
    assert CONF == written["bulma"]["esik_hepsi"]
