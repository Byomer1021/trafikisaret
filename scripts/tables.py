"""README.md ve docs/olcumler.md icindeki tablolari `results/findings.json`dan yazar.

Tablolar `<!-- tablo:ad -->` ile `<!-- /tablo -->` arasinda duruyor. Aralarinda elle
yazilmis sayi yok. `tests/test_findings.py` iki dosyanin da bu betigin yazacagiyla
ayni oldugunu kontrol ediyor.

Kullanim:
    python scripts/tables.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from metrics import ROOT

DOCUMENTS = [ROOT / "README.md", ROOT / "docs" / "olcumler.md"]
CONDITIONS = {"gunduz": ("gündüz", "daylight"), "yagmur": ("yağmur", "rain"), "gece": ("gece", "night")}
ROUND = ("denetim turu", "bakılan yer", "yeni levha", "puanlanmayan", "aynı levhanın ikinci kutusu", "levha değil")
FATE = {"ayni": "adı doğruydu", "listede_yoktu": "doğru adı o günkü listede yoktu", "yanlis_ad": "adı yanlıştı",
        "puanlanmayan": "levha değildi ya da okunmuyordu", "silinen": "aynı levhaya ikinci kez çizilmişti"}


def table(head: tuple, rows: list, right: int = 1) -> str:
    """`right`: ilk kac sutun sola dayali, gerisi saga."""
    line = lambda cells: "| " + " | ".join(str(c) for c in cells) + " |"  # noqa: E731
    return "\n".join([line(head), line(["---"] * right + ["---:"] * (len(head) - right)), *map(line, rows)])


def results(f: dict, english: bool = False) -> str:
    d = f["bulma"]
    head = (("", "frames", "signs", "AP50", "signs found", "boxes that are signs") if english else
            ("", "kare", "levha", "AP50", "bulunan levha", "levha çıkan kutu"))
    rows = [(names[english], d[c]["kare"], d[c]["kutu"], f"{d[c]['ap50']:.3f}", share(d[c]["duyarlik"], english),
             share(d[c]["kesinlik"], english)) for c, names in CONDITIONS.items()]
    a, low, high = d["hepsi"], *d["aralik"]
    rows.append((f"**{'all' if english else 'hepsi'}**", a["kare"], a["kutu"],
                 f"**{a['ap50']:.3f}** ({low:.3f}{' to ' if english else ' ile '}{high:.3f})",
                 share(a["duyarlik"], english), share(a["kesinlik"], english)))
    return table(head, rows)


def share(value: float, english: bool = False) -> str:
    return f"{100 * value:.0f}%" if english else f"%{100 * value:.0f}"


def same_frames(f: dict) -> str:
    s = f["ayni_kareler"]
    return table((f"AP50, {s['kare']} kare, {s['kutu']} levha", "ilk sürüm", "bu sürüm, yalnız dedektör", "bu sürüm"),
                 [(name, *(f"{s[v][k]:.3f}" for v in ("v1", "v2_yalniz_dedektor", "v2"))) for k, name in
                  (("gunduz", "gündüz"), ("yagmur_gece", "yağmur ve gece"), ("ap50", "**hepsi**"))])


def sizes(f: dict) -> str:
    return table(("kısa kenar (1920 genişlikte piksel)", "levha", "bulunan"),
                 [(k.replace("-", " ile "), v["kutu"], share(v["duyarlik"])) for k, v in f["bulma"]["boya_gore"].items()])


def screening(f: dict) -> str:
    """Her hucre: dedektor tek basina, ok, ikinci modelin elemesiyle."""
    alone, both = f["eleme"]["yalniz_dedektor"], f["bulma"]
    change = lambda c, k, text: f"{text(alone[c][k])} → {text(both[c][k])}"  # noqa: E731
    return table(("yalnız dedektör → elemeyle", "AP50", "bulunan levha", "levha çıkan kutu", "karede yanlış kutu"),
                 [(name, change(c, "ap50", "{:.3f}".format), change(c, "duyarlik", share), change(c, "kesinlik", share),
                   change(c, "karede_yanlis", "{:.2f}".format))
                  for c, name in (*((c, tr) for c, (tr, _) in CONDITIONS.items()), ("hepsi", "**hepsi**"))])


def classes(f: dict) -> str:
    return table(("sınıf", "ayrı levha", "kutu", "doğru adlanan", "o ad söylendiğinde doğru"),
                 [(f"`{k}`", v["levha"], v["kutu"], share(v["duyarlik"]),
                   share(v["kesinlik"]) if v["kesinlik"] is not None else "") for k, v in f["siniflandirici"]["siniflar"].items()])


def confused(f: dict) -> str:
    return table(("levha", "modelin dediği", "kutu"),
                 [(f"`{a}`", f"`{b}`", n) for a, b, n in f["siniflandirici"]["karisan"]], 2)


def rounds(f: dict) -> str:
    return table(ROUND, [(k, v["aday"], v.get("levha", 0), v.get("puanlanmayan", 0), v.get("mukerrer", 0), v.get("degil", 0))
                         for k, v in f["etiket"]["denetim"].items()])


def yields(f: dict) -> str:
    """Satir guven araligi, sutun denetim turu."""
    turns = f["etiket"]["denetim_verimi"]
    bands = sorted({x["en_az"] for rows in turns.values() for x in rows}, reverse=True)
    names = [f"{bands[0]:.2f} ve üstü", *(f"{b:.2f} ile {a:.2f}" for a, b in zip(bands, bands[1:]))]
    found = {(k, x["en_az"]): f"{x['levha']} / {x['aday']} (%{100 * x['levha'] / x['aday']:.1f})"
             for k, rows in turns.items() for x in rows}
    return table(("modelin güveni", *(f"{k}. tur" for k in turns)),
                 [(name, *(found.get((k, band), "bakılmadı") for k in turns)) for name, band in zip(names, bands)])


def origins(f: dict) -> str:
    who = f["bulma"]["levhayi_kim_bulmustu"]
    return table(("levhayı kim bulmuştu", "levha", "kısa kenar, ortanca piksel", "bulunan"),
                 [(name, who[k]["kutu"], f"{who[k]['ortanca_kisa_kenar']:.0f}", share(who[k]["duyarlik"])) for k, name in
                  (("elle", "insan, ilk sürümde"), ("modelin_gosterdigi", "sonradan bir model"))])


def two_runs(f: dict) -> str:
    names = {**{f"kat{k}": f"{k + 1}. kat" for k in range(5)}, **{c: tr for c, (tr, _) in CONDITIONS.items()}, "hepsi": "**hepsi**"}
    return table(("AP50", "yalnız dedektör, önceki koşu", "bu koşu", "elemeyle, önceki koşu", "bu koşu"),
                 [(name, *(f"{f['iki_kosu'][k][run]:.3f}" for run in ("onceki", "bu", "onceki_eleme", "bu_eleme")))
                  for k, name in names.items()])


def fates(f: dict) -> str:
    was = f["etiket"]["v1_kutularinin_adi"]
    return table((f"ilk sürümün {f['etiket']['v1_kutu']} kutusu", "kutu"), [(text, was.get(k, 0)) for k, text in FATE.items()])


TABLES = {"sonuc": results, "result": lambda f: results(f, True), "ayni_kareler": same_frames, "boy": sizes,
          "siniflar": classes, "karisan": confused, "denetim": rounds, "verim": yields, "ilk_kutular": fates,
          "kim_bulmustu": origins, "iki_kosu": two_runs, "eleme": screening}


def filled(text: str, findings: dict) -> str:
    """Metin, icindeki tablolar guncellenmis olarak."""
    put = lambda m: f"<!-- tablo:{m[1]} -->\n{TABLES[m[1]](findings)}\n<!-- /tablo -->"  # noqa: E731
    return re.sub(r"<!-- tablo:(\w+) -->\n.*?<!-- /tablo -->", put, text, flags=re.S)


def main() -> None:
    findings = json.loads((ROOT / "results" / "findings.json").read_text(encoding="utf-8"))
    for path in DOCUMENTS:
        text = path.read_text(encoding="utf-8")
        path.write_text(filled(text, findings), encoding="utf-8", newline="\n")
        print("->", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
