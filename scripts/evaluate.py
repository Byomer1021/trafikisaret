"""README'deki butun sayilari hesaplar. Goruntu, model ya da GPU istemez.

Modellerin gormedikleri karelere verdigi cevaplar `results/` altinda tablo olarak
duruyor. Bu betik onlari etiketlerle karsilastirip `results/findings.json` yazar,
`tests/test_findings.py` da ayni hesabi tekrarlayip dosyayla karsilastirir.

Olcunun dort kurali
-------------------
1. Bir kareyi, o karenin grubunu hic gormemis model olcer (`data/folds.csv`).
2. Yon tabelasi, engel isareti, pano, okunmayan levha ve kisa kenari 10
   pikselden kucuk levha puanlanmaz. Bulan da kaciran da ceza almaz
   (`metrics.py`). Bu hosgorunun kac puan getirdigi ayrica yaziliyor.
3. Guven esigi olculen kattan secilmez, oteki dort kattan secilir.
4. Araliklar kareleri degil gruplari yeniden cekerek bulunur. Ayni levhanin on
   karesi on ayri kanit degil.

Bir kutunun puani iki modelden geliyor: dedektorun guveni carpi ikinci modelin
"burada levha var" olasiligi (`train_classifier.py`). Dedektorun tek basina ne
yaptigi `eleme` altinda ayrica duruyor.

Kullanim:
    python scripts/evaluate.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from make_folds import SAME_IOU
from metrics import (NEUTRAL, ROOT, Evaluation, bootstrap_groups, interval, iou_matrix, read_boxes,
                     read_classes, read_csv, read_labels, scored, second_of, short_side, signs_of, source_of)

RESULTS = ROOT / "results"
CONDITIONS = {"gunduz": "maltepe", "yagmur": "istabul_yagmur", "gece": "istanbul_gece"}
#: v1'in tespit esigi (Ultralytics varsayilani) ve etiketlemeye baslarken yazdigi sinif sayisi.
V1_CONF, V1_CLASSES = 0.25, 25
ROUNDS = 1000
#: Olculen kareye bundan yakin (saniye) egitim karesi varsa kare "yakin" sayiliyor.
NEAR = 10
#: Bu denetim turlarinda etiketsiz levhayi bir model gosterdi, otekilerde video takibi. Son ikisini gosterenler
#: olculen modellerin kendisi.
BY_MODEL, BY_THESE = ("denetim1", "denetim3", "denetim5", "denetim6"), ("denetim5", "denetim6")
#: Altinci turda yerleri ikinci model gosterdi. Yanindaki sayi dedektorun guveni degil, onun olasiligi.
BY_SECOND = "6"
#: Denetimin verimi bu guven araliklarinda ayri ayri sayiliyor, her biri bir oncekine kadar.
BANDS = (0.5, 0.3, 0.2, 0.1)


def r(value: float, digits: int = 5) -> float:
    """Belgeler uc haneye ya da tam yuzdeye yuvarliyor. Burada fazlasi duruyor ki iki kez yuvarlanmasin."""
    return round(float(value), digits)


def load(name: str) -> list[dict[str, str]]:
    return read_csv(RESULTS / f"{name}.csv")


class Data:
    """Etiketler, katlar, levha kimlikleri. Hepsi depodaki dosyalardan."""

    def __init__(self) -> None:
        self.names, self.truth, self.v1 = read_classes(), read_labels(), read_boxes()
        rows = read_csv(ROOT / "data" / "folds.csv")
        self.fold = {x["frame"]: x["fold"] for x in rows}
        self.group = {x["frame"]: x["group"] for x in rows}
        self.sign = {(x["frame"], int(x["box"])): int(x["sign"])
                     for x in read_csv(ROOT / "data" / "signs.csv")}
        boxes = read_csv(ROOT / "data" / "sources.csv")
        #: v1'in kutusu bugun hangi kutu? Silinenler (ayni levhaya ikinci kez cizilenler) yok.
        self.now = {(x["frame"], int(x["v1_box"])): (x["frame"], int(x["box"])) for x in boxes if x["v1_box"]}
        self.source = {(x["frame"], int(x["box"])): x["source"] for x in boxes}

    def frames(self, condition: str) -> set[str]:
        return {f for f in self.truth if source_of(f) == CONDITIONS[condition]}

    def box(self, key: tuple[str, int]) -> np.ndarray:
        return np.array(self.truth[key[0]][key[1]][1:])

    def name(self, key: tuple[str, int]) -> str:
        return self.names[self.truth[key[0]][key[1]][0]]


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    return float(iou_matrix(a[None], b[None])[0, 0])


def carry(moved: np.ndarray, drawn: np.ndarray, tight: np.ndarray) -> np.ndarray:
    """Takip elle cizilen kutuyu tasimisti, ayni hareketi kenara oturtulmus kutuya uygular."""
    scale = np.tile((moved[2:] - moved[:2]) / (drawn[2:] - drawn[:2]), 2)
    middle, landed = (drawn[:2] + drawn[2:]) / 2, (moved[:2] + moved[2:]) / 2
    return np.tile(landed, 2) + (tight - np.tile(middle, 2)) * scale


def agreement(data: Data) -> np.ndarray:
    """Iki kareye ayri ayri cizilmis ayni levha: elle cizilen ve bugunku kutularin ortusmesi, ara (sn)."""
    out = []
    for m in load("v1_meetings"):
        here, there = (m["origin"], int(m["box"])), (m["frame"], int(m["hit"]))
        if float(m["iou"]) < SAME_IOU or m["class"] != m["hit_class"] or not {here, there} <= set(data.now):
            continue
        moved = np.array([float(m[c]) for c in ("x1", "y1", "x2", "y2")])
        drawn = [np.array(data.v1[f][k][1:]) for f, k in (here, there)]
        carried = carry(moved, drawn[0], data.box(data.now[here]))
        out.append((overlap(moved, drawn[1]), overlap(carried, data.box(data.now[there])), float(m["seconds"])))
    return np.array(out)


def kind_of(decision: str) -> str:
    if decision in ("degil", "mukerrer"):
        return decision
    return "levha" if set(decision.split("+")) - set(NEUTRAL) else "puanlanmayan"


def yield_by_score(judged: list[dict[str, str]]) -> dict[str, list[dict]]:
    """Tur tur: dedektorun gosterdigi yerlerin kacinda unutulmus levha cikti? Verim dusuyorsa geriye az kalmistir."""
    out = {}
    for turn in sorted({x["round"] for x in judged if x["score"]} - {BY_SECOND}):
        rows = [(float(x["score"]), kind_of(x["decision"])) for x in judged if x["round"] == turn and x["score"]]
        out[turn] = []
        for low, high in zip(BANDS, (1.01, *BANDS)):
            kinds = [kind for score, kind in rows if low <= score < high]
            if kinds:
                out[turn].append({"en_az": low, "aday": len(kinds), "levha": kinds.count("levha")})
    return out


def labels_report(data: Data) -> dict:
    """v1'in etiketleri ne kadar saglamdi, ne degisti?"""
    old = {(f, k): data.names[b[0]] for f, boxes in data.v1.items() for k, b in enumerate(boxes)}
    renamed = Counter()
    for key, was in old.items():
        name = data.name(data.now[key]) if key in data.now else None
        renamed["silinen" if name is None else "ayni" if name == was else "puanlanmayan" if name in NEUTRAL
                else "listede_yoktu" if data.names.index(name) >= V1_CLASSES else "yanlis_ad"] += 1
    same = np.array([overlap(np.array(data.v1[f][k][1:]), data.box(new)) for (f, k), new in data.now.items()])
    pairs, before = agreement(data), set(data.now.values())
    counted = [(f, k) for f, boxes in data.truth.items() for k in scored(boxes)]

    def pair(values: np.ndarray) -> dict:
        return {"medyan": r(np.median(values), 2), "yarimin_altinda": r(np.mean(values < 0.5), 2)}

    def new_ones(keys: list) -> dict:
        return {"kutu": len(keys), "v1de_yoktu": sum(key not in before for key in keys)}

    judged, rounds = read_csv(ROOT / "data" / "audit.csv"), defaultdict(Counter)
    for x in judged:
        rounds[x["round"]].update(("aday", kind_of(x["decision"])))
    views = Counter(data.sign.values())
    return {
        "kare": len(data.truth), "v1_kutu": len(old), "etiket": sum(map(len, data.truth.values())),
        "levha_kutusu": len(data.sign), "ayri_levha": len(views), "grup": len(set(data.group.values())),
        "kutulu_grup": len({data.group[f] for f, _ in data.sign}),
        "puanlanan": {**new_ones(counted), **{c: new_ones([t for t in counted if source_of(t[0]) == s])
                                              for c, s in CONDITIONS.items()}},
        "v1_kutularinin_adi": dict(renamed),
        "v1_kutusu_ile_bugunku": pair(same),
        # Kutularin nasil oturtulacagi iki saniyeden yakin ciftlere bakilarak secildi, uzaklar ayar disi.
        "ayni_levha_iki_kare": {"cift": len(pairs), "elle": pair(pairs[:, 0]), "bugun": pair(pairs[:, 1])},
        "ayar_disi_ciftler": {"cift": int((pairs[:, 2] > 2).sum()), "elle": pair(pairs[pairs[:, 2] > 2, 0]),
                              "bugun": pair(pairs[pairs[:, 2] > 2, 1])},
        "denetim": {k: dict(v) for k, v in sorted(rounds.items())},
        "denetim_verimi": yield_by_score(judged),
    }


def v1_report(data: Data) -> dict:
    """v1'in kendi agirligi, kendi test kareleri: v1'in olcusuyle, sonra bugunkuyle."""
    split = {x["frame"]: x["split"] for x in load("v1_split")}
    test, found = {f for f, s in split.items() if s == "test"}, load("v1_test")
    sign = {old: data.sign.get(new) for old, new in data.now.items()}
    taught = {n for (f, _), n in sign.items() if split.get(f) in ("train", "val")} - {None}
    boxes = [(f, k) for f in test for k in range(len(data.v1[f]))]
    out: dict = {"kare": len(test), "kutu": len(boxes),
                 "levhasi_egitimde_de_olan_kutu": sum(sign.get(b) in taught for b in boxes)}
    dark = {f for f in test if source_of(f) != CONDITIONS["gunduz"]}
    for name, labels, old in (("v1_etiketleriyle", data.v1, True), ("bugunku_etiketlerle", data.truth, False)):
        e = Evaluation({f: labels[f] for f in test}, found, everything=old)
        out[name] = {"ap50": r(e.ap()), "gunduz": r(e.ap(test - dark)), "yagmur_gece": r(e.ap(dark)),
                     **{k: r(v) for k, v in e.at(V1_CONF).items() if k in ("recall", "precision")}}
    # Bugunku levhalar kusursuz bir modelin cevabi olsaydi v1'in etiketleri ona ne derdi?
    answer = [{"frame": f, **dict(zip(("x1", "y1", "x2", "y2"), boxes[k][1:])), "score": 1}
              for f, boxes in data.truth.items() for k in signs_of(boxes)]
    ideal = Evaluation(data.v1, answer, everything=True).at(1)
    out["kusursuz_cevap"] = {"bulunan": r(ideal["recall"], 2), "yanlis_sayilan": r(1 - ideal["precision"], 2)}
    return out


def weighted_ap(e: Evaluation, frames_of: np.ndarray, weight: dict[str, int]) -> float:
    """Grup orneklemesindeki AP: her tahmin ve her kutu, karesi kac kez secildiyse o kadar sayilir."""
    w = np.array([weight.get(f, 0) for f in e.frame])
    positives = sum(weight.get(f, 0) for f, _ in e.truth)
    order = np.argsort(-e.score, kind="stable")
    w, hit = w[order], e.target[order] >= 0
    tp, made = np.cumsum(w * hit), np.cumsum(w)
    keep = w > 0
    if not positives or not keep.any():
        return 0.0
    recall, precision = tp[keep] / positives, tp[keep] / made[keep]
    recall = np.concatenate(([0.0], recall, [recall[-1]], [1.0]))
    precision = np.maximum.accumulate(np.concatenate(([1.0], precision, [0.0], [0.0]))[::-1])[::-1]
    grid = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(grid, recall, precision), grid))


def best_threshold(e: Evaluation, frames: set[str]) -> float:
    """O karelerde F1'i en yuksek yapan guven esigi."""
    keep = np.isin(e.frame, list(frames))
    order = np.argsort(-e.score[keep], kind="stable")
    score, hit = e.score[keep][order], e.target[keep][order] >= 0
    positives = sum(1 for f, _ in e.truth if f in frames)
    f1 = 2 * np.cumsum(hit) / (np.arange(1, len(hit) + 1) + positives)
    return float(score[int(np.argmax(f1))])


def outer_thresholds(e: Evaluation, fold: dict[str, str]) -> dict[str, float]:
    """Her katin esigi, oteki katlardan."""
    return {k: best_threshold(e, {f for f in fold if fold[f] != k}) for k in sorted(set(fold.values()))}


class Shown:
    """Esigi gecen kutular, yani sistemin gosterecekleri. Her katin esigi oteki dort kattan."""

    def __init__(self, data: Data, e: Evaluation) -> None:
        self.e, self.cut = e, outer_thresholds(e, data.fold)
        self.all = e.score >= np.array([self.cut[data.fold[f]] for f in e.frame])
        self.hit = self.all & (e.target >= 0)
        self.got = {e.truth[j] for j in e.target[self.hit]}

    def part(self, frames: set[str]) -> dict:
        inside = np.isin(self.e.frame, list(frames))
        boxes = [t for t in self.e.truth if t[0] in frames]
        return {"kare": len(frames), "kutu": len(boxes), "ap50": r(self.e.ap(frames)),
                "duyarlik": r(sum(t in self.got for t in boxes) / len(boxes)),
                "kesinlik": r(self.hit[inside].sum() / max(self.all[inside].sum(), 1)),
                "karede_yanlis": r((self.all & ~self.hit)[inside].sum() / len(frames), 2)}


def nearest_training(data: Data) -> dict[str, float]:
    """Her kareye en yakin egitim karesi kac saniye uzakta?

    Katlar grup grup ayrildi, yani ayni levha iki tarafta olamiyor. Bu, ayni sokagin
    olup olmadigini soruyor. Takipten gelen ek gorunumler de egitim karesi.
    """
    when = {x["frame"]: float(x["seconds"]) for x in read_csv(ROOT / "data" / "frame_times.csv")}
    taught = [(source_of(f), data.fold[f], when[f]) for f in data.truth]
    taught += {(source_of(x["frame"]), data.fold[x["origin"]], second_of(x["frame"]) / 1000)
               for x in read_csv(ROOT / "data" / "tracks.csv")}
    source, fold, second = (np.array(c) for c in zip(*taught))
    return {f: np.abs(second[(source == source_of(f)) & (fold != data.fold[f])] - when[f]).min()
            for f in data.truth}


def origin_report(data: Data, found: list[dict[str, str]], e: Evaluation, got: set) -> dict:
    """Unutulan levhalari modeller gosterdi, sonra modeller o levhalarla olculdu. Bu ne kadar yariyor?

    Insanin kendi buldugu levhalar bu dongunun disinda. Son satirlarda soz konusu levhalar
    etiketten silinmiyor, puanlanmiyor: bulan da kaciran da ceza almiyor.
    """
    hidden = data.names.index("belirsiz")

    def without(sources: tuple[str, ...]) -> float:
        labels = {f: [(hidden, *b[1:]) if data.source[f, k] in sources else b for k, b in enumerate(boxes)]
                  for f, boxes in data.truth.items()}
        return r(Evaluation(labels, found).ap())

    def part(boxes: list) -> dict:
        return {"kutu": len(boxes), "duyarlik": r(np.mean([t in got for t in boxes])),
                "ortanca_kisa_kenar": r(np.median([short_side(data.truth[f][k][1:]) for f, k in boxes]), 0)}

    return {"elle": part([t for t in e.truth if data.source[t] == "elle"]),
            "modelin_gosterdigi": part([t for t in e.truth if data.source[t] in BY_MODEL]),
            "bu_modellerin_gosterdigi": sum(data.source[t] in BY_THESE for t in e.truth),
            "ap50_bu_modellerinkiler_puanlanmasa": without(BY_THESE),
            "ap50_hicbir_modelinki_puanlanmasa": without(BY_MODEL)}


def together(rows: list[dict[str, str]]) -> list[dict]:
    """Iki modelin ortak puani: dedektorun guveni carpi "burada levha var" olasiligi."""
    return [{**x, "score": float(x["score"]) * float(x["sign"])} for x in rows]


def finding_report(data: Data, found: list[dict]) -> dict:
    """Levhalarin yerini bulma, iki model birlikte."""
    e = Evaluation(data.truth, found)
    shown, everywhere = Shown(data, e), set(data.truth)
    group = {f: data.group[f] for f in data.truth}
    spread = bootstrap_groups(group, lambda w: weighted_ap(e, e.frame, w), ROUNDS)
    size = {(f, k): short_side(data.truth[f][k][1:]) for f, k in e.truth}
    seen: dict[int, list[bool]] = defaultdict(list)
    for key, sign in data.sign.items():
        if key in size:
            seen[sign].append(key in shown.got)
    gap = nearest_training(data)
    far = {f for f, seconds in gap.items() if seconds >= NEAR}
    bands = ((10, 15), (15, 25), (25, 40), (40, 9999))
    return {
        "ap50": r(e.ap()), "aralik": [r(v) for v in interval(spread)],
        "ap30": r(Evaluation(data.truth, found, 0.3).ap()),
        "ap75": r(Evaluation(data.truth, found, 0.75).ap()),
        # Puanlanmayan kutulara ve kucuk levhalara atilan her kutu yanlis sayilsaydi?
        "ap50_hosgorusuz": r(Evaluation(data.truth, found, forgive=False).ap()),
        "esik": {k: r(v, 3) for k, v in shown.cut.items()}, "esik_hepsi": r(best_threshold(e, everywhere), 3),
        "hepsi": shown.part(everywhere),
        **{c: shown.part(data.frames(c)) for c in CONDITIONS},
        # Kisa kenari 1920 genislikteki karede kac piksel?
        "boya_gore": {f"{a}-{b}" if b < 9999 else f"{a}+": {
            "kutu": len(m := [t for t in e.truth if a <= size[t] < b]),
            "duyarlik": r(sum(t in shown.got for t in m) / max(len(m), 1))} for a, b in bands},
        "levha": len(seen), "en_az_bir_karede_bulunan_levha": r(np.mean([any(v) for v in seen.values()])),
        "levhayi_kim_bulmustu": origin_report(data, found, e, shown.got),
        "en_yakin_egitim_karesi": {"ortanca_sn": r(np.median(list(gap.values())), 0),
                                   "yakin_kare": len(gap) - len(far), "yakinlar_cikinca_ap50": r(e.ap(far))},
    }


def screening_report(data: Data, alone: list[dict[str, str]], both: list[dict]) -> dict:
    """Ikinci modelin "burada levha yok" cevabi ne kazandiriyor? Ayni dedektor, eleme olmadan."""
    one, two = Evaluation(data.truth, alone), Evaluation(data.truth, both)
    shown = Shown(data, one)
    gap = bootstrap_groups({f: data.group[f] for f in data.truth},
                           lambda w: weighted_ap(two, two.frame, w) - weighted_ap(one, one.frame, w), ROUNDS)
    far = {f for f, seconds in nearest_training(data).items() if seconds >= NEAR}
    return {"yalniz_dedektor": {"hepsi": shown.part(set(data.truth)),
                                **{c: shown.part(data.frames(c)) for c in CONDITIONS}},
            "kazanc": r(two.ap() - one.ap()), "kazanc_araligi": [r(v) for v in interval(gap)],
            "yakinlar_cikinca_kazanc": r(two.ap(far) - one.ap(far))}


def side_by_side(data: Data, alone: list[dict[str, str]], found: list[dict]) -> dict:
    """Iki surumun de gormedigi kareler: v1'in test kumesi. Ayni kareler, ayni kutular.

    v1'in dedektoru tek basina calisiyordu, o yuzden bugunkunun elemesiz hali de ayrica yaziliyor.
    """
    test = {x["frame"] for x in load("v1_split") if x["split"] == "test"}
    labels = {f: data.truth[f] for f in test}
    one, two = Evaluation(labels, load("v1_test")), Evaluation(labels, found)
    group = {f: data.group[f] for f in test}
    gap = bootstrap_groups(group, lambda w: weighted_ap(two, two.frame, w) - weighted_ap(one, one.frame, w),
                           ROUNDS)
    dark = {f for f in test if source_of(f) != CONDITIONS["gunduz"]}
    part = lambda e: {"ap50": r(e.ap()), "gunduz": r(e.ap(test - dark)), "yagmur_gece": r(e.ap(dark))}  # noqa: E731
    return {"kare": len(test), "kutu": len(one.truth), "v1": part(one),
            "v2_yalniz_dedektor": part(Evaluation(labels, alone)), "v2": part(two),
            "fark_araligi": [r(v) for v in interval(gap)]}


def two_runs(data: Data) -> dict:
    """Ayni dedektor tarifi iki kez egitildi. Aradaki fark, tek kosunun sayisina ne kadar guvenilecegini gosteriyor.

    Onceki kosu ucuncu denetim turundan onceki etiketlerle egitilmisti. Ikisi de bugunku etiketlerle
    olculuyor ve ikisinin kutularini ayni ikinci model okuyor. Arada iki kare kat degistirdi, burada
    bugunku katlarinda sayiliyorlar.
    """
    runs = {"onceki": Evaluation(data.truth, load("previous_run")),
            "bu": Evaluation(data.truth, load("detections")),
            "onceki_eleme": Evaluation(data.truth, together(load("named_previous_run"))),
            "bu_eleme": Evaluation(data.truth, together(load("named_detections")))}
    parts = {f"kat{k}": {f for f in data.truth if data.fold[f] == k} for k in sorted(set(data.fold.values()))}
    parts |= {c: data.frames(c) for c in CONDITIONS} | {"hepsi": set(data.truth)}
    return {name: {run: r(e.ap(frames)) for run, e in runs.items()} for name, frames in parts.items()}


def names_report(data: Data, rows: list[dict[str, str]]) -> dict:
    """Kirpilmis levhanin adi. Kutu basina ve fiziksel levha basina."""
    kinds = sorted(({x["said"] for x in rows} | {x["second"] for x in rows}) - {"?"})
    counted = {(f, k) for f, boxes in data.truth.items() for k in scored(boxes)}
    rows = [x for x in rows if (x["frame"], int(x["box"])) in counted]
    known = [x for x in rows if x["class"] in kinds]
    others = [x for x in rows if x["class"] not in kinds]
    right = lambda x: x["said"] == x["class"]  # noqa: E731
    by_sign: dict[int, list[bool]] = defaultdict(list)
    for x in known:
        by_sign[data.sign[x["frame"], int(x["box"])]].append(right(x))
    group = {f: data.group[f] for f in data.truth}
    spread = bootstrap_groups(group, lambda w: sum(w.get(x["frame"], 0) * right(x) for x in known)
                              / max(sum(w.get(x["frame"], 0) for x in known), 1), ROUNDS)
    table = {}
    for kind in kinds:
        mine = [x for x in known if x["class"] == kind]
        said = [x for x in rows if x["said"] == kind]
        table[kind] = {"kutu": len(mine), "levha": len({data.sign[x["frame"], int(x["box"])] for x in mine}),
                       "duyarlik": r(np.mean([right(x) for x in mine])),
                       "kesinlik": r(np.mean([right(x) for x in said])) if said else None}
    return {
        "sinif": len(kinds), "kutu": len(known), "dogruluk": r(np.mean([right(x) for x in known])),
        "aralik": [r(v) for v in interval(spread)],
        "levha": len(by_sign), "levha_dogrulugu": r(np.mean([np.mean(v) for v in by_sign.values()])),
        "sinif_ortalamasi": r(np.mean([t["duyarlik"] for t in table.values()])),
        "taban": r(max(Counter(x["class"] for x in known).values()) / len(known)),
        "listede_olmayan": {"kutu": len(others), "bilmiyorum_denen": r(np.mean([x["said"] == "?" for x in others]))},
        "kosula_gore": {c: r(np.mean([right(x) for x in known if source_of(x["frame"]) == s]))
                        for c, s in CONDITIONS.items()},
        "siniflar": dict(sorted(table.items(), key=lambda t: -t[1]["kutu"])),
        "karisan": [[a, b, n] for (a, b), n in
                    Counter((x["class"], x["said"]) for x in known if not right(x)).most_common(10)],
    }


def whole_report(data: Data, rows: list[dict[str, str]], kinds: set[str]) -> dict:
    """Bastan sona: kareden bulunan ve dogru adlandirilan levha."""
    e = Evaluation(data.truth, rows)
    cut = outer_thresholds(e, data.fold)
    shown = [x for x, s, f in zip(range(len(e.score)), e.score, e.frame) if s >= cut[data.fold[f]]]
    truth = {t: data.names[data.truth[t[0]][t[1]][0]] for t in e.truth}
    wanted = {t for t, name in truth.items() if name in kinds}
    named = {e.truth[e.target[i]]: e.rows[i]["said"] for i in shown if e.target[i] >= 0}
    correct = sum(named.get(t) == truth[t] for t in wanted)
    claims = [i for i in shown if e.rows[i]["said"] != "?"]
    good = sum(e.target[i] >= 0 and truth[e.truth[e.target[i]]] == e.rows[i]["said"] for i in claims)
    return {"desteklenen_kutu": len(wanted), "bulunan": r(sum(t in named for t in wanted) / len(wanted)),
            "bulunan_ve_dogru_adlanan": r(correct / len(wanted)),
            "ad_soylenen": len(claims), "soylenen_adin_dogrulugu": r(good / max(len(claims), 1))}


def findings() -> dict:
    data = Data()
    out = {"etiket": labels_report(data), "v1": v1_report(data)}
    if (RESULTS / "openimages.csv").is_file():
        e = Evaluation(data.truth, load("openimages"))
        out["hazir_model"] = {"ap50": r(e.ap()), **{c: r(e.ap(data.frames(c))) for c in CONDITIONS}}
    if (RESULTS / "named_detections.csv").is_file():
        alone, found = load("detections"), together(load("named_detections"))
        out["bulma"] = finding_report(data, found)
        out["eleme"] = screening_report(data, alone, found)
        out["ayni_kareler"] = side_by_side(data, alone, found)
        out["iki_kosu"] = two_runs(data)
        out["siniflandirici"] = names_report(data, load("names"))
        out["bastan_sona"] = whole_report(data, found, set(out["siniflandirici"]["siniflar"]))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=RESULTS / "findings.json")
    args = parser.parse_args(argv)
    found = findings()
    text = json.dumps(found, indent=2, ensure_ascii=False) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print("->", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
