"""Asama 2: dedektorun kutusunda levha var mi, varsa adi ne? Gormedigi levhalarda olcer.

Katlar dedektorle ayni (`data/folds.csv`): bir levhanin adini soyleyen model o
levhayi hicbir karede, takipten gelen ek gorunumlerde bile gormemistir.

v1'den farklari
---------------
Kirpma asil cozunurluktan ve kenara oturtulmus kutudan aliniyor, kare ve
payli. Boylece yuvarlak levha yuvarlak kaliyor.

Aynalama sozlukle yapiliyor. v1 aynalamayi tamamen kapatmisti, cunku aynadaki
"sola donulmez" gercekte "saga donulmez"dir. Dogru, ama o halde aynadaki
goruntu ADI DEGISTIRILEREK ornek olarak kullanilabilir. Uzerinde yazi, rakam ya
da tek yonlu cizgi olan levhalar aynalanmiyor.

Az ornekli siniflar daha sik gosteriliyor (kutu sayisinin karekokuyle ters
orantili). Agirlik fiziksel levhaya gore: bir levhanin yirmi gorunumu yirmi
levha degil.

Desteklenen sinif: en az `MIN_SIGNS` ayri fiziksel levhasi olan. v1 kutu
sayiyordu (15), oysa tek levhanin on bes karesi bir sinifi ogretmiyor.
`diger` ad degil, "bu listede yok" demek. Desteklenmeyen siniflarla birlikte
ayri bir cikis oluyor ve cikti o zaman `?`. Puanlanmayan kutular (yon tabelasi,
okunmayan levha) egitime hic girmiyor.

Burada levha yok
----------------
Son cikis kutuyu reddediyor. Ornekleri denetimde (`audit.py`) "levha degil" denen
yerler: dukkan tabelasi, lamba, levhanin arka yuzu, dallarin arasindan gorunen
gok. Dedektor bunlarin cogunu bir kez levha sanmisti. Kutunun son puani,
dedektorun guveni ile "burada levha var" olasiliginin carpimi. Olculen katin
karelerindeki yerler o katin modeline gosterilmiyor.

Kullanim:
    python scripts/train_classifier.py            # bes kat, egit ve olc
    python scripts/train_classifier.py --final    # yayimlanan model, butun veri
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # bos deger Windows'ta yok sayiliyor

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from audit import NOT_A_SIGN  # noqa: E402
from metrics import (ROOT, iou_matrix, read_classes, read_csv, read_labels, signs_of,  # noqa: E402
                     write_csv)

NATIVE, TRACKED = ROOT / "data" / "frames_native", ROOT / "data" / "frames_tracked"
RESULTS = ROOT / "results"

#: Modelin gordugu kare ve kutunun cevresine birakilan pay.
SIDE, PAD = 96, 0.20
#: Kirpmalar bundan biraz genis saklaniyor ki egitimde kaydirilip olceklenebilsin.
KEEP = 128
MIN_SIGNS = 5
#: Dedektorun bundan zayif kutulari adlandirilmiyor, hicbir esik oraya inmiyor.
MIN_SCORE = 0.05
OTHER = "?"
#: Her adimda 48 levhanin yanina levha olmayan bu kadar yer konuyor.
EMPTY = 24

#: Aynadaki hali hangi levhadir. Listede olmayan aynalanmaz.
MIRROR = {
    "saga_donulmez": "sola_donulmez", "sola_donulmez": "saga_donulmez",
    "saga_mecburi": "sola_mecburi", "sola_mecburi": "saga_mecburi",
    "yol_ver": "yol_ver", "girisi_olmayan_yol": "girisi_olmayan_yol",
    "duraklama_park_yasak": "duraklama_park_yasak", "ileri_mecburi": "ileri_mecburi",
    "yaya_gecidi_uyari": "yaya_gecidi_uyari", "kasisli_yol": "kasisli_yol",
    "viraj": "viraj", "okul_gecidi": "okul_gecidi", "yaya_gecidi": "yaya_gecidi",
    "yandan_gidiniz": "yandan_gidiniz", "ileri_ve_yana_mecburi": "ileri_ve_yana_mecburi",
    "viraj_paneli": "viraj_paneli", "ana_yol": "ana_yol", "diger_uyari": "diger_uyari",
    "isikli_isaret_uyari": "isikli_isaret_uyari",
}


def read_image(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def cut(image: np.ndarray, box: np.ndarray, side: int = KEEP, pad: float | None = None) -> np.ndarray:
    """Kutunun ortasindan kare kirpma. Kadraj disi kenar pikseliyle doluyor."""
    if pad is None:
        pad = (1 + PAD) * KEEP / SIDE - 1          # saklanan kirpmada kayma payi da var
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box * (width, height, width, height)
    half = max(x2 - x1, y2 - y1, 4) * (1 + pad) / 2
    # Cikti pikselinin merkezi hangi kaynak pikselin merkezine dusuyor?
    step = ((np.arange(side) + 0.5) / side * 2 - 1) * half - 0.5
    grid = np.meshgrid(*((c + step).astype(np.float32) for c in ((x1 + x2) / 2, (y1 + y2) / 2)))
    shrink = 2 * half / side
    if shrink > 1.5:                                # kucultmeden once yumusat, yoksa kirilir
        blur = max(3, int(shrink) | 1)
        low = np.floor([x1 - half, y1 - half]).astype(int)
        high = np.ceil([x2 + half, y2 + half]).astype(int)
        left, top = np.clip(low, 0, [width - 1, height - 1])
        right, bottom = np.clip(high, 1, [width, height])
        part = cv2.GaussianBlur(image[top:bottom, left:right], (blur, blur), 0)
        return cv2.remap(part, grid[0] - np.float32(left), grid[1] - np.float32(top), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    return cv2.remap(image, *grid, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def gather() -> dict[str, np.ndarray]:
    """Butun kirpmalar: pikseller, sinif, levha, kat, elle mi takipten mi."""
    labels, names = read_labels(), read_classes()
    signs = {(r["frame"], int(r["box"])): int(r["sign"]) for r in read_csv(ROOT / "data" / "signs.csv")}
    folds = {r["frame"]: int(r["fold"]) for r in read_csv(ROOT / "data" / "folds.csv")}
    pixels, rows = [], []
    for frame, boxes in labels.items():
        if not signs_of(boxes):
            continue
        image = read_image(NATIVE / f"{frame}.jpg")
        for k in signs_of(boxes):
            kind, *box = boxes[k]
            pixels.append(cut(image, np.array(box)))
            rows.append((frame, k, kind, signs[frame, k], folds[frame], 1))
    views = defaultdict(list)
    for r in read_csv(ROOT / "data" / "tracks.csv"):
        if (r["origin"], int(r["box"])) in signs:
            views[r["frame"]].append(r)
    for name, group in sorted(views.items()):
        image = read_image(TRACKED / f"{name}.jpg")
        for r in group:
            origin, k = r["origin"], int(r["box"])
            pixels.append(cut(image, np.array([float(r[c]) for c in ("x1", "y1", "x2", "y2")])))
            rows.append((origin, k, labels[origin][k][0], signs[origin, k], folds[origin], 0))
    frame, box, kind, sign, fold, real = zip(*rows)
    return {"pixels": np.stack(pixels), "frame": np.array(frame), "box": np.array(box),
            "kind": np.array([names[k] for k in kind]), "sign": np.array(sign),
            "fold": np.array(fold), "real": np.array(real, bool)}


def empties() -> tuple[np.ndarray, np.ndarray]:
    """Denetimde "levha degil" denen yerler ve katlari. Bir etikete degen yer alinmiyor."""
    labels, places = read_labels(), defaultdict(list)
    for r in read_csv(ROOT / "data" / "audit.csv"):
        box = np.array([float(r[c]) for c in ("x1", "y1", "x2", "y2")])
        known = np.array([b[1:] for b in labels[r["frame"]]]).reshape(-1, 4)
        if r["decision"] == NOT_A_SIGN and not (len(known) and iou_matrix(box[None], known).any()):
            places[r["frame"]].append(box)
    folds = {r["frame"]: int(r["fold"]) for r in read_csv(ROOT / "data" / "folds.csv")}
    pixels, fold = [], []
    for frame, boxes in sorted(places.items()):
        image = read_image(NATIVE / f"{frame}.jpg")
        pixels += [cut(image, box) for box in boxes]
        fold += [folds[frame]] * len(boxes)
    return np.stack(pixels), np.array(fold)


def supported(data: dict) -> list[str]:
    """Yeterince ayri levhasi olan siniflar, `diger` haric."""
    signs = defaultdict(set)
    for kind, sign in zip(data["kind"], data["sign"]):
        signs[kind].add(sign)
    # numpy metni agirlik dosyasina girerse dosya baskasinda guvenli kipte acilmiyor.
    return sorted(str(k) for k, s in signs.items() if len(s) >= MIN_SIGNS and k != "diger")


def build(outputs: int, start: str | None = "IMAGENET1K_V1"):
    import torch
    from torchvision.models import mobilenet_v3_small

    model = mobilenet_v3_small(weights=start)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, outputs)
    return model


def load_model(path: Path):
    """Yayimlanan agirligi acar: (model, sinif adlari)."""
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build(len(saved["kinds"]) + 2, start=None)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v
                           for k, v in saved["state"].items()})
    return model.eval(), saved["kinds"]


def normal(batch):
    """uint8 BGR -> agin bekledigi olcek."""
    import torch

    x = batch[..., [2, 1, 0]].permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


def center(pixels: np.ndarray) -> np.ndarray:
    edge = (KEEP - SIDE) // 2
    return pixels[:, edge:edge + SIDE, edge:edge + SIDE]


def distort(pixels: np.ndarray, rng) -> np.ndarray:
    """Kaydirma, olcek, hafif donme, isik, bulaniklik, dusuk cozunurluk."""
    out = np.empty((len(pixels), SIDE, SIDE, 3), np.uint8)
    for i, image in enumerate(pixels):
        zoom = rng.uniform(0.85, 1.2)
        turn = cv2.getRotationMatrix2D((KEEP / 2, KEEP / 2), rng.uniform(-7, 7), zoom)
        turn[:, 2] += rng.uniform(-7, 7, 2) - (KEEP - SIDE) / 2
        turn[0] *= rng.uniform(0.85, 1.0)           # yandan bakis levhayi daraltir
        image = cv2.warpAffine(image, turn, (SIDE, SIDE), borderMode=cv2.BORDER_REPLICATE)
        if rng.random() < 0.4:                      # uzaktaki levha: az piksel
            small = int(rng.integers(16, 48))
            image = cv2.resize(cv2.resize(image, (small, small), interpolation=cv2.INTER_AREA),
                               (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
        light = image.astype(np.float32) * rng.uniform(0.45, 1.35) + rng.uniform(-20, 20)
        light = light * rng.uniform(0.9, 1.1, 3)
        out[i] = np.clip(light + rng.normal(0, rng.uniform(0, 7), light.shape), 0, 255)
    return out


def fit(data: dict, rows: np.ndarray, empty: np.ndarray, kinds: list[str], steps: int, seed: int = 0):
    """Verilen satirlarla egitir. Kullanilan son agirlik, en iyisi diye secim yok.

    Cikislar: siniflar, sonra `?`, en sonda "burada levha yok".
    """
    import torch

    torch.manual_seed(seed)
    rng, other = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    index = {k: i for i, k in enumerate(kinds)}
    index_of = lambda k: index.get(k, len(kinds))  # noqa: E731
    # Once sinif, sonra o sinifin bir levhasi, sonra levhanin bir gorunumu seciliyor.
    tree: dict[int, dict[int, list[tuple[int, bool]]]] = defaultdict(lambda: defaultdict(list))
    for i in rows:
        kind = str(data["kind"][i])
        tree[index_of(kind)][int(data["sign"][i])].append((i, False))
        if kind in MIRROR:
            tree[index_of(MIRROR[kind])][-int(data["sign"][i])].append((i, True))
    classes = sorted(tree)
    chance = np.array([np.sqrt(len(tree[c])) for c in classes])
    chance /= chance.sum()
    model = build(len(kinds) + 2)
    best = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    pace = torch.optim.lr_scheduler.OneCycleLR(best, 1e-3, total_steps=steps, pct_start=0.15)
    model.train()
    for _ in range(steps):
        picked, target = [], []
        for c in rng.choice(classes, 48, p=chance):
            sign = tree[c][list(tree[c])[rng.integers(len(tree[c]))]]
            i, flip = sign[rng.integers(len(sign))]
            picked.append(data["pixels"][i][:, ::-1] if flip else data["pixels"][i])
            target.append(c)
        for i in other.integers(0, len(empty), EMPTY):
            picked.append(empty[i][:, ::-1] if other.random() < 0.5 else empty[i])
            target.append(len(kinds) + 1)
        x = normal(torch.from_numpy(distort(np.stack(picked), rng)))
        loss = torch.nn.functional.cross_entropy(model(x), torch.tensor(target),
                                                 label_smoothing=0.05)
        best.zero_grad()
        loss.backward()
        best.step()
        pace.step()
    return model.eval()


def name_all(model, pixels: np.ndarray) -> np.ndarray:
    import torch

    with torch.inference_mode():
        parts = [torch.softmax(model(normal(torch.from_numpy(p))), 1).numpy()
                 for p in np.array_split(center(pixels), max(1, len(pixels) // 64))]
    return np.concatenate(parts)


def read(row: np.ndarray, kinds: list[str]) -> tuple[float, list[tuple[str, float]]]:
    """Modelin bir kutuya cevabi: orada levha olma olasiligi, levhaysa adlar olasilik sirasiyla."""
    sign = 1 - float(row[-1])
    chance = row[:-1] / max(sign, 1e-9)
    words = [*kinds, OTHER]
    return sign, [(words[i], float(chance[i])) for i in np.argsort(-chance)]


def crops_of(found: list[dict[str, str]]) -> np.ndarray:
    """Dedektorun kutularindan kirpmalar, verilen sirayla."""
    out, at = np.empty((len(found), KEEP, KEEP, 3), np.uint8), defaultdict(list)
    for i, r in enumerate(found):
        at[r["frame"]].append(i)
    for frame, places in at.items():
        image = read_image(NATIVE / f"{frame}.jpg")
        for i in places:
            out[i] = cut(image, np.array([float(found[i][c]) for c in ("x1", "y1", "x2", "y2")]))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--final", action="store_true",
                        help="Butun veriyle egit, weights/classifier.pt olarak birak")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args(argv)

    import torch

    torch.set_num_threads(args.threads)
    data = gather()
    kinds = supported(data)
    empty, empty_fold = empties()
    print(f"{int(data['real'].sum())} levha kutusu, {int((~data['real']).sum())} ek gorunum, "
          f"{len(empty)} levha olmayan yer, {len(kinds)} desteklenen sinif")
    everything = np.arange(len(data["kind"]))
    if args.final:
        model = fit(data, everything, empty, kinds, args.steps)
        target = ROOT / "weights" / "classifier.pt"
        target.parent.mkdir(exist_ok=True)
        # Yarim duyarlik dosyayi yariya indiriyor, cevaplari degistirmiyor.
        torch.save({"kinds": kinds, "state": {k: v.half() if v.is_floating_point() else v
                                              for k, v in model.state_dict().items()}}, target)
        print(f"butun veriyle egitildi -> {target}")
        return 0

    # Dedektorun buldugu kutulari da ayni katin modeli okuyor (bastan sona olcum).
    # Ikinci dosya ayni dedektor tarifinin onceki kosusu, sayinin ne kadar oynadigini gosteriyor.
    found = {name: [r for r in read_csv(RESULTS / f"{name}.csv") if float(r["score"]) >= MIN_SCORE]
             for name in ("detections", "previous_run") if (RESULTS / f"{name}.csv").is_file()}
    boxes = {name: crops_of(rows) for name, rows in found.items()}
    fold_of = {r["frame"]: int(r["fold"]) for r in read_csv(ROOT / "data" / "folds.csv")}

    out, answers = [], {name: [] for name in found}
    for fold in sorted(set(data["fold"].tolist())):
        started = time.perf_counter()
        model = fit(data, everything[data["fold"] != fold], empty[empty_fold != fold], kinds, args.steps)
        held = everything[(data["fold"] == fold) & data["real"]]
        for i, row in zip(held, name_all(model, data["pixels"][held])):
            _, (first, second, *_) = read(row, kinds)
            out.append((data["frame"][i], data["box"][i], data["kind"][i], first[0], f"{first[1]:.4f}",
                        second[0], f"{second[1]:.4f}"))
        for name, rows in found.items():
            mine = [i for i, r in enumerate(rows) if fold_of[r["frame"]] == fold]
            for i, row in zip(mine, name_all(model, boxes[name][mine])):
                sign, ((said, chance), *_) = read(row, kinds)
                answers[name].append((*rows[i].values(), f"{sign:.4f}", said, f"{chance:.4f}"))
        right = np.mean([r[3] == r[2] for r in out[-len(held):] if r[2] in kinds])
        refused = np.mean(name_all(model, empty[empty_fold == fold])[:, -1] > 0.5)
        print(f"kat {fold}: {len(held)} kutu, desteklenenlerde dogruluk {right:.3f}, levha olmayan yerde "
              f"'yok' {refused:.3f}, {(time.perf_counter() - started) / 60:.1f} dk", flush=True)
    write_csv(args.out / "names.csv",
              ("frame", "box", "class", "said", "chance", "second", "chance2"), sorted(out))
    for name, rows in answers.items():
        write_csv(args.out / f"named_{name}.csv",
                  ("frame", "x1", "y1", "x2", "y2", "score", "sign", "said", "chance"), sorted(rows))
    known = [r for r in out if r[2] in kinds]
    print(f"\n{len(known)} kutuda dogruluk {np.mean([r[3] == r[2] for r in known]):.3f}")
    print(Counter((str(r[2]), str(r[3])) for r in known if r[2] != r[3]).most_common(12))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
