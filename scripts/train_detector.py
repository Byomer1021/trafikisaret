"""Asama 1: sinif bagimsiz isaret dedektorunu egitir.

Bu model yalnizca "burada bir trafik isareti var" diyor. Sinif ayrimi kirpma
uzerinde calisan Asama 2 siniflandiricisina birakildi ve bunun sebebi veri
miktari: 280 kutu 25 sinifa bolununce sinif basina 11 ornek duser ve nadir
siniflar bire iner. Tek sinif olarak toplandiginda ayni 280 kutunun TAMAMI
dedektoru besliyor.

Cozunurluk tahmin edilmiyor, olculuyor
--------------------------------------
Kutu medyani 39x33 piksel. Girdi 640'a olceklenirse 1920 genislikteki karede
39 piksellik bir isaret agin girdisinde ~13 piksele iner - dedektorun
cozebilecegi sinirin kiyisi. `--sweep` birden fazla cozunurlukte egitip
sonuclari yan yana koyar.

Donanim: egitim CPU'da
----------------------
Bu makinedeki GTX 1080 surekli agir yuk altinda **uc kez** ekran baglantisini
dusurdu - ikisi otonomarac projesinde derinlik modeli calisirken, ucuncusu bu
egitimin ilk denemesinde. Uctuncude YOLO daha ilk epoch'u bitirmeden
"CUDA error: unknown error" ile durdu.

Bu yuzden varsayilan cihaz CPU. Olculdu: 68 sn/epoch (640 px, yolov8n,
207 egitim karesi), yani 60 epoch yaklasik bir saat. Yavas ama gozetimsiz
calisiyor ve makineyi yeniden baslatmak gerekmiyor. GPU denemek isteyen
`--device 0` verebilir; kartin durumu degismediyse dusmesi beklenir.

Kullanim:
    python scripts/train_detector.py
    python scripts/train_detector.py --sweep 640 960 1280
    python scripts/train_detector.py --imgsz 960 --epochs 150 --device cpu
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Kucuk veri setinde asiri uyum hizli gelir; erken durdurma sart.
DEFAULT_PATIENCE = 30


def archive_previous(run: Path) -> Path | None:
    """Onceki kosuyu arsive tasir ve klasoru bos birakir.

    Ultralytics `exist_ok=True` ile ayni klasore yaziyor ama TEMIZLEMIYOR.
    Zarar iki turlu: onceki kosunun agirliklari geri donulmez sekilde ezilir,
    ve ustune yazilmayan ciktilar (grafikler, karisiklik matrisi, eski
    train_batch gorselleri) yerinde kalip yeni kosuya aitmis gibi gorunur.
    Ikincisi daha sinsi - dosya tarihine bakmayan biri eski bir grafigi yeni
    sonuc sanir.

    Ayni kusurun bolme betiklerindeki hali gercekten zarar vermisti: 66 kare
    hem egitimde hem dogrulamada bulunmustu (bkz. tests/test_split.py). Burada
    bir kez de agirlik kaybedildi ve elle kurtarildi. Artik temizlenerek
    yaziliyor ve eski kosu atilmiyor, arsive kaldiriliyor.
    """
    if not run.exists():
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = run.parent / "_arsiv" / f"{run.name}_{stamp}"
    target.parent.mkdir(parents=True, exist_ok=True)
    run.rename(target)
    return target


def train_one(
    data: Path, imgsz: int, epochs: int, model_name: str, device: str,
    patience: int, run_name: str, batch: int = 8,
) -> dict:
    from ultralytics import YOLO

    arsiv = archive_previous(ROOT / "runs" / run_name)
    if arsiv:
        print(f"onceki kosu arsivlendi -> {arsiv.relative_to(ROOT)}")

    model = YOLO(model_name)
    started = time.perf_counter()
    model.train(
        data=str(data),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        patience=patience,
        device=device,
        project=str(ROOT / "runs"),
        name=run_name,
        exist_ok=True,
        verbose=False,
        plots=True,
        # Isaretler kucuk ve az sayida; agresif kirpma onlari tamamen
        # kadraj disina atabiliyor, o yuzden mozaik dusuruldu.
        mosaic=0.4,
        # Trafik isaretleri aynali degil - "sola donulmez" aynalanirsa
        # "saga donulmez" olur. Yatay cevirme KAPALI olmali.
        fliplr=0.0,
        flipud=0.0,
    )
    elapsed = time.perf_counter() - started

    metrics = model.val(data=str(data), imgsz=imgsz, device=device, verbose=False)
    return {
        "imgsz": imgsz,
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "dakika": elapsed / 60,
        "model": str(ROOT / "runs" / run_name / "weights" / "best.pt"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path,
                        default=ROOT / "data" / "dataset_agnostic" / "data.yaml")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--sweep", type=int, nargs="+", default=None,
                        help="Birden fazla cozunurlukte egitip karsilastir")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument(
        "--device", default="cpu",
        help="Varsayilan CPU - bu makinedeki GPU egitim yukunde uc kez dustu",
    )
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args(argv)

    if not args.data.is_file():
        raise SystemExit(
            f"Veri tanimi yok: {args.data}\n"
            f"Once: python scripts/split_dataset.py --agnostic --out data/dataset_agnostic"
        )

    sizes = args.sweep or [args.imgsz]
    results = []
    for imgsz in sizes:
        print(f"\n=== {imgsz} px, {args.model}, {args.epochs} epoch ===", flush=True)
        results.append(train_one(
            args.data, imgsz, args.epochs, args.model, args.device,
            args.patience, f"det_{imgsz}", args.batch,
        ))

    header = f"{'giris':>6} {'mAP50':>7} {'mAP50-95':>9} {'kesinlik':>9} {'duyarlik':>9} {'dakika':>7}"
    print("\n\nSONUCLAR")
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['imgsz']:>6} {r['mAP50']:>7.3f} {r['mAP50_95']:>9.3f} "
              f"{r['precision']:>9.3f} {r['recall']:>9.3f} {r['dakika']:>7.1f}")

    best = max(results, key=lambda r: r["mAP50"])
    print(f"\nEn iyi: {best['imgsz']} px, mAP50 {best['mAP50']:.3f}")
    print(f"Agirlik: {best['model']}")
    print("\nNot: dogrulama kumesi 58 kutu. Bu buyuklukte mAP'in birkac yuzde")
    print("puanlik farklari gurultu; yalnizca buyuk farklar anlamli sayilmali.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
