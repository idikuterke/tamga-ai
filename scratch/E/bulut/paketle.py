"""Colab, Kaggle ve Oracle GPU eğitimi için tek komutluk zip paketi üretici."""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import zipfile
from pathlib import Path

GORSEL_UZANTI = {".png", ".jpg", ".jpeg", ".webp"}


def dosya_ekle(zf: zipfile.ZipFile, kok: Path, rel: str, sayac: dict[str, int], grup: str) -> None:
    p = kok / rel
    if not p.exists():
        raise FileNotFoundError(f"Paketlenecek dosya bulunamadı: {p}")
    arc = rel.replace("\\", "/")
    ct = zipfile.ZIP_STORED if p.suffix.lower() in GORSEL_UZANTI else zipfile.ZIP_DEFLATED
    zf.write(p, arcname=arc, compress_type=ct)
    sayac[grup] = sayac.get(grup, 0) + 1


def klasor_ekle(zf: zipfile.ZipFile, kok: Path, rel_dir: str, sayac: dict[str, int], grup: str, filtre=None) -> None:
    d = kok / rel_dir
    if not d.exists():
        raise FileNotFoundError(f"Paketlenecek klasör bulunamadı: {d}")
    for p in sorted(d.rglob("*")):
        if not p.is_file():
            continue
        if filtre and not filtre(p):
            continue
        rel = str(p.relative_to(kok))
        dosya_ekle(zf, kok, rel, sayac, grup)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    bulut_dir = Path(__file__).resolve().parent
    varsayilan_kok = bulut_dir.parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--kok", default=str(varsayilan_kok))
    ap.add_argument("--out", default=str(bulut_dir / "gokturk_bulut_paket.zip"))
    ap.add_argument("--holdout_yok", action="store_true", help="Holdout klasörlerini pakete alma")
    a = ap.parse_args()

    kok = Path(a.kok).resolve()
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out) + ".tmp")

    sayac: dict[str, int] = {}
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
        # Kilitli şema ve temel pipeline kodları
        for rel in (
            "gokturk_labels_v1_locked.json",
            "pipeline/04_train_classifier.py",
            "pipeline/05_evaluate.py",
            "pipeline/data/real_holdout/ayrinti.jsonl",
            "scratch/E/bulut/ortak.py",
            "scratch/E/bulut/egit_gpu.py",
            "scratch/E/bulut/olc_bulut.py",
        ):
            dosya_ekle(zf, kok, rel, sayac, "cekirdek")

        # Sentetik eğitim verileri
        klasor_ekle(zf, kok, "pipeline/data/dataset", sayac, "dataset", filtre=lambda p: p.suffix.lower() in {".jsonl", ".json"})
        klasor_ekle(zf, kok, "pipeline/data/clean", sayac, "clean")
        klasor_ekle(zf, kok, "pipeline/data/augmented", sayac, "augmented")
        klasor_ekle(zf, kok, "pipeline/data/negatives", sayac, "negatives")

        # Gerçek eğitim ve doğrulama
        klasor_ekle(zf, kok, "scratch/E/veri/egitim", sayac, "gercek_egitim")
        klasor_ekle(zf, kok, "scratch/E/veri/dogrulama", sayac, "gercek_dogrulama")

        # Holdout (Han onayladı; --holdout_yok ile kapatılabilir)
        holdout_dahil = not a.holdout_yok
        if holdout_dahil:
            klasor_ekle(zf, kok, "scratch/E/veri/holdout_ayni_yazma", sayac, "holdout_ayni_yazma")
            klasor_ekle(zf, kok, "scratch/E/veri/holdout_yeni_kaynak", sayac, "holdout_yeni_kaynak")

        manifest = {
            "olusturma": datetime.datetime.now().isoformat(timespec="seconds"),
            "holdout_dahil": holdout_dahil,
            "dosya_sayilari": sayac,
            "toplam_dosya": sum(sayac.values()),
        }
        zf.writestr("paket_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2), compress_type=zipfile.ZIP_DEFLATED)

    tmp.replace(out)
    mb = out.stat().st_size / (1024 * 1024)
    print(f"[OK] Paket hazır: {out}")
    print(f"Boyut: {mb:.2f} MB | Toplam dosya: {sum(sayac.values())} | Holdout dahil: {holdout_dahil}")
    for k, v in sayac.items():
        print(f"  - {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
