"""Faz 2 + Faz 3 bulut paketi (Colab & Kaggle) üretici."""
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
        raise FileNotFoundError(f"Paketlenecek dosya yok: {p}")
    arc = rel.replace("\\", "/")
    ct = zipfile.ZIP_STORED if p.suffix.lower() in GORSEL_UZANTI else zipfile.ZIP_DEFLATED
    zf.write(p, arcname=arc, compress_type=ct)
    sayac[grup] = sayac.get(grup, 0) + 1


def klasor_ekle(zf: zipfile.ZipFile, kok: Path, rel_dir: str, sayac: dict[str, int], grup: str, filtre=None) -> None:
    d = kok / rel_dir
    if not d.exists():
        raise FileNotFoundError(f"Paketlenecek klasör yok: {d}")
    for p in sorted(d.rglob("*")):
        if not p.is_file():
            continue
        if filtre and not filtre(p):
            continue
        dosya_ekle(zf, kok, str(p.relative_to(kok)), sayac, grup)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    bulut_dir = Path(__file__).resolve().parent
    kok = bulut_dir.parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(bulut_dir / "gokturk_bulut_paket_faz2.zip"))
    a = ap.parse_args()

    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out) + ".tmp")

    sayac: dict[str, int] = {}
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
        for rel in (
            "gokturk_labels_v1_locked.json",
            "pipeline/04_train_classifier.py",
            "pipeline/05_evaluate.py",
            "scratch/E/bulut/ortak.py",
            "scratch/E/bulut/egit_gpu.py",
            "scratch/E/bulut/olc_bulut.py",
            "scratch/E/veri_faz2/ayrinti.jsonl",
        ):
            dosya_ekle(zf, kok, rel, sayac, "cekirdek")

        klasor_ekle(zf, kok, "pipeline/data/dataset", sayac, "dataset", filtre=lambda p: p.suffix.lower() in {".jsonl", ".json"})
        klasor_ekle(zf, kok, "pipeline/data/clean", sayac, "clean")
        klasor_ekle(zf, kok, "pipeline/data/augmented", sayac, "augmented")
        klasor_ekle(zf, kok, "pipeline/data/negatives", sayac, "negatives")

        for sub in ("egitim", "dogrulama", "holdout_yeni_kaynak", "holdout_ayni_yazma", "holdout_yeni_tas", "yolo_det"):
            klasor_ekle(zf, kok, f"scratch/E/veri_faz2/{sub}", sayac, f"faz2_{sub}")

        manifest = {
            "surum": "faz2_faz3",
            "olusturma": datetime.datetime.now().isoformat(timespec="seconds"),
            "dosya_sayilari": sayac,
            "toplam_dosya": sum(sayac.values()),
        }
        zf.writestr("paket_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2), compress_type=zipfile.ZIP_DEFLATED)

    tmp.replace(out)
    mb = out.stat().st_size / (1024 * 1024)
    print(f"[OK] Faz 2+3 paketi hazır: {out}")
    print(f"Boyut: {mb:.2f} MB | Toplam dosya: {sum(sayac.values())}")
    for k, v in sayac.items():
        print(f"  - {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
