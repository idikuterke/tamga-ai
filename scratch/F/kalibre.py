"""Faz 4: Yalnızca doğrulama seti üzerinde sıcaklık ölçekleme (Temperature Scaling) kalibrasyonu.

Holdout verisine KESİNLİKLE bakmaz. ``scratch/E/veri_faz2/dogrulama/labels.jsonl``
üzerinde NLL (cross-entropy) değerini en küçükleyen tek skaler sıcaklık ``T`` bulur ve
modelin yanına ``kalibrasyon.json`` olarak kaydeder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

KOK_VARSAYILAN = Path(r"C:\Users\pc\gokturk_studio")


def _sha256(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def ece_hesapla(probs, targets, n_bins: int = 10) -> float:
    """10-kutulu Beklenen Kalibrasyon Hatası (ECE)."""
    import numpy as np

    probs = np.asarray(probs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == targets).astype(np.float64)
    n = len(targets)
    if n == 0:
        return 0.0

    ece = 0.0
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        if i == 0:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs > lo) & (confs <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(accs[mask].mean()) - float(confs[mask].mean()))
    return float(ece)


def sicaklik_optimize_et(logits, targets, t_min: float = 0.25, t_max: float = 6.0) -> dict:
    """Verilen ham ``logits`` (N, C) ve ``targets`` (N,) üzerinde en iyi skaler ``T``'yi bulur.

    Deterministik kaba ızgara + altın oran araması (golden-section search).
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    if not isinstance(logits, torch.Tensor):
        logits = torch.tensor(np.asarray(logits), dtype=torch.float32)
    else:
        logits = logits.detach().float().cpu()
    if not isinstance(targets, torch.Tensor):
        targets = torch.tensor(np.asarray(targets), dtype=torch.long)
    else:
        targets = targets.detach().long().cpu()

    def _nll(t: float) -> float:
        return float(F.cross_entropy(logits / t, targets).item())

    # 1. Kaba ızgara (log ölçekli 120 nokta)
    log_lo, log_hi = math.log(t_min), math.log(t_max)
    izgara = [math.exp(log_lo + (log_hi - log_lo) * i / 119.0) for i in range(120)]
    en_iyi_i = min(range(len(izgara)), key=lambda i: _nll(izgara[i]))

    a = izgara[max(0, en_iyi_i - 1)]
    b = izgara[min(len(izgara) - 1, en_iyi_i + 1)]

    # 2. Altın oran araması
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    inv_phi = 1.0 / phi
    c = b - (b - a) * inv_phi
    d = a + (b - a) * inv_phi
    fc, fd = _nll(c), _nll(d)
    for _ in range(40):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - (b - a) * inv_phi
            fc = _nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + (b - a) * inv_phi
            fd = _nll(d)

    t_opt = 0.5 * (a + b)
    nll_once = _nll(1.0)
    nll_sonra = _nll(t_opt)
    p_once = torch.softmax(logits, dim=1).numpy()
    p_sonra = torch.softmax(logits / t_opt, dim=1).numpy()
    y_np = targets.numpy()
    ece_once = ece_hesapla(p_once, y_np)
    ece_sonra = ece_hesapla(p_sonra, y_np)

    return {
        "temperature": round(float(t_opt), 4),
        "val_n": int(len(y_np)),
        "nll_before": round(float(nll_once), 4),
        "nll_after": round(float(nll_sonra), 4),
        "ece_before": round(float(ece_once), 4),
        "ece_after": round(float(ece_sonra), 4),
    }


def model_kalibre_et(model_yol: Path, kok: Path = KOK_VARSAYILAN, cikti_yol: Path | None = None) -> dict:
    bulut_dir = str(kok / "scratch" / "E" / "bulut")
    if bulut_dir not in sys.path:
        sys.path.insert(0, bulut_dir)

    import torch
    import ortak as O

    torch.set_num_threads(4)
    model_yol = Path(model_yol).resolve()
    val_dir = kok / "scratch" / "E" / "veri_faz2" / "dogrulama"
    ayrinti_yol = kok / "scratch" / "E" / "veri_faz2" / "ayrinti.jsonl"
    labels = O.jl(val_dir / "labels.jsonl")
    daraltici = O.Daraltici(kok, ayrinti_yol=ayrinti_yol)

    sinif_to_idx, _idx_to_sinif = O.sinif_yukle(kok)
    model, arch, _nc = O.model_yukle(model_yol, device="cpu")

    tensorler = []
    hedefler = []
    for r in labels:
        ad = r["file"]
        lbl = r["label"]
        if lbl in ("harf_degil", "harf değil"):
            lbl = O.NEG_AD
        if lbl not in sinif_to_idx:
            continue
        im_yol = val_dir / "images" / ad
        if not im_yol.is_file():
            continue
        im = O.ac(im_yol)
        im_dar = daraltici.daralt(im, ad)
        tensorler.append(O.tensor(im_dar))
        hedefler.append(sinif_to_idx[lbl])

    if not tensorler:
        raise RuntimeError(f"Doğrulama setinde kullanılabilir örnek bulunamadı: {val_dir}")

    logits_list = []
    with torch.inference_mode():
        for i in range(0, len(tensorler), 32):
            batch = torch.stack(tensorler[i : i + 32], dim=0)
            logits_list.append(model(batch))
    logits = torch.cat(logits_list, dim=0)
    targets = torch.tensor(hedefler, dtype=torch.long)

    sonuc = sicaklik_optimize_et(logits, targets)
    sonuc.update({
        "arch": arch,
        "sha256": _sha256(model_yol),
        "val_split": "scratch/E/veri_faz2/dogrulama",
        "crop": "dar",
    })

    hedef = Path(cikti_yol) if cikti_yol else (model_yol.parent / "kalibrasyon.json")
    hedef.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[OK] {model_yol.parent.name} ({arch}) | T={sonuc['temperature']:.4f} | "
        f"NLL {sonuc['nll_before']:.4f}→{sonuc['nll_after']:.4f} | "
        f"ECE {sonuc['ece_before']:.4f}→{sonuc['ece_after']:.4f} | n={sonuc['val_n']} -> {hedef}"
    )
    return sonuc


def main() -> None:
    p = argparse.ArgumentParser(description="Doğrulama seti sıcaklık kalibrasyonu")
    p.add_argument("--model", required=True, help="best_model.pt yolu")
    p.add_argument("--kok", default=str(KOK_VARSAYILAN), help="gokturk_studio kök dizini")
    p.add_argument("--cikti", default=None, help="kalibrasyon.json çıktı yolu")
    args = p.parse_args()
    model_kalibre_et(Path(args.model), Path(args.kok), Path(args.cikti) if args.cikti else None)


if __name__ == "__main__":
    main()
