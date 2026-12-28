"""Bulut (Colab/Kaggle/Oracle) ve yerel ortak yardımcıları. Sabit yol içermez; kok parametresiyle çalışır."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

ORT = np.float32([0.485, 0.456, 0.406])
STD = np.float32([0.229, 0.224, 0.225])
NEG_AD = "invalid_hard_negative"
DISLANAN_ADLAR = {"okunamiyor", "okunamıyor", "emin_degil", "belirsiz", "okunamiyor_emin_degil"}
GECERSIZ_ADLARI = {NEG_AD, "harf_degil", "harf değil", "harf degil", "not_letter"}

DESTEKLENEN_MIMARILER = (
    "mobilenet_v2",
    "convnext_tiny",
    "efficientnet_v2_s",
    "swin_t",
    "resnet34",
)

# (max_lr, weight_decay, batch_size)
VARSAYILAN_HPARAM: dict[str, tuple[float, float, int]] = {
    "mobilenet_v2": (1e-3, 0.02, 64),
    "efficientnet_v2_s": (8e-4, 0.02, 48),
    "resnet34": (1e-3, 0.02, 64),
    "convnext_tiny": (3e-4, 0.05, 48),
    "swin_t": (2e-4, 0.05, 48),
}


def jl(p: str | Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def ac(p: str | Path, k: int = cv2.IMREAD_COLOR) -> np.ndarray:
    buf = np.fromfile(str(p), np.uint8)
    im = cv2.imdecode(buf, k)
    if im is None:
        raise FileNotFoundError(f"Görsel okunamadı: {p}")
    return im


def sinif_yukle(kok: str | Path) -> tuple[dict[str, int], dict[int, str]]:
    sema = json.loads((Path(kok) / "gokturk_labels_v1_locked.json").read_text(encoding="utf-8"))
    sinif_to_idx = {c["id"]: int(c["index"]) for c in sema["classes"]}
    idx_to_sinif = {v: k for k, v in sinif_to_idx.items()}
    neg_idx = len(sinif_to_idx)
    idx_to_sinif[neg_idx] = NEG_AD
    return sinif_to_idx, idx_to_sinif


def tensor(im: np.ndarray) -> torch.Tensor:
    interp = cv2.INTER_AREA if im.shape[0] > 224 else cv2.INTER_LINEAR
    im = cv2.cvtColor(cv2.resize(im, (224, 224), interpolation=interp), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(((im / np.float32(255) - ORT) / STD).transpose(2, 0, 1).copy())


def otsu_ikilile_bgr(im: np.ndarray) -> np.ndarray:
    """pipeline/05_evaluate.py içindeki otsu_ikilile ile birebir aynı mantık."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    kenar = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    yazi = g <= t if np.median(kenar) > t else g > t
    out = np.where(yazi, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


class Daraltici:
    """scratch/E/dar.py ile birebir aynı dar kırpma ve kenar medyan dolgusu."""

    def __init__(self, kok: str | Path, ayrinti_yol: str | Path | None = None):
        kok = Path(kok)
        self.kutu: dict[str, tuple[list[int], int]] = {}
        if ayrinti_yol is not None and Path(ayrinti_yol).is_file():
            kaynaklar = [Path(ayrinti_yol)]
        else:
            kaynaklar = [
                p for p in (
                    kok / "pipeline/data/real_holdout/ayrinti.jsonl",
                    kok / "pipeline/data/real/ayrinti.jsonl",
                ) if p.is_file()
            ]
        if not kaynaklar:
            raise FileNotFoundError(f"ayrinti.jsonl bulunamadı: {ayrinti_yol or kok}")
        for ap in kaynaklar:
            for r in jl(ap):
                self.kutu[r["file"]] = (r["kutu"], int(r["aci"]))

    def daralt(self, im: np.ndarray, ad: str) -> np.ndarray:
        if ad not in self.kutu:
            raise KeyError(f"ayrinti.jsonl içinde kırpıntı bulunamadı: {ad}")
        (x, y, w, h), aci = self.kutu[ad]
        if aci in (90, 270):
            w, h = h, w
        n = im.shape[0]
        w, h = min(int(w), n), min(int(h), n)
        x0, y0 = (n - w) // 2, (n - h) // 2
        ic = im[y0:y0 + h, x0:x0 + w]
        kenar = np.concatenate([ic[0], ic[-1], ic[:, 0], ic[:, -1]])
        renk = np.median(kenar, 0)
        out = np.full_like(im, 0)
        out[:] = renk.astype(np.uint8)
        out[y0:y0 + h, x0:x0 + w] = ic
        return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n == 0:
        return (None, None)
    p, d = k / n, 1.0 + z * z / n
    m = (p + z * z / (2.0 * n)) / d
    y = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return (max(0.0, m - y), min(1.0, m + y))


def sha256_dosya(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sonsuz_anahtarlar(state_dict: dict) -> list[str]:
    return [
        k for k, v in state_dict.items()
        if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all()
    ]


def kalici_yaz(nesne, yol: str | Path) -> str:
    """Diske indirip (fsync) geri okuma doğrulamasıyla atomik kaydeder; önceki .onceki olarak kalır."""
    yol = Path(yol)
    tmp = Path(str(yol) + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(nesne, f)
        f.flush()
        os.fsync(f.fileno())
    sha = sha256_dosya(tmp)
    # Geri okuma doğrulaması
    torch.load(tmp, map_location="cpu", weights_only=False)
    for e in ("", ".sha"):
        eski = Path(str(yol) + e)
        if eski.exists():
            os.replace(eski, Path(str(yol) + ".onceki" + e))
    os.replace(tmp, yol)
    with open(str(yol) + ".sha", "w", encoding="utf-8") as f:
        f.write(sha)
        f.flush()
        os.fsync(f.fileno())
    return sha


def kalici_oku(yol: str | Path, log=print):
    for y in (str(yol), str(yol) + ".onceki"):
        try:
            sha_dosya = Path(y + ".sha")
            if not Path(y).exists() or not sha_dosya.exists():
                continue
            if sha256_dosya(y) == sha_dosya.read_text(encoding="utf-8").strip():
                return torch.load(y, map_location="cpu", weights_only=False)
            log(f"kayit bozuk, atlandi: {y}")
        except FileNotFoundError:
            pass
        except Exception as h:
            log(f"kayit okunamadi: {y}: {h}")
    return None


def model_kur(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "mobilenet_v2":
        w = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.mobilenet_v2(weights=w)
        m.classifier[1] = nn.Linear(m.last_channel, num_classes)
        return m
    if arch == "convnext_tiny":
        w = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.convnext_tiny(weights=w)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
        return m
    if arch == "efficientnet_v2_s":
        w = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_v2_s(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    if arch == "swin_t":
        w = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.swin_t(weights=w)
        m.head = nn.Linear(m.head.in_features, num_classes)
        return m
    if arch == "resnet34":
        w = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet34(weights=w)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    raise ValueError(f"Desteklenmeyen mimari: {arch}. Seçenekler: {', '.join(DESTEKLENEN_MIMARILER)}")


def _arch_tahmin(yol: Path) -> str:
    d = yol.parent
    for ad in ("inference_config.json", "best.json"):
        p = d / ad
        if p.exists():
            try:
                cfg = json.loads(p.read_text(encoding="utf-8"))
                if cfg.get("arch") in DESTEKLENEN_MIMARILER:
                    return cfg["arch"]
            except Exception:
                pass
    return "mobilenet_v2"


def _sinif_sayisi_bul(sd: dict, arch: str) -> int:
    anahtar = {
        "mobilenet_v2": "classifier.1.weight",
        "convnext_tiny": "classifier.2.weight",
        "efficientnet_v2_s": "classifier.1.weight",
        "swin_t": "head.weight",
        "resnet34": "fc.weight",
    }[arch]
    if anahtar not in sd:
        raise KeyError(f"{arch} için sınıflandırıcı ağırlığı bulunamadı: {anahtar}")
    return int(sd[anahtar].shape[0])


def model_yukle(yol: str | Path, device: str | torch.device = "cpu", arch: str | None = None) -> tuple[nn.Module, str, int]:
    yol = Path(yol)
    arch = arch or _arch_tahmin(yol)
    sd = torch.load(yol, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    kotu = sonsuz_anahtarlar(sd)
    if kotu:
        raise ValueError(f"Ağırlıkta sonlu olmayan tensörler ({yol}): {kotu[:5]}")
    num_classes = _sinif_sayisi_bul(sd, arch)
    if num_classes not in (38, 39):
        raise ValueError(f"Beklenmeyen sınıf sayısı: {num_classes} ({yol})")
    m = model_kur(arch, num_classes, pretrained=False)
    m.load_state_dict(sd)
    m.to(device)
    m.eval()
    return m, arch, num_classes


def cihaz_sec(istek: str = "auto") -> torch.device:
    if istek == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if istek == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA istendi ama kullanılabilir GPU yok.")
    return torch.device(istek)
