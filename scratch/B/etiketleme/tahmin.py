"""Etiketleme aracı için isteğe bağlı, tembel (lazy) model ön-tahmin modülü.

Sunucu açılışında PyTorch/OpenCV yüklemez; ilk tahmin isteğinde yüklenir.
Hiçbir dosyaya yazmaz, etiket kaydetmez. Onay her zaman kullanıcıdadır.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

VARSAYILAN_ADAYLAR = (
    "scratch/E/bulut_sonuc/en_iyi/best_model.pt",
    "scratch/E/gece2/karisik_s42/best_model.pt",
)


def varsayilan_model_bul(kok: str | Path) -> Path | None:
    kok = Path(kok)
    for rel in VARSAYILAN_ADAYLAR:
        p = kok / rel
        if p.is_file():
            return p
    return None


def _kisa_model_adi(kok: Path, model_yol: Path | None) -> str | None:
    if model_yol is None:
        return None
    try:
        return str(model_yol.relative_to(kok)).replace("\\", "/")
    except ValueError:
        return model_yol.name


def kirp_dar(cv2, np, im, kutu: dict, aci: int, pay: float = 0.12):
    """disa_aktar.py:kirp() + dar.py:daralt() ile birebir aynı ön-işleme."""
    x, y, w, h = int(round(kutu["x"])), int(round(kutu["y"])), int(round(kutu["w"])), int(round(kutu["h"]))
    k = int(round(max(w, h) * (1 + 2 * pay)))
    x0, y0 = int(round(x + w / 2 - k / 2)), int(round(y + h / 2 - k / 2))
    H, W = im.shape[:2]
    sol, ust, sag, alt = max(0, -x0), max(0, -y0), max(0, x0 + k - W), max(0, y0 + k - H)
    p = im[max(0, y0):min(H, y0 + k), max(0, x0):min(W, x0 + k)]
    if sol or ust or sag or alt:
        p = cv2.copyMakeBorder(p, ust, alt, sol, sag, cv2.BORDER_REPLICATE)
    p = np.ascontiguousarray(np.rot90(p, -(aci // 90)))

    dw, dh = w, h
    if aci in (90, 270):
        dw, dh = dh, dw
    n = p.shape[0]
    dw, dh = max(1, min(dw, n)), max(1, min(dh, n))
    cx0, cy0 = (n - dw) // 2, (n - dh) // 2
    ic = p[cy0:cy0 + dh, cx0:cx0 + dw]
    kenar = np.concatenate([ic[0], ic[-1], ic[:, 0], ic[:, -1]])
    renk = np.median(kenar, 0)
    out = np.full_like(p, 0)
    out[:] = renk.astype(np.uint8)
    out[cy0:cy0 + dh, cx0:cx0 + dw] = ic
    return out


class Tahminci:
    def __init__(self, kok: str | Path, model_yol: str | Path | None = None):
        self.kok = Path(kok).resolve()
        self.model_yol = Path(model_yol).resolve() if model_yol else None
        self._kilit = threading.Lock()
        self._yuklu = False
        self._arch: str | None = None
        self._model = None
        self._idx_to_sinif: dict[int, str] | None = None
        self._ortak = None
        self._torch = None
        self._cv2 = None
        self._np = None
        self._son_fid: str | None = None
        self._son_im = None

    def durum(self) -> dict:
        return {
            "hazir": bool(self.model_yol and self.model_yol.is_file()),
            "yuklu": self._yuklu,
            "model": _kisa_model_adi(self.kok, self.model_yol),
            "arch": self._arch,
        }

    def _yukle(self) -> None:
        if self._yuklu:
            return
        with self._kilit:
            if self._yuklu:
                return
            if not self.model_yol or not self.model_yol.is_file():
                raise FileNotFoundError("Tahmin modeli bulunamadı")
            import cv2
            import numpy as np
            import torch

            bulut_dir = str(self.kok / "scratch/E/bulut")
            if bulut_dir not in sys.path:
                sys.path.insert(0, bulut_dir)
            import ortak as O

            torch.set_num_threads(4)
            model, arch, _nc = O.model_yukle(self.model_yol, device="cpu")
            _, idx_to_sinif = O.sinif_yukle(self.kok)

            self._cv2 = cv2
            self._np = np
            self._torch = torch
            self._ortak = O
            self._model = model
            self._arch = arch
            self._idx_to_sinif = idx_to_sinif
            self._yuklu = True

    def gorsel_oku(self, fid: str, yol: Path):
        if self._son_fid == fid and self._son_im is not None:
            return self._son_im
        buf = self._np.fromfile(str(yol), self._np.uint8)
        im = self._cv2.imdecode(buf, self._cv2.IMREAD_COLOR | self._cv2.IMREAD_IGNORE_ORIENTATION)
        if im is None:
            raise FileNotFoundError(f"Görsel okunamadı: {yol}")
        self._son_fid = fid
        self._son_im = im
        return im

    def tahmin_et(self, fid: str, yol: str | Path, kutu: dict, aci: int = 0, topk: int = 5) -> dict:
        self._yukle()
        with self._kilit:
            im = self.gorsel_oku(fid, Path(yol))
            kirp = kirp_dar(self._cv2, self._np, im, kutu, aci)
            x = self._ortak.tensor(kirp).unsqueeze(0)
            with self._torch.inference_mode():
                probs = self._torch.softmax(self._model(x), dim=1)[0].numpy()
        en_iyiler = self._np.argsort(-probs)[:topk]
        liste = []
        for idx in en_iyiler:
            ad = self._idx_to_sinif[int(idx)]
            if ad == self._ortak.NEG_AD:
                ad = "harf_degil"
            liste.append({"id": ad, "olasilik": round(float(probs[int(idx)]), 4)})
        return {
            "model": _kisa_model_adi(self.kok, self.model_yol),
            "arch": self._arch,
            "top5": liste,
        }
