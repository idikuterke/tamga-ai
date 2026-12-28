"""Faz 1: Colab/Kaggle/Oracle GPU için çoklu mimarili, kopmaya dayanıklı Göktürkçe harf eğitimi.

scratch/E/egit.py ile aynı sentetik + gerçek karışımı kullanır (%48 sentetik, %32 gerçek,
%8 eski sentetik, %12 "harf değil"). Holdout klasörlerini ASLA okumaz. Yatay/dikey ayna (flip) yoktur.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ortak as O

N = 160
cv2.setNumThreads(1)


def _worker_init(_worker_id: int) -> None:
    cv2.setNumThreads(1)


def tohum_ayarla(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maske(p: Path) -> np.ndarray:
    m = 255 - O.ac(p, cv2.IMREAD_GRAYSCALE)
    y, x = np.where(m > 60)
    return m[y.min():y.max() + 1, x.min():x.max() + 1]


def gurultu(r: np.random.Generator, olcekler) -> np.ndarray:
    z = np.zeros((N, N), np.float32)
    for o in olcekler:
        k = max(2, int(N / o))
        z += cv2.resize(r.standard_normal((k, k)).astype(np.float32), (N, N), interpolation=cv2.INTER_CUBIC) * r.uniform(.3, 1)
    return z / (z.std() + 1e-6)


def zemin(r: np.random.Generator):
    renk = np.float32([[150, 200, 220], [130, 180, 205], [150, 150, 150], [95, 90, 85], [95, 115, 160], [190, 190, 190], [60, 60, 65]])[r.integers(7)] + r.normal(0, 14, 3)
    tas = r.random() < .6
    z = gurultu(r, (40, 15, 5, 2, 1.2) if tas else (80, 30, 8)) * (r.uniform(6, 34) if tas else r.uniform(2, 11))
    if tas and r.random() < .5:
        z += (gurultu(r, (3, 1.5)) > r.uniform(1.2, 2.2)) * r.uniform(-90, 90)
    g = np.linspace(-1, 1, N, dtype=np.float32) * r.uniform(-20, 20)
    return renk + (z + (g if r.random() < .5 else g[:, None]))[..., None], tas


def yerlestir(t: np.ndarray, m: np.ndarray, cx: float, cy: float, boy: float, r: np.random.Generator) -> None:
    h, w = m.shape
    o = boy / max(h, w)
    a, e, sx = np.deg2rad(r.normal(0, 5)), r.normal(0, .1), r.uniform(.82, 1.2)
    A = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.float32([[sx, e], [0, 1]]) * o
    M = np.column_stack([A, np.float32([cx, cy]) - A @ np.float32([w / 2, h / 2])])
    if o < .7:
        s = max(1, int(1 / o))
        m = cv2.blur(m, (s, s))
    np.maximum(t, cv2.warpAffine(m, M, (N, N), flags=cv2.INTER_LINEAR), out=t)


def bozul(r: np.random.Generator, t: np.ndarray) -> np.ndarray:
    k = int(r.integers(1, 6))
    if r.random() < .35:
        t = cv2.dilate(t, np.ones((k, k), np.uint8))
    elif r.random() < .35:
        t = cv2.erode(t, np.ones((min(k, 3),) * 2, np.uint8))
    if r.random() < .6:
        dx, dy = (cv2.GaussianBlur(r.uniform(-1, 1, (N, N)).astype(np.float32), (0, 0), s) * s * r.uniform(1, 5) for s in (9, 9))
        gx, gy = np.meshgrid(np.arange(N, dtype=np.float32), np.arange(N, dtype=np.float32))
        t = cv2.remap(t, gx + dx, gy + dy, cv2.INTER_LINEAR)
    return t


def sentetik(r: np.random.Generator, ana, komsu, ayrac: bool = False) -> np.ndarray:
    t = np.zeros((N, N), np.uint8)
    boy = N * r.uniform(.66, .86)
    cx, cy = N / 2 + r.normal(0, 4), N / 2 + r.normal(0, 4)
    yari = 0
    if ana is not None:
        yerlestir(t, ana, cx, cy, boy, r)
        yari = boy * min(1, ana.shape[1] / max(ana.shape)) / 2
    if ayrac:
        if r.random() < .5:
            for s in (-1, 1):
                cv2.circle(t, (int(cx), int(cy + s * N * r.uniform(.13, .28))), int(r.integers(6, 17)), 255, -1)
            yari = 16
        else:
            yari = r.uniform(35, 58)
            cv2.ellipse(t, (int(cx), int(cy)), (int(yari), int(yari * r.uniform(.7, 1))), 0, 0, 360, 255, int(r.integers(8, 24)))
    for s in (-1, 1):
        u = r.random()
        if u < .6:
            m = komsu()
            w = boy * m.shape[1] / max(m.shape)
            yerlestir(t, m, cx + s * (yari + w / 2 + N * r.uniform(.05, .2)), cy + r.normal(0, 7), boy * r.uniform(.85, 1.1), r)
        elif u < .75:
            x = int(cx + s * (yari + N * r.uniform(.1, .2)))
            for q in (-1, 1):
                cv2.circle(t, (x, int(cy + q * N * .17)), int(r.integers(5, 11)), 255, -1)
    if r.random() < .25:
        cv2.line(t, (0, int(N * r.uniform(.9, .99))), (N, int(N * r.uniform(.9, .99))), 255, int(r.integers(1, 5)))
    t = bozul(r, t)
    z, tas = zemin(r)
    a = cv2.GaussianBlur(t, (0, 0), r.uniform(.6, 2.2)).astype(np.float32) / 255
    if r.random() < .7:
        a = a * np.clip(1 + gurultu(r, (12, 3)) * r.uniform(.05, .4), 0, 1.15)
    a = np.clip(a, 0, 1)
    if tas and r.random() < .55:
        b = cv2.GaussianBlur(a, (0, 0), r.uniform(1, 2.5))
        ac_ = r.uniform(0, 2 * np.pi)
        kb = cv2.Sobel(b, cv2.CV_32F, 1, 0) * np.cos(ac_) + cv2.Sobel(b, cv2.CV_32F, 0, 1) * np.sin(ac_)
        im = z + (kb * r.uniform(30, 110) + a * r.uniform(-55, 55))[..., None]
    else:
        fark = r.uniform(35, 150) * (1 if tas and r.random() < .5 else -1)
        im = z * (1 - a[..., None] * .75) + a[..., None] * .75 * np.clip(z.mean((0, 1)) + fark + r.normal(0, 8, 3), 0, 255)
    return np.clip(im, 0, 255).astype(np.uint8)


def foto_boz(r: np.random.Generator, im: np.ndarray) -> np.ndarray:
    h = im.shape[0]
    if r.random() < .8:
        M = cv2.getRotationMatrix2D((h / 2, h / 2), r.normal(0, 4), r.uniform(.9, 1.15))
        M[:, 2] += r.normal(0, .03 * h, 2)
        M[0, 1] += r.normal(0, .06)
        im = cv2.warpAffine(im, M, (h, h), borderMode=cv2.BORDER_REPLICATE)
    if r.random() < .5:
        k = int(r.integers(22, 90))
        im = cv2.resize(im, (k, k), interpolation=cv2.INTER_AREA)
    f = im.astype(np.float32)
    o = f.mean()
    f = (f - o) * r.uniform(.55, 1.5) + o + r.normal(0, 18)
    f *= r.uniform(.88, 1.12, 3).astype(np.float32)
    f += r.normal(0, r.uniform(0, 9), f.shape)
    if r.random() < .15:
        f = 255 - f
    if r.random() < .3:
        f[:] = f.mean(2, keepdims=True)
    im = np.clip(f, 0, 255).astype(np.uint8)
    if r.random() < .4:
        im = cv2.imdecode(cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), int(r.integers(30, 90))])[1], cv2.IMREAD_COLOR)
    if r.random() < .15:
        im = O.otsu_ikilile_bgr(im)
    return im


class Karisik(Dataset):
    """Her epoch taze örnek: %48 sentetik harf, %32 gerçek harf, %8 eski sentetik set, %12 'harf değil'."""

    def __init__(self, kok: Path, adet: int, seed: int, gercek: bool = True, veri_dir: str = "scratch/E/veri"):
        self.adet, self.seed, self.epoch, self.gercek = adet, seed, 0, gercek
        P = kok / "pipeline"
        V = kok / veri_dir
        sinif_to_idx, _ = O.sinif_yukle(kok)
        self.neg_idx = len(sinif_to_idx)
        daraltici = O.Daraltici(kok, V / "ayrinti.jsonl")

        eski = O.jl(P / "data/dataset/train.jsonl")
        self.eski = [(P / r["file"].replace("\\", "/"), sinif_to_idx[r["class_id"]]) for r in eski]
        self.temiz: dict[int, list[np.ndarray]] = {}
        for r in eski:
            if r["source"] == "clean":
                self.temiz.setdefault(sinif_to_idx[r["class_id"]], []).append(maske(P / r["file"].replace("\\", "/")))
        assert len(self.temiz) == self.neg_idx, f"Beklenen {self.neg_idx} temiz sınıf, bulunan {len(self.temiz)}"
        self.hepsi = [m for l in self.temiz.values() for m in l]

        n = sorted((P / "data/negatives").glob("*.png"))
        self.neg = n[:int(len(n) * .85)]

        self.g: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        self.gneg: list[tuple[np.ndarray, np.ndarray]] = []
        for r in O.jl(V / "egitim/labels.jsonl"):
            im = O.ac(V / "egitim/images" / r["file"])
            dar_im = daraltici.daralt(im, r["file"])
            if r["label"] in sinif_to_idx:
                self.g.setdefault(sinif_to_idx[r["label"]], []).append((im, dar_im))
            else:
                self.gneg.append((im, dar_im))
        self.gs = sorted(self.g)
        w = np.sqrt([len(self.g[s]) for s in self.gs])
        self.gp = w / w.sum()

    def __len__(self) -> int:
        return self.adet

    def ornek(self, i: int):
        r = np.random.default_rng([self.seed, self.epoch, i])
        sec = lambda l: l[int(r.integers(len(l)))]
        komsu = lambda: sec(self.hepsi)
        u = r.random()
        if not self.gercek and .48 <= u < .80:
            u = r.uniform(0, .48)
        if u < .48:
            s = int(r.integers(self.neg_idx))
            return foto_boz(r, sentetik(r, sec(self.temiz[s]), komsu)), s
        if u < .80:
            s = int(r.choice(self.gs, p=self.gp))
            return foto_boz(r, sec(self.g[s])[int(r.integers(2))]), s
        if u < .88:
            y, s = sec(self.eski)
            return O.ac(y), s
        v = r.random()
        if v < .35:
            return O.ac(sec(self.neg)), self.neg_idx
        if v < .65 and self.gercek:
            return foto_boz(r, sec(self.gneg)[int(r.integers(2))]), self.neg_idx
        return foto_boz(r, sentetik(r, None, komsu, ayrac=v < .9)), self.neg_idx

    def __getitem__(self, i: int):
        im, s = self.ornek(i)
        return O.tensor(im), s


class Sabit(Dataset):
    def __init__(self, items: list[tuple[Path, int]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        return O.tensor(O.ac(self.items[i][0])), self.items[i][1]


def degerlendir(model, loader, criterion, device: torch.device, use_amp: bool):
    model.eval()
    dogru = toplam = 0
    kayip = 0.0
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=(device.type == "cuda"))
            y = y.to(device, non_blocking=(device.type == "cuda"))
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            kayip += loss.item() * x.size(0)
            dogru += (out.argmax(1) == y).sum().item()
            toplam += x.size(0)
    return dogru / max(toplam, 1), kayip / max(toplam, 1)


def opt_cihaza_tasi(opt: torch.optim.Optimizer, device: torch.device) -> None:
    for state in opt.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device)


def cpu_state_dict(model: torch.nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def main() -> int:
    varsayilan_kok = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser()
    p.add_argument("--kok", default=str(varsayilan_kok), help="Proje/paket kök klasörü")
    p.add_argument("--veri_dir", default="scratch/E/veri", help="Gerçek veri klasörü (egitim/, dogrulama/, ayrinti.jsonl)")
    p.add_argument("--out", required=True, help="Çıktı klasörü (Drive/working)")
    p.add_argument("--arch", default="mobilenet_v2", choices=O.DESTEKLENEN_MIMARILER)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--adet", type=int, default=6000)
    p.add_argument("--batch_size", type=int, default=0, help="0 = mimari varsayılanı")
    p.add_argument("--max_lr", type=float, default=0.0, help="0 = mimari varsayılanı")
    p.add_argument("--wd", type=float, default=-1.0, help="<0 = mimari varsayılanı")
    p.add_argument("--isci", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--gercek_yok", action="store_true")
    p.add_argument("--bitis", type=float, default=1e18, help="Unix zaman sınırı")
    a = p.parse_args()

    kok = Path(a.kok).resolve()
    out = Path(a.out)
    if (out / "TAMAM").exists():
        print(f"zaten tamam: {out}")
        return 0
    if (out / "best_model.pt").exists() and not list(out.glob("devam.pt*")):
        sys.exit(f"HATA: {out} içinde başka model var, üzerine yazılmaz")
    out.mkdir(parents=True, exist_ok=True)

    def log(m: str) -> None:
        print(m, flush=True)
        with open(out / "train_log.txt", "a", encoding="utf-8") as f:
            f.write(m + "\n")

    device = O.cihaz_sec(a.device)
    use_cuda = device.type == "cuda"
    use_amp = use_cuda and not a.no_amp
    if use_cuda:
        torch.backends.cudnn.benchmark = True

    def_lr, def_wd, def_bs = O.VARSAYILAN_HPARAM[a.arch]
    max_lr = a.max_lr if a.max_lr > 0 else def_lr
    wd = a.wd if a.wd >= 0 else def_wd
    batch_size = a.batch_size if a.batch_size > 0 else def_bs

    tohum_ayarla(a.seed)
    sinif_to_idx, idx_to_sinif = O.sinif_yukle(kok)
    neg_idx = len(sinif_to_idx)
    num_classes = neg_idx + 1

    ds = Karisik(kok, a.adet, a.seed, not a.gercek_yok, veri_dir=a.veri_dir)
    V = kok / a.veri_dir
    P = kok / "pipeline"
    val_items = [(V / "dogrulama/images" / r["file"], sinif_to_idx.get(r["label"], neg_idx)) for r in O.jl(V / "dogrulama/labels.jsonl")]
    sval_items = [(P / r["file"].replace("\\", "/"), sinif_to_idx[r["class_id"]]) for r in O.jl(P / "data/dataset/val.jsonl")][::4]
    vl = DataLoader(Sabit(val_items), batch_size=64, shuffle=False, num_workers=0, pin_memory=use_cuda)
    svl = DataLoader(Sabit(sval_items), batch_size=64, shuffle=False, num_workers=0, pin_memory=use_cuda)

    gpu_ad = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    log(
        f"arch={a.arch} device={device} ({gpu_ad}) amp={use_amp} epochs={a.epochs} adet={a.adet} "
        f"bs={batch_size} max_lr={max_lr} wd={wd} seed={a.seed} isci={a.isci} pretrained={not a.no_pretrained} "
        f"gercek_harf={sum(map(len, ds.g.values()))}/{len(ds.gs)} sinif gneg={len(ds.gneg)} "
        f"dogrulama={len(val_items)} sentetik_dog={len(sval_items)}"
    )

    model = O.model_kur(a.arch, num_classes, pretrained=not a.no_pretrained).to(device)
    adim_sayisi = math.ceil(a.adet / batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=max_lr / 2.0, weight_decay=wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=max_lr, total_steps=adim_sayisi * a.epochs + 1, pct_start=0.15
    )
    crit = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Çıkarım sözleşme dosyaları (eğitim başında da yazılsın)
    (out / "idx_to_class.json").write_text(
        json.dumps({str(k): v for k, v in sorted(idx_to_sinif.items())}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out / "inference_config.json").write_text(
        json.dumps(
            {
                "arch": a.arch,
                "conf_threshold": 0.6,
                "num_classes": num_classes,
                "has_hard_negative_class": True,
                "image_size": 224,
                "normalize_mean": O.ORT.tolist(),
                "normalize_std": O.STD.tolist(),
                "seed": a.seed,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    eniyi = None
    gecmis: list[dict] = []
    atlanan_toplam = 0
    bas = 1
    sure = 0.0
    t0 = time.time()
    kod = 0

    k = O.kalici_oku(out / "devam.pt", log)
    if k:
        model.load_state_dict(k["model"])
        opt.load_state_dict(k["opt"])
        opt_cihaza_tasi(opt, device)
        sch.load_state_dict(k["sch"])
        if use_amp and k.get("scaler"):
            scaler.load_state_dict(k["scaler"])
        torch.set_rng_state(k["rng_cpu"])
        if use_cuda and k.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(k["rng_cuda"])
        eniyi = k["eniyi"]
        gecmis = k["gecmis"]
        atlanan_toplam = int(k.get("atlanan", 0))
        bas = int(k["epoch"]) + 1
        log(f"DEVAM: tur {bas}/{a.epochs}")

    dl_kw = dict(batch_size=batch_size, shuffle=True, num_workers=a.isci, pin_memory=use_cuda)
    if a.isci > 0:
        dl_kw.update(persistent_workers=True, prefetch_factor=2, worker_init_fn=_worker_init)
    train_loader = DataLoader(ds, **dl_kw)

    try:
        for ep in range(bas, a.epochs + 1):
            t1 = time.time()
            if t1 + sure * 1.15 > a.bitis:
                log("süre bitti, kayıt duruyor")
                kod = 4
                break
            ds.epoch = ep
            model.train()
            dg = tp = atlanan = 0
            ls = 0.0

            for x, y in train_loader:
                x = x.to(device, non_blocking=use_cuda)
                y = y.to(device, non_blocking=use_cuda)
                opt.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    out_logits = model(x)
                    loss = crit(out_logits, y)

                if not torch.isfinite(loss):
                    atlanan += 1
                    atlanan_toplam += 1
                    log(f"UYARI ep{ep}: sonlu olmayan loss={loss.item()}, batch atlandı")
                    continue

                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if not torch.isfinite(norm):
                        atlanan += 1
                        atlanan_toplam += 1
                        scaler.update()
                        log(f"UYARI ep{ep}: sonlu olmayan grad norm={norm.item()}, adım atlandı")
                        continue
                    scale_once = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() >= scale_once:
                        sch.step()
                else:
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if not torch.isfinite(norm):
                        atlanan += 1
                        atlanan_toplam += 1
                        log(f"UYARI ep{ep}: sonlu olmayan grad norm={norm.item()}, adım atlandı")
                        continue
                    opt.step()
                    sch.step()

                n_b = y.size(0)
                ls += loss.item() * n_b
                dg += (out_logits.detach().argmax(1) == y).sum().item()
                tp += n_b

            if tp == 0:
                raise RuntimeError(f"epoch {ep}: uygulanabilen adım yok")

            va, vk = degerlendir(model, vl, crit, device, use_amp)
            sa, _ = degerlendir(model, svl, crit, device, use_amp)
            sure = time.time() - t1
            satir = dict(
                epoch=ep,
                train_loss=ls / tp,
                train_acc=dg / tp,
                gercek_val=va,
                gercek_val_loss=vk,
                sentetik_val=sa,
                atlanan=atlanan,
                sure_sn=round(sure, 2),
            )
            gecmis.append(satir)
            log(
                f"epoch {ep:02d}/{a.epochs} ({sure:.1f}s) | loss={ls/tp:.3f} acc={dg/tp:.3f} "
                f"gercek_val={va:.3f} ({vk:.3f}) sentetik_val={sa:.3f} atlanan={atlanan} "
                f"toplam={(time.time()-t0)/60:.1f}dk"
            )

            sd_cpu = cpu_state_dict(model)
            kotu = O.sonsuz_anahtarlar(sd_cpu)
            if kotu:
                raise RuntimeError(f"Sonlu olmayan ağırlık (ep {ep}): {kotu[:5]}")

            if eniyi is None or (va, -vk) > tuple(eniyi):
                eniyi = (va, -vk)
                sha = O.kalici_yaz(sd_cpu, out / "best_model.pt")
                (out / "best.json").write_text(
                    json.dumps(
                        dict(
                            epoch=ep,
                            arch=a.arch,
                            gercek_val=va,
                            gercek_val_loss=vk,
                            sentetik_val=sa,
                            seed=a.seed,
                            epochs=a.epochs,
                            adet=a.adet,
                            batch_size=batch_size,
                            max_lr=max_lr,
                            wd=wd,
                            device=str(device),
                            sha256=sha,
                        ),
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

            # Optimizer.load_state_dict, key olarak param_groups indeksini bekler; doğrudan opt.state_dict() kopyala
            opt_sd = opt.state_dict()
            opt_sd_cpu = {
                "param_groups": opt_sd["param_groups"],
                "state": {
                    idx: {k_: (v_.detach().cpu().clone() if torch.is_tensor(v_) else v_) for k_, v_ in st.items()}
                    for idx, st in opt_sd["state"].items()
                },
            }
            O.kalici_yaz(
                dict(
                    model=sd_cpu,
                    opt=opt_sd_cpu,
                    sch=sch.state_dict(),
                    scaler=scaler.state_dict() if use_amp else None,
                    rng_cpu=torch.get_rng_state(),
                    rng_cuda=torch.cuda.get_rng_state_all() if use_cuda else None,
                    eniyi=eniyi,
                    gecmis=gecmis,
                    atlanan=atlanan_toplam,
                    epoch=ep,
                ),
                out / "devam.pt",
            )
        else:
            (out / "TAMAM").write_text("ok", encoding="utf-8")
    except Exception as h:
        log(f"DURDU: {type(h).__name__}: {h}")
        kod = 3

    (out / "gecmis.json").write_text(
        json.dumps(dict(arch=a.arch, seed=a.seed, atlanan_toplam=atlanan_toplam, gecmis=gecmis), indent=1, ensure_ascii=False),
        encoding="utf-8",
    )
    return kod


if __name__ == "__main__":
    sys.exit(main())
