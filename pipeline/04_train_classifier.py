"""
STEP 4 — Sınıflandırıcı eğitimi (sertleştirilmiş sürüm).

Mimari: MobileNetV2 (ImageNet ön-eğitimli) fine-tune, 38 sınıf + hafif backbone.
Ağır transformer yok — 38 sınıf için gereksiz, CPU'da bile makul sürede eğitilir.

OOD ("geçersiz/uydurma glyph") tespiti iki katmanlı:
  1. HARD NEGATIVES (varsa): --negatives_dir altında Futhark fontlarıyla render
     edilmiş görseller veya rastgele runik-benzeri çizimler. Bunlar 39. sınıf
     olarak ("invalid") eğitime dahil edilir. Bu en güçlü yöntemdir.
  2. GÜVEN EŞİĞİ (her zaman aktif): softmax olasılığı --conf_threshold altındaysa
     çıktı "invalid/emin değil" sayılır — hard negative verisi olmasa bile çalışır.

Kullanım:
    python 04_train_classifier.py --dataset_dir ./data/dataset --data_root . \
        --epochs 15 --batch_size 32 --out ./model_yeni

    # Hard negative (Futhark vb.) eklemek istersen:
    python 04_train_classifier.py --dataset_dir ./data/dataset --data_root . \
        --negatives_dir ./data/negatives --epochs 15 --out ./model_yeni

Kararlılık korumaları:
  - Her adımdan önce model + optimizer + RNG belleğe alınır. Loss, grad normu, parametre,
    Adam durumu ya da BN buffer'ı bozulursa bu duruma dönülür ve aynı batch BİR kez yeniden
    denenir. Yine bozuksa batch atlanır. Olay sayısı --max_bad_steps'i aşarsa eğitim durur.
  - Gradient clipping BN running_mean/running_var'ı KORUMAZ (forward sırasında güncellenir);
    bu yüzden buffer'lar ayrıca denetlenir.
  - Sonlu olmayan state_dict diske yazılmaz. --out içinde .pt varsa eğitim başlamaz.
  - Bozuk görselin yerine beyaz görsel konmaz; eğitim baştan hata verir.

Çıkış kodu: 0 tamam · 2 kullanım/veri hatası · 3 kararsızlık nedeniyle durdu.
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path


def _cpu_isa_uygula(argv):
    """--cpu_isa, torch yüklenmeden önce ortam değişkeni olarak verilmek zorunda."""
    for i, a in enumerate(argv):
        v = a.split("=", 1)[1] if a.startswith("--cpu_isa=") else (argv[i + 1] if a == "--cpu_isa" and i + 1 < len(argv) else None)
        if v == "avx2":
            os.environ["ATEN_CPU_CAPABILITY"] = "avx2"
            os.environ["ONEDNN_MAX_CPU_ISA"] = "AVX2"


if __name__ == "__main__":
    _cpu_isa_uygula(sys.argv[1:])

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


class KararsizlikHatasi(RuntimeError):
    """Bozuk adım sayısı üst sınırı aştı ya da durum kurtarılamadı."""


class GlyphDataset(Dataset):
    def __init__(self, jsonl_path, data_root, class_to_idx, transform, negative_files=None):
        self.items = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                self.items.append((Path(data_root) / r["file"], class_to_idx[r["class_id"]]))
        if negative_files:
            invalid_idx = max(class_to_idx.values()) + 1
            for fp in negative_files:
                self.items.append((fp, invalid_idx))
        self.transform = transform
        self.onbellek = {}
        self.onbellekle = False

    def __len__(self):
        return len(self.items)

    def _ac(self, path):
        with Image.open(path) as im:
            return im.convert("RGB")

    def dogrula(self):
        """Bütün görselleri açar. Bozuk olanları [(index, yol, neden)] olarak döndürür."""
        bozuk = []
        for i, (path, _) in enumerate(self.items):
            try:
                img = self._ac(path)
                if min(img.size) < 2:
                    bozuk.append((i, str(path), f"boyut {img.size}"))
                elif all(lo == hi for lo, hi in img.getextrema()):
                    bozuk.append((i, str(path), "tek renk görsel"))
            except Exception as e:
                bozuk.append((i, str(path), f"{type(e).__name__}: {e}"))
        return bozuk

    def cikar(self, indeksler):
        at = set(indeksler)
        self.items = [x for i, x in enumerate(self.items) if i not in at]
        self.onbellek = {}

    def __getitem__(self, idx):
        path, label = self.items[idx]
        if idx in self.onbellek:
            return self.onbellek[idx], label
        try:
            img = self._ac(path)
        except Exception as e:
            raise RuntimeError(f"Görsel okunamadı: {path} ({e})") from e
        t = self.transform(img)
        if not torch.isfinite(t).all():
            raise RuntimeError(f"Görsel tensöründe NaN/inf: {path}")
        if self.onbellekle:
            self.onbellek[idx] = t
        return t, label


def build_model(num_classes):
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


# ------------------------------------------------------------------ kararlılık araçları
def tohum_ayarla(seed):
    """python/numpy/torch tohumlarını kurar, DataLoader için ayrı generator döndürür."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def sonsuz_anahtarlar(state_dict):
    """Sonlu olmayan (NaN/inf) tensör adları."""
    return [k for k, v in state_dict.items()
            if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all()]


def sha256_dosya(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def guvenli_kaydet(nesne, state_dict, path):
    """state_dict sonlu değilse kaydetmeyi REDDEDER; atomik yazar, sha256 döndürür."""
    kotu = sonsuz_anahtarlar(state_dict)
    if kotu:
        raise KararsizlikHatasi(f"{Path(path).name} kaydedilmedi, sonlu olmayan {len(kotu)} tensör: {kotu[:5]}")
    tmp = Path(str(path) + ".tmp")
    torch.save(nesne, tmp)
    os.replace(tmp, path)
    return sha256_dosya(path)


class Egitici:
    """Bir eğitim adımını denetimli uygular; bozulursa adım öncesine döner."""

    def __init__(self, model, optimizer, criterion, clip=1.0, max_bad_steps=20, max_buffer=1e6, log=print):
        self.model, self.opt, self.crit = model, optimizer, criterion
        self.clip, self.max_bad, self.max_buffer, self.log = clip, max_bad_steps, max_buffer, log
        self.adim_no = 0
        self.atlanan = 0
        self.olaylar = []

    def _anlik(self):
        return ({k: v.detach().clone() for k, v in self.model.state_dict().items()},
                {p: {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in s.items()}
                 for p, s in self.opt.state.items()},
                torch.get_rng_state(),
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)

    def _geri(self, s):
        with torch.no_grad():
            for k, v in self.model.state_dict().items():
                v.copy_(s[0][k])
        self.opt.state.clear()
        for p, d in s[1].items():
            self.opt.state[p] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
        torch.set_rng_state(s[2])
        if s[3] is not None:
            torch.cuda.set_rng_state_all(s[3])
        self.opt.zero_grad(set_to_none=True)

    def _buffer_sorunu(self):
        for ad, b in self.model.named_buffers():
            if b.is_floating_point() and not (b.abs() <= self.max_buffer).all():  # NaN de buraya düşer
                kanal = torch.nonzero(~(b.flatten().abs() <= self.max_buffer)).flatten().tolist()
                return f"buffer {ad} kanallar {kanal[:16]}"
        return None

    def _dene(self, imgs, labels):
        """(sorun, loss, çıktı) döndürür; sorun None ise adım uygulanmıştır."""
        self.opt.zero_grad(set_to_none=True)
        out = self.model(imgs)
        loss = self.crit(out, labels)
        if not torch.isfinite(loss):
            return f"loss={loss.item()}", None, None
        sorun = self._buffer_sorunu()
        if sorun:
            return sorun, None, None
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip if self.clip > 0 else math.inf)
        if not torch.isfinite(norm):
            kotu = [n for n, p in self.model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            return f"grad normu={norm.item()} ({len(kotu)} tensör, örn. {kotu[-1:]})", None, None
        self.opt.step()
        for n, p in self.model.named_parameters():
            if not torch.isfinite(p).all():
                return f"parametre {n}", None, None
            if any(torch.is_tensor(v) and not torch.isfinite(v).all() for v in self.opt.state.get(p, {}).values()):
                return f"optimizer durumu {n}", None, None
        return None, loss.item(), out.detach()

    def adim(self, imgs, labels):
        """Başarılıysa (loss, çıktı), batch atlandıysa (None, None)."""
        self.adim_no += 1
        once = self._anlik()
        sorun, loss, out = self._dene(imgs, labels)
        if sorun is None:
            return loss, out
        self._geri(once)
        sorun2, loss, out = self._dene(imgs, labels)
        tur = "geçici (tekrarda düzeldi)" if sorun2 is None else "kalıcı (batch atlandı)"
        if sorun2 is not None:
            self._geri(once)
            self.atlanan += 1
        self.olaylar.append({"adim": self.adim_no, "sorun": sorun, "tekrar": sorun2, "tur": tur})
        self.log(f"BOZUK ADIM {self.adim_no}: {sorun} -> {tur}")
        if len(self.olaylar) > self.max_bad:
            raise KararsizlikHatasi(f"{len(self.olaylar)} bozuk adım, üst sınır {self.max_bad}")
        return (loss, out) if sorun2 is None else (None, None)


def degerlendir(model, loader, criterion, device):
    model.eval()
    dogru, toplam, kayip = 0, 0, 0.0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            kayip += criterion(out, labels).item() * imgs.size(0)
            dogru += (out.argmax(1) == labels).sum().item()
            toplam += imgs.size(0)
    return dogru / max(toplam, 1), kayip / max(toplam, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True, help="03_build_dataset.py çıktısı (train.jsonl/val.jsonl burada)")
    ap.add_argument("--data_root", default=".", help="jsonl içindeki 'file' path'lerinin göreli olduğu kök klasör")
    ap.add_argument("--negatives_dir", default=None, help="opsiyonel: Futhark/çöp glyph görselleri (39. sınıf)")
    ap.add_argument("--schema", default="../gokturk_labels_v1_locked.json")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--conf_threshold", type=float, default=0.6,
                    help="softmax güveni bu değerin altındaysa 'invalid/emin değil' say")
    ap.add_argument("--out", required=True, help="içinde .pt olmayan bir klasör")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="device: 'cpu' or 'cuda'")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clip", type=float, default=1.0, help="grad normu üst sınırı (0 = kırpma yok, denetim sürer)")
    ap.add_argument("--max_bad_steps", type=int, default=20, help="bu sayıdan çok bozuk adımda eğitim durur")
    ap.add_argument("--max_buffer", type=float, default=1e6, help="BN buffer mutlak değer sınırı")
    ap.add_argument("--patience", type=int, default=8, help="bu kadar epoch iyileşme yoksa dur (0 = kapalı)")
    ap.add_argument("--skip_bad_images", action="store_true", help="bozuk görselleri loglayıp çıkar (varsayılan: hata ver)")
    ap.add_argument("--cache", action="store_true", help="görsel tensörlerini RAM'de tut (~0,6 MB/görsel)")
    ap.add_argument("--threads", type=int, default=0, help="CPU iş parçacığı (0 = torch varsayılanı)")
    ap.add_argument("--cpu_isa", choices=["auto", "avx2"], default="auto", help="avx2: AVX-512 çekirdeklerini kapatır")
    ap.add_argument("--no_mkldnn", action="store_true", help="oneDNN'i kapatır (yavaş)")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    mevcut = sorted(out_dir.rglob("*.pt")) if out_dir.exists() else []
    if mevcut:
        print(f"HATA: --out içinde zaten model var, üzerine yazılmaz: {mevcut[0]}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    def log(m):
        print(m, flush=True)
        with open(out_dir / "train_log.txt", "a", encoding="utf-8") as f:
            f.write(m + "\n")

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.no_mkldnn:
        torch.backends.mkldnn.enabled = False
    gen = tohum_ayarla(args.seed)
    device = torch.device(args.device)
    log(f"seed={args.seed} torch={torch.__version__} device={device} threads={torch.get_num_threads()} "
        f"cpu={torch.backends.cpu.get_cpu_capability()} mkldnn={torch.backends.mkldnn.enabled} clip={args.clip}")

    with open(args.schema, encoding="utf-8") as f:
        schema = json.load(f)
    class_to_idx = {c["id"]: c["index"] for c in schema["classes"]}
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_core_classes = len(class_to_idx)

    negative_files = None
    num_classes = num_core_classes
    if args.negatives_dir and Path(args.negatives_dir).exists():
        negative_files = sorted(Path(args.negatives_dir).glob("*.png")) + sorted(Path(args.negatives_dir).glob("*.jpg"))
        if negative_files:
            num_classes = num_core_classes + 1
            idx_to_class[num_core_classes] = "invalid_hard_negative"
            log(f"Hard negative bulundu: {len(negative_files)} görsel -> {num_classes}. sınıf ('invalid') eklendi.")
    if not negative_files:
        log("UYARI: hard negative yok. Sadece güven-eşiği (confidence threshold) ile OOD tespiti yapılacak — "
            "Futhark gibi bilinen hatalarda ek sağlamlık için --negatives_dir eklemen önerilir.")

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = train_tf

    train_negs = negative_files[: int(len(negative_files) * 0.85)] if negative_files else None
    val_negs = negative_files[int(len(negative_files) * 0.85):] if negative_files else None

    train_ds = GlyphDataset(Path(args.dataset_dir) / "train.jsonl", args.data_root, class_to_idx, train_tf, train_negs)
    val_ds = GlyphDataset(Path(args.dataset_dir) / "val.jsonl", args.data_root, class_to_idx, val_tf, val_negs)

    for ad, ds in (("train", train_ds), ("val", val_ds)):
        bozuk = ds.dogrula()
        for _, p, neden in bozuk:
            log(f"BOZUK GÖRSEL ({ad}): {p}: {neden}")
        if bozuk and not args.skip_bad_images:
            log(f"HATA: {len(bozuk)} bozuk görsel. Düzelt ya da --skip_bad_images ile çıkar.")
            return 2
        ds.cikar([i for i, _, _ in bozuk])
        ds.onbellekle = args.cache
        log(f"{ad}: {len(ds)} görsel doğrulandı, {len(bozuk)} çıkarıldı")
        if not len(ds):
            log(f"HATA: {ad} seti boş.")
            return 2

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    egitici = Egitici(model, optimizer, criterion, args.clip, args.max_bad_steps, args.max_buffer, log)

    en_iyi = None  # (val_acc, -val_loss): doğruluk eşitse düşük val_loss kazanır
    en_iyi_epoch = 0
    history = []
    kod = 0

    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_loss, train_correct, train_total = 0.0, 0, 0
            olay_once = len(egitici.olaylar)
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                loss, out = egitici.adim(imgs, labels)
                if loss is None:
                    continue
                train_loss += loss * imgs.size(0)
                train_correct += (out.argmax(1) == labels).sum().item()
                train_total += imgs.size(0)
            scheduler.step()
            if not train_total:
                raise KararsizlikHatasi(f"epoch {epoch}: uygulanabilen adım yok")

            val_acc, val_loss = degerlendir(model, val_loader, criterion, device)
            train_acc, avg = train_correct / train_total, train_loss / train_total
            history.append({"epoch": epoch, "train_acc": train_acc, "val_acc": val_acc, "train_loss": avg,
                            "val_loss": val_loss, "bozuk_adim": len(egitici.olaylar) - olay_once})
            log(f"epoch {epoch}/{args.epochs}  train_loss={avg:.4f}  train_acc={train_acc:.3f}  "
                f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  bozuk_adim={len(egitici.olaylar) - olay_once}")
            if not math.isfinite(val_loss):
                raise KararsizlikHatasi(f"epoch {epoch}: val_loss={val_loss}")

            sd = model.state_dict()
            guvenli_kaydet({"epoch": epoch, "seed": args.seed, "model_state_dict": sd,
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(), "history": history},
                           sd, out_dir / "latest.pt")
            puan = (val_acc, -val_loss)
            if en_iyi is None or puan > en_iyi:
                en_iyi, en_iyi_epoch = puan, epoch
                sha = guvenli_kaydet(sd, sd, out_dir / "best_model.pt")
                with open(out_dir / "best.json", "w", encoding="utf-8") as f:
                    json.dump({"epoch": epoch, "val_acc": val_acc, "val_loss": val_loss, "seed": args.seed,
                               "sonlu": True, "denetlenen_tensor": len(sd), "bozuk_adim_toplam": len(egitici.olaylar),
                               "dosya": "best_model.pt", "sha256": sha, "torch": torch.__version__,
                               "cpu": torch.backends.cpu.get_cpu_capability(), "threads": torch.get_num_threads()},
                              f, ensure_ascii=False, indent=2)
            elif args.patience and epoch - en_iyi_epoch >= args.patience:
                log(f"EARLY STOP: {args.patience} epoch iyileşme yok (en iyi epoch {en_iyi_epoch})")
                break
    except KararsizlikHatasi as e:
        log(f"DURDU: {e}")
        kod = 3

    with open(out_dir / "idx_to_class.json", "w", encoding="utf-8") as f:
        json.dump(idx_to_class, f, ensure_ascii=False, indent=2)
    with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    with open(out_dir / "kararlilik.json", "w", encoding="utf-8") as f:
        json.dump({"bozuk_adim": len(egitici.olaylar), "atlanan_batch": egitici.atlanan, "olaylar": egitici.olaylar},
                  f, ensure_ascii=False, indent=2)
    with open(out_dir / "inference_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "conf_threshold": args.conf_threshold,
            "num_classes": num_classes,
            "has_hard_negative_class": bool(negative_files),
            "image_size": 224,
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
        }, f, ensure_ascii=False, indent=2)

    if en_iyi:
        log(f"En iyi val_acc: {en_iyi[0]:.4f} (epoch {en_iyi_epoch})  -> {out_dir/'best_model.pt'}")
    return kod


if __name__ == "__main__":
    sys.exit(main())
