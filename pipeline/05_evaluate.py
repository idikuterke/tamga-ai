"""
STEP 5 — Değerlendirme düzeneği (C akışı). Tamamı yerel çalışır, ağ kullanmaz.

Kullanım (pipeline/ içinden ya da herhangi bir yerden):
    python pipeline/05_evaluate.py --model X.pt --set synthetic_holdout
    python pipeline/05_evaluate.py --model X.pt --set real_holdout
    python pipeline/05_evaluate.py --model X.pt --image harf.png      # tek görsel
    python pipeline/05_evaluate.py --model X.pt --dataset_dir D --data_root R   # val.jsonl
(--model yerine eski --model_dir da kabul edilir.)

Üretir: scratch/C/<ad>__<set>/{metrikler.json,karisiklik.csv,karisiklik.png,tahminler.csv}
ve bütün koşuları yan yana koyan scratch/C/karsilastirma.md.

Ölçüler: top-1/top-5, sınıf başı P/R/F1, makro F1, karışıklık matrisi, "harf değil"
yanlış kabul oranı, ECE ve güven eşiği taraması (0.6 hâlâ doğru mu).
Etiketler ve görseller yalnız okunur.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent.parent
PUBLIC = KOK.parent / "gokturk_public"
SEMA = KOK / "gokturk_labels_v1_locked.json"
CIKTI = KOK / "scratch" / "C"
GECERSIZ = "invalid_hard_negative"
GECERSIZ_ADLARI = {GECERSIZ, "harf_degil", "harf değil", "harf degil", "not_letter"}
DISLANAN_ADLAR = {"okunamiyor", "okunamıyor", "emin_degil", "belirsiz", "okunamiyor_emin_degil"}
ORT, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
KARAR_ICIN_N = 300


# ------------------------------------------------------------------ ölçüler (saf numpy)
def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p, d = k / n, 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    y = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, m - y), min(1.0, m + y))


def karisiklik(gercek, tahmin, k):
    m = np.zeros((k, k), dtype=int)
    np.add.at(m, (gercek, tahmin), 1)
    return m


def sinif_olculeri(m, siniflar):
    out = {}
    for i, ad in enumerate(siniflar):
        tp, destek, tah = int(m[i, i]), int(m[i].sum()), int(m[:, i].sum())
        p = tp / tah if tah else 0.0
        r = tp / destek if destek else 0.0
        out[ad] = {"destek": destek, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}
    return out


def ece(guven, dogru, kutu=10):
    toplam, satir = 0.0, []
    sira = np.minimum((guven * kutu).astype(int), kutu - 1)
    for b in range(kutu):
        s = sira == b
        if s.any():
            g, d = float(guven[s].mean()), float(dogru[s].mean())
            toplam += s.mean() * abs(g - d)
            satir.append({"aralik": [b / kutu, (b + 1) / kutu], "n": int(s.sum()), "guven": g, "dogruluk": d})
    return float(toplam), satir


def esik_taramasi(gercek, tahmin, guven, gecersiz_idx, esikler):
    """Kabul = model bir HARF dedi ve güven >= eşik (canlı servisteki kural)."""
    harf = gercek != gecersiz_idx
    satir = []
    for t in esikler:
        kabul = (tahmin != gecersiz_idx) & (guven >= t)
        dogru = kabul & (tahmin == gercek)
        nk, nh, nn = int(kabul.sum()), int(harf.sum()), int((~harf).sum())
        satir.append({
            "esik": round(float(t), 2), "kabul": nk,
            "kabul_isabeti": int(dogru.sum()) / nk if nk else None,
            "kabul_isabeti_ga95": wilson(int(dogru.sum()), nk),
            "harf_dogru_kabul": int((dogru & harf).sum()) / nh if nh else None,
            "harf_red": int((~kabul & harf).sum()) / nh if nh else None,
            "harf_yanlis_harf": int((kabul & harf & ~dogru).sum()) / nh if nh else None,
            "gecersiz_yanlis_kabul": int((kabul & ~harf).sum()) / nn if nn else None,
            "gecersiz_yanlis_kabul_ga95": wilson(int((kabul & ~harf).sum()), nn),
        })
    return satir


def olc(gercek, olasilik, siniflar, esik=0.6, hedef_isabet=0.95):
    """gercek: (n,) sınıf indeksi; olasilik: (n,k); siniflar[k-1] 'harf değil' olabilir."""
    gi = siniflar.index(GECERSIZ) if GECERSIZ in siniflar else -1
    tahmin, guven = olasilik.argmax(1), olasilik.max(1)
    harf = gercek != gi
    g, t, p = gercek[harf], tahmin[harf], olasilik[harf]
    n = len(g)
    m = karisiklik(gercek, tahmin, len(siniflar))
    sinif = sinif_olculeri(m, siniflar)
    harfler = [s for s in siniflar if s != GECERSIZ]
    gorulen = [s for s in harfler if sinif[s]["destek"]]
    ilk5 = np.argsort(-p, axis=1)[:, :5]
    d1 = int((g == t).sum())
    d5 = int((ilk5 == g[:, None]).any(1).sum())
    e, kutular = ece(guven[harf], (g == t).astype(float)) if n else (None, [])
    tarama = esik_taramasi(gercek, tahmin, guven, gi, sorted({*np.round(np.arange(0, 1.0, 0.05), 2), 0.99, round(esik, 2)}))
    uygun = [s["esik"] for s in tarama if s["kabul"] and s["kabul_isabeti_ga95"][0] >= hedef_isabet]
    return {
        "n_harf": n, "n_harf_degil": int((~harf).sum()),
        "top1": d1 / n if n else None, "top1_ga95": wilson(d1, n), "top5": d5 / n if n else None,
        "makro_f1_gorulen": float(np.mean([sinif[s]["f1"] for s in gorulen])) if gorulen else None,
        "eksik_siniflar": [s for s in harfler if not sinif[s]["destek"]],
        "zayif_siniflar_destek_lt5": [s for s in gorulen if sinif[s]["destek"] < 5],
        "sinif": sinif, "karisiklik": m.tolist(), "siniflar": list(siniflar),
        "ece": e, "guven_kutulari": kutular, "esik": esik,
        "esikte": next(s for s in tarama if s["esik"] == round(esik, 2)), "esik_taramasi": tarama,
        "hedef_isabet": hedef_isabet, "hedefi_saglayan_en_dusuk_esik": min(uygun) if uygun else None,
    }


# ------------------------------------------------------------------ model ve görsel
def otsu_ikilile(img):
    """Canlı servisin (gokturk_public app.py) kırpıntıya uyguladığı ön işleme."""
    import cv2
    from PIL import Image
    g = np.array(img.convert("L"))
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    kenar = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    # Serviste "g < t"; saf siyah-beyaz görselde Otsu 0 döner ve orada hiç piksel seçilmez.
    # cv2 kuralıyla (> t açık, <= t koyu) uyumlu olan "<=" burada bilerek kullanıldı.
    yazi = g <= t if np.median(kenar) > t else g > t
    return Image.fromarray(np.where(yazi, 0, 255).astype(np.uint8)).convert("RGB")


def harf_siniflari(sema=SEMA):
    s = json.loads(Path(sema).read_text(encoding="utf-8"))["classes"]
    return [c["id"] for c in sorted(s, key=lambda c: c["index"])]


class MobileNet:
    """Model arayüzü: .siniflar + .olasilik(görseller) -> (n,k). E akışı YOLO için aynısını yazar."""

    def __init__(self, yol, onisleme="canli"):
        import torch
        from torch import nn
        from torchvision import models, transforms
        self.torch, self.onisleme, self.yol = torch, onisleme, Path(yol)
        try:
            sd = torch.load(yol, map_location="cpu", weights_only=True)
        except Exception as h:
            raise SystemExit(f"Ağırlık güvenli kipte (weights_only) açılamadı: {yol}\n"
                             f"Yalnız state_dict içeren bir .pt ver (best.pt gibi).\n{str(h)[:200]}")
        sd = sd.get("model_state_dict", sd)
        self.sonlu_olmayan = {k: int((~torch.isfinite(v)).sum()) for k, v in sd.items()
                              if v.is_floating_point() and not torch.isfinite(v).all()}
        k = sd["classifier.1.weight"].shape[0]
        harf = harf_siniflari()
        if k not in (len(harf), len(harf) + 1):
            raise SystemExit(f"Model {k} sınıflı; kilitli şema {len(harf)} (+1 'harf değil') bekliyor.")
        self.siniflar = harf + ([GECERSIZ] if k == len(harf) + 1 else [])
        self.model = models.mobilenet_v2(weights=None)
        self.model.classifier[1] = nn.Linear(self.model.last_channel, k)
        self.model.load_state_dict(sd)
        self.model.eval()
        self.tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                      transforms.Normalize(ORT, STD)])

    def olasilik(self, yollar, paket=32):
        from PIL import Image
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(yollar), paket):
                x = []
                for y in yollar[i:i + paket]:
                    with Image.open(y) as im:
                        im = im.convert("RGB")
                    x.append(self.tf(otsu_ikilile(im) if self.onisleme == "canli" else im))
                out.append(self.torch.softmax(self.model(self.torch.stack(x)), 1).numpy())
        p = np.concatenate(out)
        if not np.isfinite(p).all():
            raise SystemExit("Model sonlu olmayan (NaN/inf) olasılık üretti; değerlendirme durduruldu.")
        return p


# ------------------------------------------------------------------ veri setleri
def jsonl(yol):
    with open(yol, encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def set_yukle(ad, kok=None, negatifler=None):
    """-> [(yol, etiket)], notlar"""
    notlar = []
    if ad == "synthetic_holdout":
        kok = Path(kok or PUBLIC / "data" / "holdout")
        negatifler = Path(negatifler or PUBLIC / "data" / "negatives")
    else:
        kok = Path(kok or KOK / "pipeline" / "data" / "real_holdout")
    et = kok / "labels.jsonl"
    if not et.exists():
        raise SystemExit(f"'{ad}' henüz yok: {et}\nGerçek holdout, Han etiketledikten ve B akışının dışa "
                         f"aktarma betiği çalıştıktan sonra oluşur." if ad == "real_holdout" else f"Etiket yok: {et}")
    ogeler, dislanan = [], 0
    for r in jsonl(et):
        e = r["label"].strip()
        if e.lower() in DISLANAN_ADLAR:
            dislanan += 1
            continue
        ogeler.append((kok / "images" / r["file"], GECERSIZ if e.lower() in GECERSIZ_ADLARI else e))
    if dislanan:
        notlar.append(f"{dislanan} 'okunamıyor/emin değil' kaydı dışlandı.")
    disk = sum(1 for p in (kok / "images").iterdir() if p.is_file())
    if disk != len(ogeler) + dislanan:
        notlar.append(f"images/ içinde {disk} dosya var, etiketli kayıt {len(ogeler) + dislanan}; etiketsizler sayılmadı.")
    if ad == "synthetic_holdout":
        notlar.append("DİKKAT: setin altın/kül/deri/tebeşir/şablon/neon kırpıntıları ikilileştirmede bozulmuş "
                      "(harf yerine siyah dikdörtgen ya da ters renk). Top-1 modelin gerçek doğruluğu değildir; bkz. scratch/C/RAPOR.md.")
    if negatifler and Path(negatifler).exists():
        # 04_train_classifier.py ile aynı bölme: son %15 eğitimde görülmedi (ama model seçimine girdi).
        n = sorted(Path(negatifler).glob("*.png")) + sorted(Path(negatifler).glob("*.jpg"))
        n = n[int(len(n) * 0.85):]
        ogeler += [(p, GECERSIZ) for p in n]
        notlar.append(f"'Harf değil' örnekleri: eğitimin doğrulama dilimindeki {len(n)} sentetik negatif "
                      "(eğitimde görülmedi ama best seçimini etkiledi; oran iyimser olabilir).")
    return ogeler, notlar


def denetle(ogeler, siniflar):
    yok = [str(p) for p, _ in ogeler if not p.exists()]
    if yok:
        raise SystemExit(f"{len(yok)} görsel bulunamadı, ör. {yok[:3]}")
    bilinmeyen = sorted({e for _, e in ogeler} - set(siniflar) - {GECERSIZ})
    if bilinmeyen:
        raise SystemExit(f"Kilitli şemada olmayan etiket: {bilinmeyen}")
    if not ogeler:
        raise SystemExit("Değerlendirilecek kayıt yok.")
    return len({(hashlib.sha256(p.read_bytes()).hexdigest()) for p, e in ogeler if e != GECERSIZ})


# ------------------------------------------------------------------ rapor
def y(v):
    return "—" if v is None else f"{100 * v:.1f}%"


def ga(v):
    return "—" if not v or v[0] is None else f"{100 * v[0]:.1f}–{100 * v[1]:.1f}%"


def esik_yorumu(r):
    s, set_ = r["esikte"], r["set"]
    if set_ != "real_holdout" or r["n_harf"] < KARAR_ICIN_N:
        bas = f"KARAR YOK (karar için gerçek holdout'ta ≥{KARAR_ICIN_N} harf gerekir; burada {set_}, n={r['n_harf']}). "
    elif s["kabul"] and s["kabul_isabeti_ga95"][0] >= r["hedef_isabet"]:
        bas = f"{r['esik']} hedefi ({y(r['hedef_isabet'])} kabul isabeti, GA alt sınırı) SAĞLIYOR. "
    else:
        bas = f"{r['esik']} hedefi ({y(r['hedef_isabet'])}) SAĞLAMIYOR; hedefi sağlayan en düşük eşik: {r['hedefi_saglayan_en_dusuk_esik'] or 'yok'}. "
    return bas + (f"{r['esik']} eşiğinde kabul isabeti {y(s['kabul_isabeti'])} (GA95 {ga(s['kabul_isabeti_ga95'])}), "
                  f"harf reddi {y(s['harf_red'])}, 'harf değil' yanlış kabulü {y(s['gecersiz_yanlis_kabul'])}.")


def karsilastirma_yaz(cikti):
    rs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(cikti.glob("*/metrikler.json"))]
    L = ["# C: model karşılaştırması", "", "Bu dosya `pipeline/05_evaluate.py` tarafından üretilir; elle düzenleme.", ""]
    for set_ in ("synthetic_holdout", "real_holdout", "val"):
        grup = [r for r in rs if r["set"] == set_]
        L += [f"## {set_}", ""]
        if not grup:
            L += ["Henüz ölçüm yok.", ""]
            continue
        L += ["| Model | Ön işleme | Harf (benzersiz) | Top-1 | GA95 | Top-5 | Makro F1 | Eksik sınıf | ECE | Yanlış kabul @eşik |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {r['ad']} | {r['onisleme']} | {r['n_harf']} ({r['benzersiz_gorsel']}) | {y(r['top1'])} | {ga(r['top1_ga95'])} | {y(r['top5'])} | "
              f"{r['makro_f1_gorulen']:.3f} | {len(r['eksik_siniflar'])} | {r['ece']:.3f} | {y(r['esikte']['gecersiz_yanlis_kabul'])} @{r['esik']} |"
              for r in grup] + [""]
        for r in grup:
            L += [f"**{r['ad']} / {r['onisleme']}** — {esik_yorumu(r)}", ""]
            if r["sonlu_olmayan"]:
                L += [f"⚠ Ağırlıkta sonlu olmayan değer: {r['sonlu_olmayan']}", ""]
            L += [f"- {n}" for n in r["notlar"]] + ([""] if r["notlar"] else [])
    (cikti / "karsilastirma.md").write_text("\n".join(L), encoding="utf-8")


def karisiklik_png(r, yol, h=22, kenar=170):
    """Satır payı ısı haritası (satır = gerçek, sütun = tahmin); hücrede ham sayı."""
    from PIL import Image, ImageDraw
    m = np.array(r["karisiklik"])
    pay = m / np.maximum(m.sum(1, keepdims=True), 1)
    k = len(m)
    im = Image.new("RGB", (kenar + k * h + 10, kenar + k * h + 10), "white")
    d = ImageDraw.Draw(im)
    for i, ad in enumerate(r["siniflar"]):
        d.text((4, kenar + i * h + 5), ad, fill="black")
        t = Image.new("RGB", (kenar - 8, 14), "white")
        ImageDraw.Draw(t).text((0, 1), ad, fill="black")
        im.paste(t.rotate(90, expand=True), (kenar + i * h + 4, 4))
        for j in range(k):
            v = pay[i, j]
            x, y_ = kenar + j * h, kenar + i * h
            d.rectangle((x, y_, x + h, y_ + h), fill=(int(255 - 225 * v), int(255 - 150 * v), 255 - int(60 * v)), outline="#dddddd")
            if m[i, j]:
                d.text((x + 4, y_ + 5), str(m[i, j]), fill="white" if v > .5 else "black")
    im.save(yol)


def degerlendir(model, ad, set_adi, ogeler, notlar, esik, hedef, cikti):
    benzersiz = denetle(ogeler, model.siniflar)
    siniflar = list(model.siniflar)
    p = model.olasilik([o[0] for o in ogeler])
    if GECERSIZ not in siniflar:                      # 38 sınıflı modelde 'harf değil' çıkışı yok
        siniflar.append(GECERSIZ)
        p = np.hstack([p, np.zeros((len(p), 1), p.dtype)])
    g = np.array([siniflar.index(e) for _, e in ogeler])
    r = olc(g, p, siniflar, esik, hedef)
    r.update(ad=ad, set=set_adi, onisleme=model.onisleme, model=str(model.yol), benzersiz_gorsel=benzersiz,
             model_sha256=hashlib.sha256(model.yol.read_bytes()).hexdigest(),
             sonlu_olmayan=model.sonlu_olmayan, notlar=notlar)
    d = cikti / f"{ad}__{set_adi}__{model.onisleme}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrikler.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(d / "karisiklik.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gercek\\tahmin", *siniflar])
        w.writerows([s, *satir] for s, satir in zip(siniflar, r["karisiklik"]))
    with open(d / "tahminler.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "gercek", "tahmin", "guven"])
        w.writerows([o[0].name, o[1], siniflar[q.argmax()], f"{q.max():.4f}"] for o, q in zip(ogeler, p))
    karisiklik_png(r, d / "karisiklik.png")
    karsilastirma_yaz(cikti)
    print(f"{ad} / {set_adi}: top1={y(r['top1'])} (GA95 {ga(r['top1_ga95'])}) top5={y(r['top5'])} "
          f"makroF1={r['makro_f1_gorulen']:.3f} n={r['n_harf']} benzersiz={benzersiz} eksik sınıf={len(r['eksik_siniflar'])}")
    print("Eşik:", esik_yorumu(r))
    if model.sonlu_olmayan:
        print("UYARI: ağırlıkta sonlu olmayan değer:", model.sonlu_olmayan)
    print("->", d)
    return r


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", help=".pt dosyası ya da best.pt/best_model.pt içeren klasör")
    a.add_argument("--model_dir", help="eski ad; --model ile aynı")
    a.add_argument("--ad", help="rapordaki model adı")
    a.add_argument("--set", choices=["synthetic_holdout", "real_holdout"])
    a.add_argument("--set_dir", help="set klasörünü değiştir (labels.jsonl + images/)")
    a.add_argument("--dataset_dir")
    a.add_argument("--data_root", default=".")
    a.add_argument("--image")
    a.add_argument("--esik", type=float, default=0.6)
    a.add_argument("--hedef_isabet", type=float, default=0.95)
    a.add_argument("--onisleme", choices=["canli", "yok"], default="canli",
                   help="canli: servisteki Otsu ikilileştirme; yok: ham kırpıntı")
    a.add_argument("--cikti", default=str(CIKTI))
    a = a.parse_args()
    yol = Path(a.model or a.model_dir or "")
    if not (a.model or a.model_dir):
        raise SystemExit("--model gerekli")
    if yol.is_dir():
        yol = next((yol / n for n in ("best.pt", "best_model.pt", "checkpoints/best.pt") if (yol / n).exists()), yol)
    if not yol.is_file():
        raise SystemExit(f"Model bulunamadı: {yol}")
    ad = a.ad or "_".join([*yol.parts[-3:-1], yol.stem]).replace(" ", "-")

    if a.image:
        m = MobileNet(yol, a.onisleme)
        p = m.olasilik([Path(a.image)])[0]
        for i in np.argsort(-p)[:5]:
            print(f"{m.siniflar[i]:24s} {p[i]:.3f}")
        kabul = m.siniflar[p.argmax()] != GECERSIZ and p.max() >= a.esik
        print("KABUL" if kabul else "EMİN DEĞİL / GEÇERSİZ", f"(eşik {a.esik})")
        return
    if a.dataset_dir:
        set_adi, notlar = "val", []
        ogeler = [(Path(a.data_root) / r["file"].replace("\\", "/"), r["class_id"])
                  for r in jsonl(Path(a.dataset_dir) / "val.jsonl")]
    elif a.set:
        set_adi = a.set
        ogeler, notlar = set_yukle(a.set, a.set_dir)
    else:
        raise SystemExit("--set, --dataset_dir ya da --image ver")
    degerlendir(MobileNet(yol, a.onisleme), ad, set_adi, ogeler, notlar, a.esik, a.hedef_isabet, Path(a.cikti))


if __name__ == "__main__":
    main()
