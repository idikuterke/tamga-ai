"""Tüm eğitilen modelleri (farklı mimari + tohum) ve ensemble ortalamalarını tek tabloda ölçer."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ortak as O


def set_yukle(kok: Path, set_adi: str, daraltici: O.Daraltici, sinif_to_idx: dict[str, int], neg_idx: int, veri_dir: str = "scratch/E/veri"):
    d = kok / veri_dir / set_adi
    et = d / "labels.jsonl"
    if not et.exists():
        return None
    kayitlar = O.jl(et)
    im_genis = []
    im_dar = []
    etiketler = []
    for r in kayitlar:
        im = O.ac(d / "images" / r["file"])
        im_genis.append(O.tensor(im))
        im_dar.append(O.tensor(daraltici.daralt(im, r["file"])))
        etiketler.append(sinif_to_idx.get(r["label"], neg_idx))
    return (
        {"geniş": torch.stack(im_genis), "dar": torch.stack(im_dar)},
        np.array(etiketler, dtype=np.int64),
    )


def tahmin(model: torch.nn.Module, x_all: torch.Tensor, device: torch.device, batch: int = 64) -> np.ndarray:
    parcalar = []
    with torch.inference_mode():
        for x in x_all.split(batch):
            logits = model(x.to(device))
            p = torch.softmax(logits, dim=1).cpu().numpy()
            parcalar.append(p)
    return np.concatenate(parcalar, axis=0)


def metrik_hesapla(p: np.ndarray, y: np.ndarray, neg_idx: int) -> dict:
    h = y < neg_idx
    t = p.argmax(1)
    g = p.max(1)
    d = int((t == y)[h].sum())
    n = int(h.sum())
    lo, hi = O.wilson(d, n)
    t5 = float(np.mean([a in b for a, b in zip(y[h], np.argsort(-p[h], 1)[:, :5])])) if n else 0.0
    kab = (g >= 0.6) & (t < neg_idx)
    dk = int(((t == y) & kab & h).sum())
    nk = int((kab & h).sum())
    hyk = int((kab & ~h).sum())
    hn = int((~h).sum())
    return {
        "d": d,
        "n": n,
        "top1": d / n if n else 0.0,
        "ga95_lo": lo or 0.0,
        "ga95_hi": hi or 0.0,
        "top5": t5,
        "kabul_dogru": dk,
        "kabul_toplam": nk,
        "neg_yanlis_kabul": hyk,
        "neg_toplam": hn,
    }


def cpu_gecikme_olcumu(model_cpu: torch.nn.Module, tekrar: int = 20) -> float:
    model_cpu.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        for _ in range(5):
            _ = model_cpu(x)
        sureler = []
        for _ in range(tekrar):
            t0 = time.perf_counter()
            _ = model_cpu(x)
            sureler.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(sureler))


def md_satir(ad: str, set_adi: str, kirpma: str, m: dict, goster_hiz: bool = False, cpu_ms: float | None = None, mb: float | None = None) -> str:
    set_goster = set_adi[8:].replace("_", " ") if set_adi.startswith("holdout_") else set_adi
    ek = ""
    if goster_hiz:
        ek = f" | {f'{cpu_ms:.1f} ms' if cpu_ms is not None else '—'} | {f'{mb:.1f} MB' if mb is not None else '—'}"
    return (
        f"| {ad} | {set_goster} | {kirpma} | {m['d']}/{m['n']} = %{100*m['top1']:.1f} | "
        f"%{100*m['ga95_lo']:.0f}–{100*m['ga95_hi']:.0f} | %{100*m['top5']:.1f} | "
        f"{m['kabul_dogru']}/{m['kabul_toplam']} | {m['neg_yanlis_kabul']}/{m['neg_toplam']}{ek} |"
    )


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    varsayilan_kok = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser()
    ap.add_argument("--kok", default=str(varsayilan_kok))
    ap.add_argument("--veri_dir", default="scratch/E/veri", help="Değerlendirme setlerinin bulunduğu klasör")
    ap.add_argument("--modeller_dir", default=None, help="Alt klasörlerinde best_model.pt olan kök klasör")
    ap.add_argument("--ek_model", action="append", default=[], help="ad=yol (tekrarlanabilir)")
    ap.add_argument("--setler", default="dogrulama,holdout_yeni_kaynak,holdout_ayni_yazma")
    ap.add_argument("--cikti", required=True, help="Rapor çıktı klasörü")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--cpu_hiz", action="store_true", help="Tek görsel CPU gecikmesi (ms) ve dosya boyutu ölç")
    a = ap.parse_args()

    kok = Path(a.kok).resolve()
    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    device = O.cihaz_sec(a.device)
    sinif_to_idx, idx_to_sinif = O.sinif_yukle(kok)
    neg_idx = len(sinif_to_idx)
    daraltici = O.Daraltici(kok, kok / a.veri_dir / "ayrinti.jsonl")

    # Model listesini topla
    adaylar: list[tuple[str, Path]] = []
    if a.modeller_dir:
        md = Path(a.modeller_dir)
        for pt in sorted(md.rglob("best_model.pt")):
            ad = str(pt.parent.relative_to(md)).replace("\\", "/")
            adaylar.append((ad, pt))
    for item in a.ek_model:
        if "=" not in item:
            sys.exit(f"HATA: --ek_model biçimi 'ad=yol' olmalı: {item}")
        ad, yol = item.split("=", 1)
        adaylar.append((ad.strip(), Path(yol.strip())))

    if not adaylar:
        sys.exit("HATA: Ölçülecek model bulunamadı.")

    # Setleri yükle
    set_verileri = {}
    for s in [x.strip() for x in a.setler.split(",") if x.strip()]:
        sv = set_yukle(kok, s, daraltici, sinif_to_idx, neg_idx, veri_dir=a.veri_dir)
        if sv is None:
            print(f"UYARI: Set bulunamadı, atlandı: {s}", flush=True)
        else:
            set_verileri[s] = sv
    if not set_verileri:
        sys.exit("HATA: Hiçbir değerlendirme seti bulunamadı.")

    tum_olasilik: dict[str, dict[tuple[str, str], np.ndarray]] = {}
    model_meta: dict[str, dict] = {}
    satirlar: list[str] = []
    sonuclar: dict[str, dict] = {}

    for ad, yol in adaylar:
        if not yol.exists():
            print(f"UYARI: Model yok, atlandı: {ad} -> {yol}", flush=True)
            continue
        m, arch, nc = O.model_yukle(yol, device=device)
        mb = yol.stat().st_size / (1024 * 1024)
        cpu_ms = None
        if a.cpu_hiz:
            m_cpu = m.to("cpu") if device.type != "cpu" else m
            cpu_ms = cpu_gecikme_olcumu(m_cpu)
            if device.type != "cpu":
                m.to(device)
        model_meta[ad] = {"arch": arch, "num_classes": nc, "yol": str(yol), "mb": round(mb, 2), "cpu_ms": round(cpu_ms, 2) if cpu_ms is not None else None}
        tum_olasilik[ad] = {}
        sonuclar[ad] = {"meta": model_meta[ad], "metrik": {}}
        for s_ad, (x_dict, y) in set_verileri.items():
            for kirpma in ("geniş", "dar"):
                p = tahmin(m, x_dict[kirpma], device)
                tum_olasilik[ad][(s_ad, kirpma)] = p
                mk = metrik_hesapla(p, y, neg_idx)
                sonuclar[ad]["metrik"][f"{s_ad}__{kirpma}"] = mk
                satirlar.append(md_satir(f"{ad} ({arch})", s_ad, kirpma, mk, a.cpu_hiz, cpu_ms if kirpma == "dar" else None, mb if kirpma == "dar" else None))
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Aynı mimari çoklu tohum ensemble
    mimari_gruplari: dict[str, list[str]] = defaultdict(list)
    for ad, meta in model_meta.items():
        mimari_gruplari[meta["arch"]].append(ad)

    for arch, adlar in sorted(mimari_gruplari.items()):
        if len(adlar) > 1:
            e_ad = f"{arch} ortalaması ({len(adlar)} model)"
            sonuclar[e_ad] = {"meta": {"ensemble": adlar}, "metrik": {}}
            for s_ad, (_x_dict, y) in set_verileri.items():
                for kirpma in ("geniş", "dar"):
                    p = np.mean([tum_olasilik[k][(s_ad, kirpma)] for k in adlar], axis=0)
                    mk = metrik_hesapla(p, y, neg_idx)
                    sonuclar[e_ad]["metrik"][f"{s_ad}__{kirpma}"] = mk
                    satirlar.append(md_satir(e_ad, s_ad, kirpma, mk, a.cpu_hiz))

    # Farklı mimariler varsa: HER mimarinin DOĞRULAMA puanı en yüksek modelini seç (holdout'a bakmadan!)
    if len(mimari_gruplari) > 1 and "dogrulama" in set_verileri:
        en_iyiler = []
        for arch, adlar in sorted(mimari_gruplari.items()):
            secilen = max(adlar, key=lambda k: sonuclar[k]["metrik"]["dogrulama__dar"]["top1"])
            en_iyiler.append(secilen)
        e_ad = f"en iyi mimariler ortalaması ({len(en_iyiler)} mimari)"
        sonuclar[e_ad] = {"meta": {"ensemble": en_iyiler}, "metrik": {}}
        for s_ad, (_x_dict, y) in set_verileri.items():
            for kirpma in ("geniş", "dar"):
                p = np.mean([tum_olasilik[k][(s_ad, kirpma)] for k in en_iyiler], axis=0)
                mk = metrik_hesapla(p, y, neg_idx)
                sonuclar[e_ad]["metrik"][f"{s_ad}__{kirpma}"] = mk
                satirlar.append(md_satir(e_ad, s_ad, kirpma, mk, a.cpu_hiz))

    # Doğrulama karışıklık özeti (doğrulama puanı en yüksek tek model için)
    karisiklik_ozeti = []
    if "dogrulama" in set_verileri and model_meta:
        lider = max(model_meta.keys(), key=lambda k: sonuclar[k]["metrik"]["dogrulama__dar"]["top1"])
        p_val = tum_olasilik[lider][("dogrulama", "dar")]
        y_val = set_verileri["dogrulama"][1]
        c = Counter()
        for yi, ti in zip(y_val, p_val.argmax(1)):
            if yi != ti and yi < neg_idx:
                c[(idx_to_sinif[int(yi)], idx_to_sinif[int(ti)])] += 1
        karisiklik_ozeti = [{"gercek": g, "tahmin": t, "adet": n} for (g, t), n in c.most_common(10)]
        lider_bilgi = f"Doğrulama lideri (tek model): **{lider}** ({model_meta[lider]['arch']}, dar={100*sonuclar[lider]['metrik']['dogrulama__dar']['top1']:.1f}%)"
    else:
        lider_bilgi = ""

    baslik_ek = " | CPU ms | Boyut" if a.cpu_hiz else ""
    ayrac_ek = "|---|---" if a.cpu_hiz else ""
    md = [
        "# Bulut Çoklu Mimari Karşılaştırma",
        "",
        "Not: Ensemble için mimari başına seçim yalnız `dogrulama` setine göre yapılır.",
        "",
    ]
    if lider_bilgi:
        md += [lider_bilgi, ""]
    md += [
        f"| Model | Set | Kırpma | Top-1 | GA95 | Top-5 | 0.6 üstü kabulde doğru | Harf değili kabul{baslik_ek} |",
        f"|---|---|---|---|---|---|---|---{ayrac_ek}|",
        *satirlar,
    ]
    if karisiklik_ozeti:
        md += [
            "",
            "## Doğrulama setinde en sık karışan harfler (lider model, dar)",
            "",
            "| Gerçek | Tahmin | Adet |",
            "|---|---|---|",
            *[f"| {r['gercek']} | {r['tahmin']} | {r['adet']} |" for r in karisiklik_ozeti],
        ]

    md_metin = "\n".join(md) + "\n"
    (cikti / "karsilastirma.md").write_text(md_metin, encoding="utf-8")
    (cikti / "sonuclar.json").write_text(
        json.dumps({"modeller": sonuclar, "lider_karisiklik": karisiklik_ozeti}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(md_metin)
    return 0


if __name__ == "__main__":
    sys.exit(main())
