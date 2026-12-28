"""Salt-okunur canlı / kardeş proje yan yana A/B ölçümü.

Hiçbir canlı veya kardeş projeye YAZMAZ (`gokturk_public`, `E:\\gokturk_verify`,
`E:\\gokturk_vision`, `pipeline/model/` yalnızca okunur).

Karşılaştırılan 5 model:
  1. public_canli       -> C:\\Users\\pc\\gokturk_public\\model\\checkpoints\\best.pt (mobilenet_v2)
  2. studio_vision_eski -> C:\\Users\\pc\\gokturk_studio\\pipeline\\model\\best_model.pt (mobilenet_v2)
  3. verify_eski        -> E:\\gokturk_verify\\out\\model_v2\\best_model.pt (mobilenet_v2)
  4. faz2_mobil_s123    -> scratch/E/bulut_sonuc/en_iyi_mobil/best_model.pt (mobilenet_v2, 8.9 MB drop-in)
  5. faz2_convnext_s42  -> scratch/E/bulut_sonuc/en_iyi/best_model.pt (convnext_tiny, 106.3 MB)

6 test alanı:
  1. public_holdout      -> gokturk_public/data/holdout (150 sentetik/stil)
  2. studio_val          -> pipeline/data/dataset/val.jsonl (500 tabakalı örnek)
  3. arc_engraved        -> pipeline/data/arc_engraved (380 tabakalı örnek, sınıf başı 10)
  4. holdout_yeni_kaynak -> scratch/E/veri_faz2/holdout_yeni_kaynak (115 harf + 14 neg, dar)
  5. holdout_ayni_yazma  -> scratch/E/veri_faz2/holdout_ayni_yazma (184 harf + 43 neg, dar)
  6. holdout_yeni_tas    -> scratch/E/veri_faz2/holdout_yeni_tas (149 harf + 3 neg, dar)
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

KOK = Path(r"C:\Users\pc\gokturk_studio")
NEG_AD = "invalid_hard_negative"
CONF_ESIK = 0.6

MODELLER = [
    ("public_canli", Path(r"C:\Users\pc\gokturk_public\model\checkpoints\best.pt"), "mobilenet_v2"),
    ("studio_vision_eski", Path(r"C:\Users\pc\gokturk_studio\pipeline\model\best_model.pt"), "mobilenet_v2"),
    ("verify_eski", Path(r"E:\gokturk_verify\out\model_v2\best_model.pt"), "mobilenet_v2"),
    ("faz2_mobil_s123", KOK / "scratch/E/bulut_sonuc/en_iyi_mobil/best_model.pt", "mobilenet_v2"),
    ("faz2_convnext_s42", KOK / "scratch/E/bulut_sonuc/en_iyi/best_model.pt", "convnext_tiny"),
]


def _tabakali_sec(items: list[tuple[Path, str]], hedef: int, seed: int = 42) -> list[tuple[Path, str]]:
    if len(items) <= hedef:
        return items
    rng = random.Random(seed)
    gruplar: dict[str, list[tuple[Path, str]]] = defaultdict(list)
    for it in items:
        gruplar[it[1]].append(it)
    for g in gruplar.values():
        rng.shuffle(g)
    secilen: list[tuple[Path, str]] = []
    siniflar = sorted(gruplar.keys())
    idx = 0
    while len(secilen) < hedef:
        eklendi = False
        for s in siniflar:
            if idx < len(gruplar[s]):
                secilen.append(gruplar[s][idx])
                eklendi = True
                if len(secilen) >= hedef:
                    break
        if not eklendi:
            break
        idx += 1
    return secilen


def _norm_label(lbl: str) -> str:
    if lbl in ("harf_degil", "harf değil", NEG_AD):
        return NEG_AD
    return lbl


def _alanlari_yukle(O) -> list[tuple[str, list[tuple[Path, str, bool]]]]:
    """Her alan için (yol, sinif_id, dar_mi) listesi döner."""
    alanlar = []

    # 1. public/data/holdout (150)
    ph = Path(r"C:\Users\pc\gokturk_public\data\holdout")
    ph_items = []
    if (ph / "labels.jsonl").is_file():
        for r in O.jl(ph / "labels.jsonl"):
            fp = ph / "images" / r["file"]
            if fp.is_file():
                ph_items.append((fp, _norm_label(r["label"]), False))
    alanlar.append(("public_holdout", ph_items))

    # 2. studio dataset/val.jsonl (500 tabakalı)
    sv = KOK / "pipeline/data/dataset/val.jsonl"
    sv_raw = []
    if sv.is_file():
        for r in O.jl(sv):
            rel = str(r["file"]).replace("\\", "/")
            fp = KOK / "pipeline" / rel
            if fp.is_file():
                sv_raw.append((fp, _norm_label(r["class_id"])))
    sv_sec = _tabakali_sec(sv_raw, 500, seed=42)
    alanlar.append(("studio_val (n=500)", [(p, l, False) for p, l in sv_sec]))

    # 3. arc_engraved (380 tabakalı: sınıf başı 10)
    ae = KOK / "pipeline/data/arc_engraved"
    ae_raw = []
    pat = re.compile(r"^\d+_([a-z0-9_]+)__")
    if ae.is_dir():
        for fp in sorted(ae.glob("*.png")):
            m = pat.match(fp.name)
            if m:
                ae_raw.append((fp, _norm_label(m.group(1))))
    ae_sec = _tabakali_sec(ae_raw, 380, seed=42)
    alanlar.append(("arc_engraved (n=380)", [(p, l, False) for p, l in ae_sec]))

    # 4-6. Gerçek holdout setleri (dar)
    for ad in ("holdout_yeni_kaynak", "holdout_ayni_yazma", "holdout_yeni_tas"):
        hd = KOK / "scratch/E/veri_faz2" / ad
        h_items = []
        if (hd / "labels.jsonl").is_file():
            for r in O.jl(hd / "labels.jsonl"):
                fp = hd / "images" / r["file"]
                if fp.is_file():
                    h_items.append((fp, _norm_label(r["label"]), True))
        alanlar.append((ad, h_items))

    return alanlar


def _gorselleri_hazirla(O, daraltici, items: list[tuple[Path, str, bool]]):
    import torch

    tensorler = []
    etiketler = []
    for fp, lbl, dar_mi in items:
        im = O.ac(fp)
        if dar_mi:
            im = daraltici.daralt(im, fp.name)
        tensorler.append(O.tensor(im))
        etiketler.append(lbl)
    if not tensorler:
        return None, []
    return torch.stack(tensorler, dim=0), etiketler


def main() -> None:
    bulut_dir = str(KOK / "scratch/E/bulut")
    if bulut_dir not in sys.path:
        sys.path.insert(0, bulut_dir)

    import torch
    import ortak as O

    torch.set_num_threads(4)
    daraltici = O.Daraltici(KOK, ayrinti_yol=KOK / "scratch/E/veri_faz2/ayrinti.jsonl")
    sinif_to_idx, idx_to_sinif = O.sinif_yukle(KOK)

    alanlar = _alanlari_yukle(O)
    print("Alanlar yükleniyor (ön-işleme bir kez yapılır)...")
    hazir_alanlar = []
    for ad, items in alanlar:
        X, ys = _gorselleri_hazirla(O, daraltici, items)
        n_harf = sum(1 for y in ys if y != NEG_AD)
        n_neg = sum(1 for y in ys if y == NEG_AD)
        print(f"  {ad:22s}: {n_harf} harf, {n_neg} neg")
        hazir_alanlar.append((ad, X, ys, n_harf, n_neg))

    sonuclar = []
    model_bilgi = []

    for m_ad, m_yol, arch in MODELLER:
        if not m_yol.is_file():
            print(f"[ATLANDI - YOK] {m_ad}: {m_yol}")
            continue
        boyut_mb = m_yol.stat().st_size / (1024 * 1024)
        uyari = ""
        try:
            model, yuklu_arch, _nc = O.model_yukle(m_yol, device="cpu", arch=arch)
        except ValueError as e:
            # Eski canlı checkpoint'te inf/NaN running_var olabilir; salt-okunur ölçüm için ham yükle ve raporla
            import torch.nn as nn
            from torchvision import models
            uyari = f"SONLU_OLMAYAN ({str(e).split(':')[-1].strip()})"
            print(f"  [UYARI] {m_ad}: {uyari}")
            sd = torch.load(m_yol, map_location="cpu", weights_only=True)
            model = models.mobilenet_v2(weights=None)
            model.classifier[1] = nn.Linear(model.last_channel, len(idx_to_sinif))
            model.load_state_dict(sd)
            model.eval()
            yuklu_arch = arch
        # Varsa doğrulanmış kalibrasyon bilgisini oku (bilgi amaçlı; canlı kıyas ham softmax)
        T_kal = 1.0
        kj = m_yol.parent / "kalibrasyon.json"
        if kj.is_file():
            T_kal = float(json.loads(kj.read_text(encoding="utf-8"))["temperature"])

        print(f"\n=== {m_ad} ({yuklu_arch}, {boyut_mb:.1f} MB) {uyari} ===")
        # Tekil CPU gecikme ölçümü (30 örnek)
        ornek_x = hazir_alanlar[0][1][:1]
        with torch.inference_mode():
            for _ in range(5):
                _ = model(ornek_x)
            t0 = time.perf_counter()
            for _ in range(30):
                _ = model(ornek_x)
            cpu_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
        model_bilgi.append((m_ad, yuklu_arch, boyut_mb, cpu_ms, T_kal, uyari))

        for ad, X, ys, n_harf, n_neg in hazir_alanlar:
            if X is None:
                continue
            probs_list = []
            with torch.inference_mode():
                for i in range(0, len(X), 32):
                    probs_list.append(torch.softmax(model(X[i : i + 32]), dim=1))
            probs = torch.cat(probs_list, dim=0)
            confs, preds = probs.max(dim=1)

            top1_dogru = 0
            kabul_say = 0
            kabul_dogru = 0
            neg_fp = 0
            for i, y in enumerate(ys):
                p_lbl = idx_to_sinif[int(preds[i].item())]
                c = float(confs[i].item())
                kabul = (p_lbl != NEG_AD) and (c >= CONF_ESIK)
                if y == NEG_AD:
                    if kabul:
                        neg_fp += 1
                else:
                    if p_lbl == y:
                        top1_dogru += 1
                    if kabul:
                        kabul_say += 1
                        if p_lbl == y:
                            kabul_dogru += 1

            top1_pct = 100.0 * top1_dogru / max(1, n_harf)
            kabul_kapsam = 100.0 * kabul_say / max(1, n_harf)
            kabul_kesinlik = 100.0 * kabul_dogru / max(1, kabul_say) if kabul_say else 0.0
            print(
                f"  {ad:22s} | Top-1 {top1_dogru:3d}/{n_harf:3d} (%{top1_pct:5.1f}) | "
                f"≥0.6 {kabul_dogru:3d}/{kabul_say:3d} (kes=%{kabul_kesinlik:5.1f}, kap=%{kabul_kapsam:5.1f}) | "
                f"neg_FP {neg_fp}/{n_neg}"
            )
            sonuclar.append({
                "model": m_ad,
                "arch": yuklu_arch,
                "alan": ad,
                "n_harf": n_harf,
                "n_neg": n_neg,
                "top1_dogru": top1_dogru,
                "top1_pct": round(top1_pct, 2),
                "kabul_say": kabul_say,
                "kabul_dogru": kabul_dogru,
                "kabul_kesinlik": round(kabul_kesinlik, 2),
                "kabul_kapsam": round(kabul_kapsam, 2),
                "neg_fp": neg_fp,
                "cpu_ms": round(cpu_ms, 1),
                "boyut_mb": round(boyut_mb, 1),
            })

    # Markdown raporu yaz
    md = [
        "# Canlı / Kardeş Proje Yan Yana A/B Kıyaslama Raporu",
        "",
        "Hiçbir canlı veya kardeş projeye dokunulmadan salt-okunur ölçülmüştür (`conf_threshold=0.6`, ham softmax).",
        "",
        "## 1. Modeller",
        "",
        "| Model | Mimari | Boyut | CPU (1 glif) | Doğrulama Sıcaklık `T*` | Not |",
        "|---|---|---:|---:|---:|---|",
    ]
    for m_ad, arch, mb, ms, tk, uyari in model_bilgi:
        md.append(f"| `{m_ad}` | `{arch}` | {mb:.1f} MB | {ms:.1f} ms | {tk:.4f} | {uyari or 'temiz'} |")

    md.extend(["", "## 2. Alan Bazlı Top-1 Doğruluk Özeti (%)", ""])
    alan_adlari = [x[0] for x in hazir_alanlar]
    header = "| Model | " + " | ".join(f"`{a}`" for a in alan_adlari) + " |"
    sep = "|---|" + "|".join("---:" for _ in alan_adlari) + "|"
    md.extend([header, sep])
    by_ma = {(r["model"], r["alan"]): r for r in sonuclar}
    for m_ad, _arch, _mb, _ms, _tk, _uy in model_bilgi:
        cells = []
        for a in alan_adlari:
            r = by_ma.get((m_ad, a))
            cells.append(f"{r['top1_dogru']}/{r['n_harf']} (**%{r['top1_pct']:.1f}**)" if r else "—")
        md.append(f"| `{m_ad}` | " + " | ".join(cells) + " |")

    md.extend([
        "",
        "## 3. Ayrıntılı Tablo (`conf >= 0.6` Kabul Kesinliği, Kapsam ve Negatif Sahte Pozitif)",
        "",
        "| Alan | Model | Top-1 | ≥0.6 Kabul (doğru/kabul) | Kesinlik | Kapsam | `harf_degil` FP |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for a in alan_adlari:
        for m_ad, _arch, _mb, _ms, _tk, _uy in model_bilgi:
            r = by_ma.get((m_ad, a))
            if not r:
                continue
            neg_str = f"{r['neg_fp']}/{r['n_neg']}" if r["n_neg"] > 0 else "—"
            md.append(
                f"| `{a}` | `{m_ad}` | {r['top1_dogru']}/{r['n_harf']} (%{r['top1_pct']:.1f}) | "
                f"{r['kabul_dogru']}/{r['kabul_say']} | %{r['kabul_kesinlik']:.1f} | %{r['kabul_kapsam']:.1f} | {neg_str} |"
            )

    md.extend([
        "",
        "## 4. Notlar",
        "- `public_holdout` içindeki görseller `gokturk_public/data/holdout` klasöründen doğrudan okunmuştur (stil/sentetik).",
        "- `studio_val (n=500)` ve `arc_engraved (n=380)` deterministik tabakalı örneklemdir (`seed=42`).",
        "- Gerçek holdout setleri (`holdout_yeni_kaynak`, `holdout_ayni_yazma`, `holdout_yeni_tas`) `dar` kırpmayla ölçülmüştür.",
        "- Canlı `gokturk_public`, `E:\\gokturk_verify` ve `E:\\gokturk_vision` şu an 39-sınıflı `mobilenet_v2` yükler (`idx_to_class.json` birebir aynı); **`faz2_mobil_s123` (8.9 MB) sıfır kod değişikliğiyle doğrudan değiştirilebilir (drop-in)**.",
    ])

    rapor_yol = Path(__file__).resolve().parent / "RAPOR-CANLI-AB.md"
    rapor_yol.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nRapor yazıldı: {rapor_yol}")


if __name__ == "__main__":
    main()
