"""Faz 4: Uçtan uca yazıt okuyucu ve gerçek veri kıyaslama aracı (CLI).

Kullanımlar:
  1. Etiketli fotoğraf JSON'undan okuma:
     python yazit_oku.py --etiket-json C:/.../irk-bitig-06.json

  2. Ham görsel + YOLO11s-det modelinden okuma:
     python yazit_oku.py --gorsel C:/.../tas.jpg --yolo-model C:/.../best.pt

  3. Tüm bitti=True fotoğraflarda ablasyon kıyaslaması (Ham Top-1 vs Uyum vs Uyum+EDPT):
     python yazit_oku.py --kiyasla-bitti
     python yazit_oku.py --kiyasla-bitti --model ... --ikinci-model ... --rapor-cikti ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

KOK_VARSAYILAN = Path(r"C:\Users\pc\gokturk_studio")


def _modulleri_yukle(kok: Path):
    f_dir = str(Path(__file__).resolve().parent)
    if f_dir not in sys.path:
        sys.path.insert(0, f_dir)
    bulut_dir = str(kok / "scratch" / "E" / "bulut")
    if bulut_dir not in sys.path:
        sys.path.insert(0, bulut_dir)
    et_dir = str(kok / "scratch" / "B" / "etiketleme")
    if et_dir not in sys.path:
        sys.path.insert(0, et_dir)

    import cv2
    import numpy as np
    import torch
    import ortak as O
    import tahmin as T
    import satir_sirala as SS
    from sozluk_indeks import EDPTIndeks
    from cozucu import Faz4Cozucu

    return cv2, np, torch, O, T, SS, EDPTIndeks, Faz4Cozucu


def _dosya_sha256(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def _model_bilgi_oku(model_yol: Path, sicaklik_arg: str = "auto") -> tuple[float, dict]:
    """Model yanındaki best.json ve kalibrasyon.json bilgilerini okur, etkin T döner."""
    meta: dict = {}
    bj = model_yol.parent / "best.json"
    if bj.is_file():
        meta = json.loads(bj.read_text(encoding="utf-8"))

    if sicaklik_arg != "auto":
        return float(sicaklik_arg), meta

    kj = model_yol.parent / "kalibrasyon.json"
    if kj.is_file():
        kal = json.loads(kj.read_text(encoding="utf-8"))
        hedef_sha = meta.get("sha256") or _dosya_sha256(model_yol)
        if kal.get("sha256") == hedef_sha:
            return float(kal["temperature"]), meta
    return 1.0, meta


def _gorsel_oku(cv2, np, yol: Path):
    buf = np.fromfile(str(yol), np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise FileNotFoundError(f"Görsel okunamadı: {yol}")
    return im


def _toplu_siniflandir(
    cv2,
    np,
    torch,
    O,
    T,
    model,
    im,
    kutular: list[dict],
    aci: int,
    sicaklik: float = 1.0,
    batch_size: int = 32,
):
    """Verilen kutular için sıcaklık-ölçekli sınıf olasılık vektörlerini toplu CPU çıkarımıyla döner."""
    if not kutular:
        return []
    sicaklik = max(1e-4, float(sicaklik))
    tensorler = [O.tensor(T.kirp_dar(cv2, np, im, k, aci)) for k in kutular]
    tum_probs = []
    with torch.inference_mode():
        for i in range(0, len(tensorler), batch_size):
            batch = torch.stack(tensorler[i : i + batch_size], dim=0)
            logits = model(batch)
            probs = torch.softmax(logits / sicaklik, dim=1).numpy()
            tum_probs.extend(probs)
    return tum_probs


def _toplu_siniflandir_coklu(
    cv2,
    np,
    torch,
    O,
    T,
    modeller: list[tuple[object, float]],
    im,
    kutular: list[dict],
    aci: int,
    batch_size: int = 32,
):
    """Tek veya çoklu (model, sicaklik) listesiyle olasılık ortalaması döner."""
    if not kutular:
        return []
    p_ilk = _toplu_siniflandir(cv2, np, torch, O, T, modeller[0][0], im, kutular, aci, modeller[0][1], batch_size)
    if len(modeller) == 1:
        return p_ilk
    toplam = [p.copy() for p in p_ilk]
    for m, sc in modeller[1:]:
        pm = _toplu_siniflandir(cv2, np, torch, O, T, m, im, kutular, aci, sc, batch_size)
        for i in range(len(toplam)):
            toplam[i] += pm[i]
    adet = float(len(modeller))
    return [t / adet for t in toplam]


def _veri_faz2_bolme_haritasi(kok: Path) -> dict[str, str]:
    """ayrinti.jsonl + veri_faz2/*/labels.jsonl üzerinden foto -> bölme haritası çıkarır."""
    faz2 = kok / "scratch" / "E" / "veri_faz2"
    ayrinti_yol = faz2 / "ayrinti.jsonl"
    if not ayrinti_yol.is_file():
        return {}

    dosya_to_foto: dict[str, str] = {}
    with open(ayrinti_yol, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            dosya_to_foto[r["file"]] = r["foto"]

    foto_bolmeler: dict[str, set[str]] = defaultdict(set)
    for bolme in ("egitim", "dogrulama", "holdout_ayni_yazma", "holdout_yeni_kaynak", "holdout_yeni_tas"):
        lbl_yol = faz2 / bolme / "labels.jsonl"
        if not lbl_yol.is_file():
            continue
        with open(lbl_yol, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                fname = Path(r.get("file", r.get("path", ""))).name
                foto = dosya_to_foto.get(fname)
                if foto:
                    foto_bolmeler[foto].add(bolme)

    sonuc: dict[str, str] = {}
    for foto, bset in foto_bolmeler.items():
        for b in ("holdout_yeni_kaynak", "holdout_ayni_yazma", "holdout_yeni_tas", "dogrulama", "egitim"):
            if b in bset:
                sonuc[foto] = b
                break
    return sonuc


def _bolme_grubu(bolme: str | None) -> str:
    if bolme and bolme.startswith("holdout"):
        return "Holdout"
    if bolme in ("egitim", "dogrulama"):
        return "Eğitim/Doğrulama"
    return "Diğer"


def _nms_sinif_bazli(kutular: list[dict], iou_esik: float = 0.45) -> list[dict]:
    def _iou(a: dict, b: dict) -> float:
        ax0, ay0, ax1, ay1 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
        bx0, by0, bx1, by1 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
        ix0, iy0 = max(ax0, bx0), max(ay0, by0)
        ix1, iy1 = min(ax1, bx1), min(ay1, by1)
        iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(0.0, a["w"] * a["h"])
        area_b = max(0.0, b["w"] * b["h"])
        return inter / max(1e-9, area_a + area_b - inter)

    sonuc: list[dict] = []
    for tip in sorted({k.get("tip", "harf") for k in kutular}):
        grup = sorted((k for k in kutular if k.get("tip", "harf") == tip), key=lambda z: z.get("conf", 0.0), reverse=True)
        secilen: list[dict] = []
        for aday in grup:
            if all(_iou(aday, s) < iou_esik for s in secilen):
                secilen.append(aday)
        sonuc.extend(secilen)
    return sonuc


def _yolo_karolu_bul(cv2, yolo_model, im, karo: int = 640, ortusme: float = 0.25, conf: float = 0.25):
    H, W = im.shape[:2]
    adim = max(1, int(round(karo * (1.0 - ortusme))))
    xs = list(range(0, max(1, W - karo + 1), adim))
    if not xs or xs[-1] + karo < W:
        xs.append(max(0, W - karo))
    ys = list(range(0, max(1, H - karo + 1), adim))
    if not ys or ys[-1] + karo < H:
        ys.append(max(0, H - karo))

    ham_kutular: list[dict] = []
    for y0 in sorted(set(ys)):
        for x0 in sorted(set(xs)):
            tile = im[y0 : min(H, y0 + karo), x0 : min(W, x0 + karo)]
            res_list = yolo_model.predict(tile, conf=conf, verbose=False)
            for r in res_list:
                boxes = r.boxes
                if boxes is None:
                    continue
                names = r.names or {}
                for b in boxes:
                    bx0, by0, bx1, by1 = b.xyxy[0].tolist()
                    cls_id = int(b.cls[0].item())
                    score = float(b.conf[0].item())
                    etiket = str(names.get(cls_id, "harf")).lower()
                    ham_kutular.append({
                        "x": x0 + bx0,
                        "y": y0 + by0,
                        "w": max(1.0, bx1 - bx0),
                        "h": max(1.0, by1 - by0),
                        "conf": score,
                        "tip": "ayirici" if etiket == "ayirici" else "harf",
                        "etiket": "ayirici" if etiket == "ayirici" else None,
                    })
    return _nms_sinif_bazli(ham_kutular, iou_esik=0.45)


def _etiket_json_coz(
    json_yol: Path,
    kok: Path,
    cv2,
    np,
    torch,
    O,
    T,
    SS,
    modeller: list[tuple[object, float]],
    idx_to_sinif,
    cozucu,
) -> dict:
    veri = json.loads(json_yol.read_text(encoding="utf-8"))
    gorsel_yol = kok / veri["dosya"]
    aci = int(veri.get("aci", 0))
    W = float(veri.get("en", 0))
    H = float(veri.get("boy", 0))
    im = _gorsel_oku(cv2, np, gorsel_yol)
    if W <= 0 or H <= 0:
        H, W = im.shape[:2]

    secili_kutular = [
        k for k in veri.get("kutular", [])
        if (k.get("etiket") or "").strip() not in ("harf_degil", "okunamiyor", "")
    ]
    harf_kutulari = [k for k in secili_kutular if (k.get("etiket") or "").strip() != "ayirici"]
    olasiliklar = _toplu_siniflandir_coklu(cv2, np, torch, O, T, modeller, im, harf_kutulari, aci)
    kutu_prob = {k.get("id", f"_i{i}"): olasiliklar[i] for i, k in enumerate(harf_kutulari)}

    _satirlar, kelimeler = SS.yaziti_kelimelere_ayir(secili_kutular, W=W, H=H, aci=aci, rtl=True)

    satir_ciktilari: dict[int, list[dict]] = defaultdict(list)
    toplam_harf = ham_dogru = faz4_dogru = 0
    degisimler: list[dict] = []

    for kel in kelimeler:
        ks = kel["kutular"]
        probs = [kutu_prob[k["id"]] for k in ks]
        gercek = [k["etiket"] for k in ks]
        res = cozucu.coz_kelime(probs, idx_to_sinif=idx_to_sinif)
        for i, (g, h_p, f_p) in enumerate(zip(gercek, res["ham_top1_dizi"], res["en_iyi_dizi"])):
            toplam_harf += 1
            if h_p == g:
                ham_dogru += 1
            if f_p == g:
                faz4_dogru += 1
            if h_p != f_p:
                durum = "DUZELTME" if (f_p == g and h_p != g) else ("BOZMA" if (h_p == g and f_p != g) else "NOTR")
                d_kayit = next((d for d in res["degisen_konumlar"] if d["index"] == i), {})
                degisimler.append({
                    "foto": veri["foto"],
                    "satir": kel["satir"],
                    "kelime": kel["kelime"],
                    "gercek": g,
                    "once": h_p,
                    "sonra": f_p,
                    "once_p": d_kayit.get("once_p"),
                    "sonra_p": d_kayit.get("sonra_p"),
                    "neden": d_kayit.get("neden"),
                    "durum": durum,
                    "okuma": res["en_iyi_okuma"],
                })
        satir_ciktilari[kel["satir"]].append({
            "kelime": kel["kelime"],
            "ayirici_var": kel["ayirici_var"],
            "gercek_dizi": gercek,
            "cozum": res,
        })

    return {
        "foto": veri["foto"],
        "grup": veri.get("grup", ""),
        "aci": aci,
        "toplam_harf": toplam_harf,
        "ham_dogru": ham_dogru,
        "faz4_dogru": faz4_dogru,
        "degisimler": degisimler,
        "satirlar": [
            {"satir": s_idx, "kelimeler": satir_ciktilari[s_idx]}
            for s_idx in sorted(satir_ciktilari.keys())
        ],
    }


def _yazi_cikti_bas(sonuc: dict) -> None:
    print(f"=== {sonuc['foto']} (grup={sonuc['grup']}, aci={sonuc['aci']}°) ===")
    for st in sonuc["satirlar"]:
        uni = " ⁚ ".join(k["cozum"]["gokturkce"] for k in st["kelimeler"])
        lat = " ".join(
            f"{k['cozum']['en_iyi_okuma']}"
            + (f"[{k['cozum']['sozluk_eslesme']['tur']}]" if k["cozum"]["sozluk_eslesme"]["tur"] else "")
            for k in st["kelimeler"]
        )
        print(f"  Satır {st['satir'] + 1:02d}: {uni}")
        print(f"           → {lat}")
    n = sonuc["toplam_harf"]
    if n > 0:
        print(
            f"  Doğruluk: Ham Top-1 {sonuc['ham_dogru']}/{n} (%{100*sonuc['ham_dogru']/n:.1f}) "
            f"→ Faz 4 {sonuc['faz4_dogru']}/{n} (%{100*sonuc['faz4_dogru']/n:.1f})"
        )
    if sonuc["degisimler"]:
        print(f"  Değişen harf sayısı: {len(sonuc['degisimler'])}")
        for d in sonuc["degisimler"][:15]:
            print(
                f"    [{d['durum']}] s{d['satir']+1}k{d['kelime']+1}: "
                f"{d['once']}({d['once_p']}) → {d['sonra']}({d['sonra_p']}) "
                f"[gerçek={d['gercek']}, neden={d['neden']}]"
            )


def _modelleri_yukle_liste(model_yollari: list[Path], kok: Path, O, sicaklik_arg: str):
    yuklu = []
    aciklamalar = []
    for mp in model_yollari:
        mp = mp.resolve()
        if not mp.is_file():
            raise FileNotFoundError(f"Sınıflandırıcı model bulunamadı: {mp}")
        sc, meta = _model_bilgi_oku(mp, sicaklik_arg=sicaklik_arg)
        m, arch, _nc = O.model_yukle(mp, device="cpu")
        try:
            rel = mp.relative_to(kok).as_posix()
        except ValueError:
            rel = str(mp)
        seed = meta.get("seed", "?")
        ep = meta.get("epoch", "?")
        yuklu.append((m, sc))
        aciklamalar.append(f"`{rel}` (`{arch}`, seed={seed}, ep={ep}, T={sc:.4f})")
    return yuklu, aciklamalar


def _kiyasla_bitti(args, kok: Path) -> None:
    cv2, np, torch, O, T, SS, EDPTIndeks, Faz4Cozucu = _modulleri_yukle(kok)
    torch.set_num_threads(4)

    model_yollari = [Path(args.model) if args.model else T.varsayilan_model_bul(kok)]
    if args.ikinci_model:
        model_yollari.append(Path(args.ikinci_model))

    t0 = time.time()
    modeller, aciklamalar = _modelleri_yukle_liste(model_yollari, kok, O, args.sicaklik)
    _s2i, idx_to_sinif = O.sinif_yukle(kok)
    indeks = EDPTIndeks(kok)
    print(f"Modeller: {' + '.join(aciklamalar)} | EDPT dizin: {len(indeks.seq_to_words)} dizi ({time.time()-t0:.1f} sn)")

    coz_uyum = Faz4Cozucu(
        indeks,
        lambda_harm=args.lambda_harm,
        lambda_soft=args.lambda_soft,
        lambda_edpt_exact=0.0,
        lambda_edpt_stem=0.0,
    )
    coz_tam = Faz4Cozucu(
        indeks,
        lambda_harm=args.lambda_harm,
        lambda_soft=args.lambda_soft,
        lambda_edpt_exact=args.lambda_edpt_exact,
        lambda_edpt_stem=args.lambda_edpt_stem,
    )

    bolme_harita = _veri_faz2_bolme_haritasi(kok)
    et_dir = kok / "scratch" / "B" / "etiketler"

    foto_verileri = []
    for p in sorted(et_dir.glob("*.json")):
        veri = json.loads(p.read_text(encoding="utf-8"))
        if not veri.get("bitti"):
            continue
        secili = [k for k in veri.get("kutular", []) if (k.get("etiket") or "").strip() not in ("harf_degil", "okunamiyor", "")]
        harfler = [k for k in secili if (k.get("etiket") or "").strip() != "ayirici"]
        if not harfler:
            continue
        im = _gorsel_oku(cv2, np, kok / veri["dosya"])
        aci = int(veri.get("aci", 0))
        W = float(veri.get("en", im.shape[1]))
        H = float(veri.get("boy", im.shape[0]))
        probs = _toplu_siniflandir_coklu(cv2, np, torch, O, T, modeller, im, harfler, aci)
        kutu_prob = {harfler[i]["id"]: probs[i] for i in range(len(harfler))}
        _satirlar, kelimeler = SS.yaziti_kelimelere_ayir(secili, W=W, H=H, aci=aci, rtl=True)
        foto = veri["foto"]
        bolme = bolme_harita.get(foto)
        foto_verileri.append({
            "foto": foto,
            "grup": veri.get("grup", ""),
            "aci": aci,
            "bolme": bolme,
            "bolme_grup": _bolme_grubu(bolme),
            "kelimeler": kelimeler,
            "kutu_prob": kutu_prob,
        })

    def _olcum_calistir(cozucu):
        ozet_grup: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        ozet_bolme: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        foto_sonuclari = []
        degisimler = []
        eslesen_kelime = defaultdict(lambda: [0, 0, 0])

        for fv in foto_verileri:
            f_ham = f_f4 = f_n = 0
            f_satirlar: dict[int, list[dict]] = defaultdict(list)
            for kel in fv["kelimeler"]:
                ks = kel["kutular"]
                probs = [fv["kutu_prob"][k["id"]] for k in ks]
                gercek = [k["etiket"] for k in ks]
                res = cozucu.coz_kelime(probs, idx_to_sinif=idx_to_sinif)
                tur = res["sozluk_eslesme"]["tur"]
                eslesen_kelime[fv["bolme_grup"]][2] += 1
                if tur == "exact":
                    eslesen_kelime[fv["bolme_grup"]][0] += 1
                elif tur == "stem":
                    eslesen_kelime[fv["bolme_grup"]][1] += 1

                for i, (g, h_p, f_p) in enumerate(zip(gercek, res["ham_top1_dizi"], res["en_iyi_dizi"])):
                    f_n += 1
                    if h_p == g:
                        f_ham += 1
                    if f_p == g:
                        f_f4 += 1
                    if h_p != f_p:
                        durum = "DUZELTME" if (f_p == g and h_p != g) else ("BOZMA" if (h_p == g and f_p != g) else "NOTR")
                        dk = next((d for d in res["degisen_konumlar"] if d["index"] == i), {})
                        degisimler.append({
                            "foto": fv["foto"],
                            "bolme_grup": fv["bolme_grup"],
                            "bolme": fv["bolme"] or "bilinmiyor",
                            "satir": kel["satir"],
                            "kelime": kel["kelime"],
                            "gercek": g,
                            "once": h_p,
                            "sonra": f_p,
                            "once_p": dk.get("once_p"),
                            "sonra_p": dk.get("sonra_p"),
                            "neden": dk.get("neden"),
                            "durum": durum,
                            "okuma": res["en_iyi_okuma"],
                        })
                f_satirlar[kel["satir"]].append(res)

            for hedef, anahtar in ((ozet_grup, fv["bolme_grup"]), (ozet_bolme, fv["bolme"] or "bilinmiyor")):
                hedef[anahtar][0] += f_ham
                hedef[anahtar][1] += f_f4
                hedef[anahtar][2] += f_n

            foto_sonuclari.append({
                "foto": fv["foto"],
                "bolme": fv["bolme"] or "bilinmiyor",
                "bolme_grup": fv["bolme_grup"],
                "aci": fv["aci"],
                "ham": f_ham,
                "faz4": f_f4,
                "n": f_n,
                "satirlar": f_satirlar,
            })

        return {
            "ozet_grup": dict(ozet_grup),
            "ozet_bolme": dict(ozet_bolme),
            "foto_sonuclari": foto_sonuclari,
            "degisimler": degisimler,
            "eslesen_kelime": dict(eslesen_kelime),
        }

    r_uyum = _olcum_calistir(coz_uyum)
    r_tam = _olcum_calistir(coz_tam)

    satirlar_md: list[str] = [
        "# Faz 4 Raporu: Olasılıksal Yazıt Çözücü Ablasyon Kıyaslaması",
        "",
        f"- **Model(ler):** {' + '.join(aciklamalar)}",
        f"- **Değerlendirilen fotoğraf:** {len(foto_verileri)} (`bitti=True`)",
        f"- **EDPT ters dizin:** {len(indeks.seq_to_words)} benzersiz dizi / {indeks.edpt_dict.total_entries} madde başı",
        f"- **Ağırlıklar:** `lambda_harm={args.lambda_harm}`, `lambda_soft={args.lambda_soft}`, `lambda_edpt_exact={args.lambda_edpt_exact}`, `lambda_edpt_stem={args.lambda_edpt_stem}`, `max_lex_gain=1.8`",
        "",
        "## 1. Ana Kıyaslama (Eğitim/Doğrulama vs Holdout)",
        "",
        "| Küme | Harf (n) | Ham Top-1 | Faz 4 (Sadece Uyum) | Faz 4 (Uyum + EDPT) | Düzeltme / Bozma / Nötr |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for grp in ("Holdout", "Eğitim/Doğrulama"):
        g_u = r_uyum["ozet_grup"].get(grp, [0, 0, 0])
        g_t = r_tam["ozet_grup"].get(grp, [0, 0, 0])
        n = g_t[2]
        if n == 0:
            continue
        dg = [d for d in r_tam["degisimler"] if d["bolme_grup"] == grp]
        duz = sum(1 for d in dg if d["durum"] == "DUZELTME")
        boz = sum(1 for d in dg if d["durum"] == "BOZMA")
        notr = sum(1 for d in dg if d["durum"] == "NOTR")
        satirlar_md.append(
            f"| **{grp}** | {n} | {g_t[0]}/{n} (%{100*g_t[0]/n:.2f}) | "
            f"{g_u[1]}/{n} (%{100*g_u[1]/n:.2f}) | "
            f"{g_t[1]}/{n} (%{100*g_t[1]/n:.2f}) | +{duz} / -{boz} / {notr} |"
        )

    top_ham = sum(v[0] for v in r_tam["ozet_grup"].values())
    top_u = sum(v[1] for v in r_uyum["ozet_grup"].values())
    top_t = sum(v[1] for v in r_tam["ozet_grup"].values())
    top_n = sum(v[2] for v in r_tam["ozet_grup"].values())
    dg_all = r_tam["degisimler"]
    satirlar_md.append(
        f"| **TOPLAM** | {top_n} | {top_ham}/{top_n} (%{100*top_ham/top_n:.2f}) | "
        f"{top_u}/{top_n} (%{100*top_u/top_n:.2f}) | "
        f"{top_t}/{top_n} (%{100*top_t/top_n:.2f}) | "
        f"+{sum(1 for d in dg_all if d['durum']=='DUZELTME')} / "
        f"-{sum(1 for d in dg_all if d['durum']=='BOZMA')} / "
        f"{sum(1 for d in dg_all if d['durum']=='NOTR')} |"
    )

    satirlar_md.extend([
        "",
        "## 2. Alt Bölme Dağılımı",
        "",
        "| Alt Bölme | n | Ham Top-1 | Sadece Uyum | Uyum + EDPT | Fark (Uyum+EDPT) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for bolme in ("holdout_yeni_kaynak", "holdout_ayni_yazma", "holdout_yeni_tas", "dogrulama", "egitim", "bilinmiyor"):
        if bolme not in r_tam["ozet_bolme"]:
            continue
        gu = r_uyum["ozet_bolme"][bolme]
        gt = r_tam["ozet_bolme"][bolme]
        n = gt[2]
        fark = gt[1] - gt[0]
        satirlar_md.append(
            f"| `{bolme}` | {n} | {gt[0]}/{n} (%{100*gt[0]/n:.1f}) | "
            f"{gu[1]}/{n} (%{100*gu[1]/n:.1f}) | {gt[1]}/{n} (%{100*gt[1]/n:.1f}) | {fark:+d} |"
        )

    satirlar_md.extend(["", "## 3. Sözlük Eşleşme Oranı (Kelime Bazlı)", ""])
    for grp, (ex, st, tot) in sorted(r_tam["eslesen_kelime"].items()):
        satirlar_md.append(
            f"- **{grp}:** tam={ex}/{tot} (%{100*ex/max(1,tot):.1f}), kök+ek={st}/{tot} (%{100*st/max(1,tot):.1f}), toplam={ex+st}/{tot} (%{100*(ex+st)/max(1,tot):.1f})"
        )

    satirlar_md.extend([
        "",
        "## 4. Fotoğraf Bazlı Özet",
        "",
        "| Fotoğraf | Bölme | Açı | n | Ham Top-1 | Uyum | Uyum+EDPT | Fark |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    u_by_foto = {x["foto"]: x for x in r_uyum["foto_sonuclari"]}
    for ft in r_tam["foto_sonuclari"]:
        fu = u_by_foto[ft["foto"]]
        fark = ft["faz4"] - ft["ham"]
        satirlar_md.append(
            f"| `{ft['foto']}` | `{ft['bolme']}` | {ft['aci']}° | {ft['n']} | "
            f"{ft['ham']} | {fu['faz4']} | {ft['faz4']} | {fark:+d} |"
        )

    satirlar_md.extend([
        "",
        "## 5. Değişen Harf Kayıtları (Uyum + EDPT)",
        "",
        "| Durum | Fotoğraf | Bölme | Önce (p) | Sonra (p) | Gerçek | Neden | Okuma |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for d in r_tam["degisimler"]:
        satirlar_md.append(
            f"| {d['durum']} | `{d['foto']}` | `{d['bolme']}` | "
            f"`{d['once']}` ({d['once_p']}) | `{d['sonra']}` ({d['sonra_p']}) | "
            f"`{d['gercek']}` | {d['neden']} | `{d['okuma']}` |"
        )
    if not r_tam["degisimler"]:
        satirlar_md.append("| — | Değişen harf yok | — | — | — | — | — | — |")

    satirlar_md.extend(["", "## 6. Örnek Çözülmüş Satırlar", ""])
    ornek_fotolar = [
        "irk-bitig-06",
        "irk-bitig-07",
        "arsiv-y10-yenisey-kyzyl-chiraa-1-e43-573",
        "arsiv-o12-30-orhon-gurvalzhyn-uul-mounta",
        "kul-tigin-anit",
    ]
    t_by_foto = {x["foto"]: x for x in r_tam["foto_sonuclari"]}
    for of in ornek_fotolar:
        if of not in t_by_foto:
            continue
        ft = t_by_foto[of]
        satirlar_md.append(f"### `{of}` (`{ft['bolme']}`, açı={ft['aci']}°)")
        for s_idx in sorted(ft["satirlar"].keys())[:3]:
            ks = ft["satirlar"][s_idx]
            uni = " ⁚ ".join(k["gokturkce"] for k in ks)
            lat = " ".join(
                f"{k['en_iyi_okuma']}"
                + (f"[{k['sozluk_eslesme']['tur']}]" if k["sozluk_eslesme"]["tur"] else "")
                for k in ks
            )
            satirlar_md.append(f"- Satır {s_idx + 1:02d}: `{uni}` → {lat}")
        satirlar_md.append("")

    rapor_yol = Path(args.rapor_cikti) if args.rapor_cikti else (Path(__file__).resolve().parent / "RAPOR-FAZ4.md")
    rapor_yol.write_text("\n".join(satirlar_md) + "\n", encoding="utf-8")

    print("\n".join(satirlar_md[:32]))
    print(f"\nRapor yazıldı: {rapor_yol}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Faz 4 Göktürkçe Yazıt Okuyucu")
    parser.add_argument("--kok", default=str(KOK_VARSAYILAN), help="gokturk_studio kök dizini")
    parser.add_argument("--model", default=None, help="Sınıflandırıcı .pt yolu (varsayılan: en_iyi/best_model.pt)")
    parser.add_argument("--ikinci-model", default=None, help="İsteğe bağlı 2. model .pt yolu (olasılık ortalaması)")
    parser.add_argument("--sicaklik", default="auto", help="auto (kalibrasyon.json) veya sabit float (ör. 1.0)")
    parser.add_argument("--rapor-cikti", default=None, help="İsteğe bağlı rapor çıktı yolu")
    parser.add_argument("--etiket-json", default=None, help="Etiketli fotoğraf JSON yolu")
    parser.add_argument("--gorsel", default=None, help="Ham yazıt görsel yolu (YOLO gerektirir)")
    parser.add_argument("--yolo-model", default=None, help="YOLO11s-det ağırlık dosyası (.pt)")
    parser.add_argument("--aci", type=int, default=0, help="Ham görsel için döndürme açısı (0/90/180/270)")
    parser.add_argument("--cikti-json", default=None, help="JSON çıktı dosyası")
    parser.add_argument("--cikti-md", default=None, help="Markdown çıktı dosyası")
    parser.add_argument("--kiyasla-bitti", action="store_true", help="Tüm bitti=True fotoğraflarda ablasyon kıyasla")
    parser.add_argument("--lambda-harm", type=float, default=1.6)
    parser.add_argument("--lambda-soft", type=float, default=0.7)
    parser.add_argument("--lambda-edpt-exact", type=float, default=1.2)
    parser.add_argument("--lambda-edpt-stem", type=float, default=0.6)
    args = parser.parse_args()

    kok = Path(args.kok)

    if args.kiyasla_bitti:
        _kiyasla_bitti(args, kok)
        return

    if args.etiket_json:
        cv2, np, torch, O, T, SS, EDPTIndeks, Faz4Cozucu = _modulleri_yukle(kok)
        torch.set_num_threads(4)
        model_yollari = [Path(args.model) if args.model else T.varsayilan_model_bul(kok)]
        if args.ikinci_model:
            model_yollari.append(Path(args.ikinci_model))
        modeller, _acik = _modelleri_yukle_liste(model_yollari, kok, O, args.sicaklik)
        _s2i, idx_to_sinif = O.sinif_yukle(kok)
        indeks = EDPTIndeks(kok)
        cozucu = Faz4Cozucu(
            indeks,
            lambda_harm=args.lambda_harm,
            lambda_soft=args.lambda_soft,
            lambda_edpt_exact=args.lambda_edpt_exact,
            lambda_edpt_stem=args.lambda_edpt_stem,
        )
        sonuc = _etiket_json_coz(Path(args.etiket_json), kok, cv2, np, torch, O, T, SS, modeller, idx_to_sinif, cozucu)
        _yazi_cikti_bas(sonuc)
        if args.cikti_json:
            Path(args.cikti_json).write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    if args.gorsel:
        if not args.yolo_model:
            parser.error("--gorsel modu için --yolo-model zorunludur.")
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.stderr.write(
                "Hata: 'ultralytics' paketi kurulu değil. Ham görselden YOLO11s-det kutu bulmak için "
                "önce `pip install ultralytics` çalıştırın (veya etiketli JSON için --etiket-json kullanın).\n"
            )
            sys.exit(2)

        cv2, np, torch, O, T, SS, EDPTIndeks, Faz4Cozucu = _modulleri_yukle(kok)
        torch.set_num_threads(4)
        model_yollari = [Path(args.model) if args.model else T.varsayilan_model_bul(kok)]
        if args.ikinci_model:
            model_yollari.append(Path(args.ikinci_model))
        modeller, _acik = _modelleri_yukle_liste(model_yollari, kok, O, args.sicaklik)
        _s2i, idx_to_sinif = O.sinif_yukle(kok)
        indeks = EDPTIndeks(kok)
        cozucu = Faz4Cozucu(
            indeks,
            lambda_harm=args.lambda_harm,
            lambda_soft=args.lambda_soft,
            lambda_edpt_exact=args.lambda_edpt_exact,
            lambda_edpt_stem=args.lambda_edpt_stem,
        )
        yolo = YOLO(args.yolo_model)
        im = _gorsel_oku(cv2, np, Path(args.gorsel))
        H, W = im.shape[:2]
        kutular = _yolo_karolu_bul(cv2, yolo, im)
        for i, k in enumerate(kutular):
            k["id"] = f"y{i}"
        harf_kutulari = [k for k in kutular if k.get("tip") != "ayirici"]
        probs = _toplu_siniflandir_coklu(cv2, np, torch, O, T, modeller, im, harf_kutulari, args.aci)
        kutu_prob = {harf_kutulari[i]["id"]: probs[i] for i in range(len(harf_kutulari))}
        _satirlar, kelimeler = SS.yaziti_kelimelere_ayir(kutular, W=W, H=H, aci=args.aci, rtl=True)
        satir_cikti = defaultdict(list)
        for kel in kelimeler:
            res = cozucu.coz_kelime([kutu_prob[k["id"]] for k in kel["kutular"]], idx_to_sinif=idx_to_sinif)
            satir_cikti[kel["satir"]].append(res)
        md_lines = [f"# Yazıt Okuması: `{Path(args.gorsel).name}`", ""]
        for s_idx in sorted(satir_cikti.keys()):
            uni = " ⁚ ".join(k["gokturkce"] for k in satir_cikti[s_idx])
            lat = " ".join(k["en_iyi_okuma"] for k in satir_cikti[s_idx])
            md_lines.append(f"- Satır {s_idx+1:02d}: `{uni}` → {lat}")
        print("\n".join(md_lines))
        if args.cikti_md:
            Path(args.cikti_md).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        if args.cikti_json:
            Path(args.cikti_json).write_text(
                json.dumps({"gorsel": args.gorsel, "satirlar": dict(satir_cikti)}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return

    parser.print_help()


if __name__ == "__main__":
    main()
