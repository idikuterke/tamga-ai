"""Orkhon Runestone arşivinden (yalnız okuma) numaralı görsel seçki paftaları üretir.

Mevcut pipeline/data/real_kaynak/ içindeki 23 fotoğrafla SHA-256 ve pHash4 çakışması olanları eler.
Hiçbir mevcut dosyayı, etiketi veya lisans sicilini değiştirmez.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

B = Path(__file__).resolve().parent
KOK = B.parents[1]
ARSIV = Path(r"C:\Users\pc\Downloads\Göktürk Anıtları Resim ve Çizimleri\Orkhon Runestone")
KAYNAK = KOK / "pipeline/data/real_kaynak"
CIKTI = B / "arsiv_pafta"

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BAD_NAME_WORDS = ("harfli", "tablo", "map", "plan", "logo", "cizim", "çizim", "font", "stamp", "150px", "thumb")
PHASH_ESIK = 10


def oku_cv(yol: Path, gri: bool = False):
    buf = np.fromfile(str(yol), np.uint8)
    flag = cv2.IMREAD_GRAYSCALE if gri else cv2.IMREAD_COLOR
    return cv2.imdecode(buf, flag)


def phash(gri: np.ndarray) -> np.ndarray:
    d = cv2.dct(np.float32(cv2.resize(gri, (32, 32), interpolation=cv2.INTER_AREA)))[:8, :8].flatten()[1:]
    return d > np.median(d)


def phash4(gri: np.ndarray) -> list[np.ndarray]:
    return [phash(np.ascontiguousarray(np.rot90(gri, k))) for k in range(4)]


def sha256_dosya(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mevcut_hashler() -> tuple[set[str], list[tuple[str, list[np.ndarray]]]]:
    shas = set()
    phs = []
    for p in sorted(KAYNAK.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMG_EXT:
            continue
        shas.add(sha256_dosya(p))
        g = oku_cv(p, gri=True)
        if g is not None:
            phs.append((p.name, phash4(g)))
    return shas, phs


def cakisma_var_mi(sha: str, g: np.ndarray, mevcut_shas: set[str], mevcut_phs: list[tuple[str, list[np.ndarray]]]) -> str | None:
    if sha in mevcut_shas:
        return "sha256"
    h0 = phash(g)
    for ad, hs in mevcut_phs:
        if min(int(np.count_nonzero(h0 != h)) for h in hs) <= PHASH_ESIK:
            return f"phash:{ad}"
    return None


def kisa_ad(p: Path, grup: str) -> str:
    rel = p.relative_to(ARSIV)
    if len(rel.parts) >= 2:
        klasor = rel.parts[1]
        # Kısalt
        for rm in ("Yenisey ", "Orhon ", "Memorial Complex", "Memorial Coplex", "(", ")", "  "):
            klasor = klasor.replace(rm, " ")
        klasor = " ".join(klasor.split())[:28]
        return f"{klasor} / {p.name[:16]}"
    return p.name[:34]


def puanla_gorsel(g: np.ndarray, w: int, h: int, is_ms: bool = False) -> float:
    # Orta bölgeye odaklan (kenarlarda çerçeve/cetvel/duvar olabiliyor)
    gh, gw = g.shape
    y0, y1 = int(gh * 0.12), int(gh * 0.88)
    x0, x1 = int(gw * 0.12), int(gw * 0.88)
    mid = g[y0:y1, x0:x1]
    if mid.size < 100:
        return -1.0
    lap = cv2.Laplacian(mid, cv2.CV_32F).var()
    edges = cv2.Canny(mid, 60, 160)
    edge_density = float(np.mean(edges > 0))
    contrast = float(mid.std())
    # Çok beyaz veya çok siyah resimleri cezalandır
    mean_v = float(mid.mean())
    if mean_v < 20 or mean_v > 245 or contrast < 12:
        return -1.0
    res_bonus = min(1.5, max(w, h) / 1000.0)
    if is_ms:
        # El yazmasında çok yoğun çizgi Çince sütun veya hasar olabilir; dengeli yoğunluk tercih edilir
        if edge_density < 0.015:
            return -1.0
        # Orta yoğunlukta (0.04 - 0.16) runik el yazmaları daha net
        dens_score = 1.0 - min(1.0, abs(edge_density - 0.09) / 0.12)
        return res_bonus * 20 + dens_score * 35 + min(contrast, 80) * 0.3 + min(lap, 600) * 0.02
    else:
        # Taş yazıtta yüksek kontrast + belirgin kenarlar + keskinlik
        if edge_density < 0.02:
            return -1.0
        return res_bonus * 20 + min(edge_density, 0.25) * 140 + min(contrast, 75) * 0.35 + min(lap, 800) * 0.02


def grup_dosyalari(grup: str) -> list[Path]:
    if grup == "Y":
        out = []
        for sub in ("2 Yenisey", "3 Talas"):
            base = ARSIV / sub
            if base.exists():
                for p in sorted(base.rglob("*")):
                    if p.is_file() and p.suffix.lower() in IMG_EXT:
                        out.append(p)
        return out
    if grup == "O":
        out = []
        for sub in ("1 Orhon", "5 Altay"):
            base = ARSIV / sub
            if base.exists():
                for p in sorted(base.rglob("*")):
                    if p.is_file() and p.suffix.lower() in IMG_EXT:
                        out.append(p)
        return out
    if grup == "M":
        out = []
        tufan = ARSIV / "4 Tufan Yazmaları"
        if tufan.exists():
            for d in sorted(tufan.iterdir()):
                if not d.is_dir():
                    continue
                nm = d.name.lower()
                if any(nm.startswith(x) for x in ("mainz", "or", "turkic", "t ii", "u 5", "u 17", "u 18")):
                    for p in sorted(d.rglob("*")):
                        if p.is_file() and p.suffix.lower() in IMG_EXT:
                            out.append(p)
        irk = ARSIV / "9 Irk Bitig"
        if irk.exists():
            for p in sorted(irk.rglob("*")):
                if p.is_file() and p.suffix.lower() in IMG_EXT:
                    out.append(p)
        return out
    return []


def havuz_kur(mevcut_shas, mevcut_phs) -> dict[str, list[dict]]:
    havuz = {}
    for grup, min_kenar in (("Y", 750), ("O", 800), ("M", 600)):
        is_ms = grup == "M"
        dosyalar = grup_dosyalari(grup)
        adaylar = []
        seen_sha = set()
        for p in dosyalar:
            low = p.name.lower()
            if any(w in low for w in BAD_NAME_WORDS):
                continue
            try:
                g = oku_cv(p, gri=True)
                if g is None:
                    continue
                h, w = g.shape
                if max(w, h) < min_kenar or min(w, h) < 350:
                    continue
                sha = sha256_dosya(p)
                if sha in seen_sha:
                    continue
                if cakisma_var_mi(sha, g, mevcut_shas, mevcut_phs):
                    continue
                seen_sha.add(sha)
                puan = puanla_gorsel(g, w, h, is_ms=is_ms)
                if puan < 0:
                    continue
                klasor = str(p.parent.relative_to(ARSIV))
                adaylar.append({
                    "path": str(p),
                    "rel": str(p.relative_to(ARSIV)).replace("\\", "/"),
                    "klasor": klasor,
                    "en": w,
                    "boy": h,
                    "puan": round(float(puan), 2),
                    "sha256": sha,
                    "ad": kisa_ad(p, grup),
                })
            except Exception:
                continue
        adaylar.sort(key=lambda x: -x["puan"])
        # Çeşitlilik: aynı klasörden en fazla 2 (Y/O) veya 6 (M - Irk Bitig çok sayfa)
        per_dir = defaultdict(int)
        lim = 6 if is_ms else 2
        cesitli = []
        for a in adaylar:
            if per_dir[a["klasor"]] >= lim:
                continue
            per_dir[a["klasor"]] += 1
            cesitli.append(a)
            if len(cesitli) >= 64:
                break
        havuz[grup] = cesitli
        print(f"[HAVUZ {grup}] {len(dosyalar)} dosya tarandı -> {len(adaylar)} temiz aday -> {len(cesitli)} çeşitli üst aday", flush=True)
    return havuz


def font_yukle(boyut: int = 19):
    for fp in (
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if Path(fp).exists():
            return ImageFont.truetype(fp, boyut)
    return ImageFont.load_default()


def pafta_ciz(ogeler: list[dict], baslik: str, cikti_yol: Path, cols: int = 4) -> None:
    if not ogeler:
        return
    rows = (len(ogeler) + cols - 1) // cols
    tw, th = 560, 420
    pad = 8
    header_h = 34
    top_h = 56
    W = cols * tw + (cols + 1) * pad
    H = top_h + rows * (th + header_h) + (rows + 1) * pad

    tuval = Image.new("RGB", (W, H), (22, 24, 28))
    dr = ImageDraw.Draw(tuval)
    f_top = font_yukle(26)
    f_lbl = font_yukle(17)
    dr.text((16, 13), baslik, fill=(245, 245, 240), font=f_top)

    for i, it in enumerate(ogeler):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = top_h + pad + r * (th + header_h + pad)
        dr.rectangle((x, y, x + tw, y + header_h), fill=(38, 44, 54))
        etiket = f"{it['kod']} · {it['ad']} · {it['en']}×{it['boy']}"
        dr.text((x + 8, y + 7), etiket[:58], fill=(155, 220, 255), font=f_lbl)
        dr.rectangle((x, y + header_h, x + tw, y + header_h + th), fill=(12, 13, 16))
        try:
            with Image.open(it["path"]) as im:
                im = im.convert("RGB")
                im.thumbnail((tw - 4, th - 4), Image.LANCZOS)
                ox = x + (tw - im.width) // 2
                oy = y + header_h + (th - im.height) // 2
                tuval.paste(im, (ox, oy))
        except Exception as e:
            dr.text((x + 12, y + header_h + 12), f"HATA: {e}", fill=(255, 100, 100), font=f_lbl)

    tuval.save(cikti_yol, "JPEG", quality=90)
    print(f"[PAFTA] {cikti_yol} ({len(ogeler)} kare, {W}x{H})", flush=True)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--yeniden_tara", action="store_true", help="havuz.json olsa bile sıfırdan tara")
    ap.add_argument("--override", help="Seçilmiş göreli yolları içeren JSON ({'Y': [...], 'O': [...], 'M': [...]})")
    ap.add_argument("--yedek_pafta", action="store_true", help="Görsel eleme için 17-32 arası yedek paftaları da üret")
    a = ap.parse_args()

    CIKTI.mkdir(parents=True, exist_ok=True)
    havuz_yol = CIKTI / "havuz.json"

    if a.yeniden_tara or not havuz_yol.exists():
        mevcut_shas, mevcut_phs = mevcut_hashler()
        print(f"Mevcut real_kaynak: {len(mevcut_shas)} foto (sha256 + phash4 kontrolü aktif)", flush=True)
        havuz = havuz_kur(mevcut_shas, mevcut_phs)
        havuz_yol.write_text(json.dumps(havuz, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        havuz = json.loads(havuz_yol.read_text(encoding="utf-8"))

    if a.override:
        ov = json.loads(Path(a.override).read_text(encoding="utf-8"))
        secim = {}
        mevcut_shas, mevcut_phs = mevcut_hashler()
        for grup in ("Y", "O", "M"):
            lst = []
            for idx, rel in enumerate(ov.get(grup, []), 1):
                p = ARSIV / rel
                if not p.is_file():
                    raise FileNotFoundError(f"Override dosyası yok: {p}")
                g = oku_cv(p, gri=True)
                h, w = g.shape
                sha = sha256_dosya(p)
                cak = cakisma_var_mi(sha, g, mevcut_shas, mevcut_phs)
                if cak:
                    print(f"UYARI: {rel} mevcut fotoğrafla çakışıyor ({cak})", flush=True)
                lst.append({
                    "kod": f"{grup}{idx:02d}",
                    "path": str(p),
                    "rel": rel.replace("\\", "/"),
                    "klasor": str(p.parent.relative_to(ARSIV)),
                    "en": w,
                    "boy": h,
                    "sha256": sha,
                    "ad": kisa_ad(p, grup),
                })
            secim[grup] = lst
    else:
        secim = {}
        for grup in ("Y", "O", "M"):
            secim[grup] = [{**it, "kod": f"{grup}{idx:02d}"} for idx, it in enumerate(havuz[grup][:16], 1)]

    pafta_ciz(secim["Y"], "Pafta 1 — Yenisey & Talas Taş Yazıtları (Y01–Y" + f"{len(secim['Y']):02d})", CIKTI / "pafta_1_yenisey_talas.jpg")
    pafta_ciz(secim["O"], "Pafta 2 — Orhun & Altay Taş Yazıtları (O01–O" + f"{len(secim['O']):02d})", CIKTI / "pafta_2_orhon_altay.jpg")
    pafta_ciz(secim["M"], "Pafta 3 — Turfan Runik & Irk Bitig Yazmaları (M01–M" + f"{len(secim['M']):02d})", CIKTI / "pafta_3_yazmalar_eksik_harf.jpg")

    if a.yedek_pafta and not a.override:
        for grup, ad in (("Y", "yedek_1_yenisey_talas.jpg"), ("O", "yedek_2_orhon_altay.jpg"), ("M", "yedek_3_yazmalar.jpg")):
            ek = [{**it, "kod": f"{grup}{idx:02d}"} for idx, it in enumerate(havuz[grup][16:36], 17)]
            if ek:
                pafta_ciz(ek, f"Yedek — {grup} (17–{16 + len(ek)})", CIKTI / ad)

    (CIKTI / "pafta_listesi.json").write_text(json.dumps(secim, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Orkhon Runestone — Seçki Paftaları Özeti",
        "",
        "Öncelikli eksik/nadir harfler: `ş` (0), `iç` (0), `ld` (1), `ık` (4), `ny` (6), `p` (6).",
        "",
    ]
    for grup, bas in (
        ("Y", "Pafta 1 — Yenisey & Talas"),
        ("O", "Pafta 2 — Orhun & Altay"),
        ("M", "Pafta 3 — Turfan Runik & Irk Bitig"),
    ):
        md += [f"## {bas}", "", "| Kod | Klasör / Dosya | Çözünürlük | Göreli Yol |", "|---|---|---|---|"]
        for it in secim[grup]:
            md.append(f"| `{it['kod']}` | {it['ad']} | {it['en']}×{it['boy']} | `{it['rel']}` |")
        md.append("")
    (CIKTI / "PAFTA-OZET.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[OK] Tamamlandı -> {CIKTI}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
