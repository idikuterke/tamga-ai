"""Seçki paftalarındaki 48 doğrulanmış Orkhon Runestone fotoğrafını etiketleme aracına aktarır.

Mevcut veri/lisans-sicili.csv, pipeline/data/real_kaynak/ ve scratch/B/etiketler/ dosyalarına DOKUNMAZ.
Çıktılar:
  - pipeline/data/real_kaynak_arsiv/arsiv-*.jpg
  - veri/yerel-arsiv-sicili.csv
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps

B = Path(__file__).resolve().parent
KOK = B.parents[1]
PAFTA_JSON = B / "arsiv_pafta/pafta_listesi.json"
HEDEF = KOK / "pipeline/data/real_kaynak_arsiv"
SICIL = KOK / "veri/yerel-arsiv-sicili.csv"
KENAR = 4000

ALAN = [
    "dosya", "baslik", "kaynak_sayfa", "lisans", "lisans_url", "yazar", "atif",
    "indirme_tarihi", "sha256", "grup", "durum", "ortam", "oncelik", "en", "boy",
    "commons_dosya", "orijinal_sha1", "orijinal_en", "orijinal_boy", "islem",
    "lisans_notu", "inceleme", "kaynak_rel",
]


def temiz_slug(s: str, maks: int = 32) -> str:
    s = s.lower()
    tr = str.maketrans("çğıöşüâîû", "cgiosuaiu")
    s = s.translate(tr)
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return (s[:maks].rstrip("-") or "yazit")


def grup_bul(rel: str, klasor: str, grup_kod: str) -> str:
    low = (rel + " " + klasor).lower()
    if "irk bitig" in low or "ırk bitig" in low or "or 8212 161" in low:
        return "irk-bitig"
    if "bilge kagan" in low or "bilge kağan" in low:
        return "bilge-kagan"
    if "kultegin" in low or "kul tigin" in low or "kül tigin" in low:
        return "kul-tigin"
    if "tonyukuk" in low:
        return "tonyukuk"
    if "kul chur" in low or "küli çor" in low or "kuli chur" in low:
        return "kuli-cor"
    # Aynı anıt/yazma klasöründeki tüm fotoğraflar tek gruba düşsün
    parca = Path(rel).parts
    ana = parca[1] if len(parca) >= 2 else klasor
    ana = re.sub(r"^\d+\s+", "", ana)
    ana = re.sub(r"^yenisey\s+", "", ana, flags=re.I)
    ana = re.sub(r"^orhon\s+", "", ana, flags=re.I)
    ana = re.sub(r"\[[^\]]*\]", "", ana)
    ana = re.sub(r"\([^)]*\)", "", ana)
    return "arsiv-" + temiz_slug(ana, 28)


def baslik_temiz(ad: str, kod: str, rel: str) -> str:
    dosya_adi = Path(rel).name
    kisa = ad.split(" / ", 1)[0].strip()
    return f"[{kod}] {kisa} ({dosya_adi})"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not PAFTA_JSON.exists():
        sys.exit(f"HATA: {PAFTA_JSON} bulunamadı.")
    secim = json.loads(PAFTA_JSON.read_text(encoding="utf-8"))
    HEDEF.mkdir(parents=True, exist_ok=True)
    SICIL.parent.mkdir(parents=True, exist_ok=True)

    satirlar = []
    kopyalanan = 0
    mevcut = 0

    for grup_kod in ("M", "Y", "O"):  # Önce M (eksik harfler için en üstte görünsün)
        for it in secim.get(grup_kod, []):
            src = Path(it["path"])
            if not src.is_file():
                sys.exit(f"HATA: Kaynak dosya yok: {src}")
            kod = it["kod"]
            rel = it["rel"]
            klasor = it["klasor"]

            raw = src.read_bytes()
            sha1 = hashlib.sha1(raw).hexdigest()
            with Image.open(io.BytesIO(raw)) as im0:
                ow, oh = im0.size
                fmt = im0.format or ""
                yon = im0.getexif().get(274, 1)
                im = ImageOps.exif_transpose(im0) if yon != 1 else im0
                islemler = []
                if yon != 1:
                    islemler.append("EXIF yonu uygulandi")
                if max(im.size) > KENAR:
                    im = im.copy()
                    im.thumbnail((KENAR, KENAR), Image.LANCZOS)
                    islemler.append(f"uzun kenar {KENAR} px'e kucultuldu")
                ew, eh = im.size
                uz = ".png" if fmt.upper() == "PNG" and not islemler else ".jpg"
                if islemler or fmt.upper() not in ("JPEG", "PNG"):
                    buf = io.BytesIO()
                    im.convert("RGB").save(buf, "JPEG", quality=95, subsampling=0)
                    govde = buf.getvalue()
                    uz = ".jpg"
                    islemler.append("yeniden kodlandi")
                else:
                    govde = raw

            ad_slug = temiz_slug(Path(rel).parent.name + "-" + Path(rel).stem, 30)
            hedef_ad = f"arsiv-{kod.lower()}-{ad_slug}{uz}"
            hedef_yol = HEDEF / hedef_ad
            if hedef_yol.exists():
                govde = hedef_yol.read_bytes()
                mevcut += 1
            else:
                hedef_yol.write_bytes(govde)
                kopyalanan += 1

            ortam = "el yazması (yerel arşiv)" if grup_kod == "M" else "taş yazıt (yerel arşiv)"
            oncelik = "1" if grup_kod == "M" else "2"
            grup = grup_bul(rel, klasor, grup_kod)
            satirlar.append({
                "dosya": f"pipeline/data/real_kaynak_arsiv/{hedef_ad}",
                "baslik": baslik_temiz(it["ad"], kod, rel),
                "kaynak_sayfa": "",
                "lisans": "Yerel arşiv (Han)",
                "lisans_url": "",
                "yazar": "Yerel arşiv",
                "atif": f"Orkhon Runestone yerel arşiv — {rel}",
                "indirme_tarihi": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "sha256": hashlib.sha256(govde).hexdigest(),
                "grup": grup,
                "durum": "kullanilabilir",
                "ortam": ortam,
                "oncelik": oncelik,
                "en": str(ew),
                "boy": str(eh),
                "commons_dosya": "",
                "orijinal_sha1": sha1,
                "orijinal_en": str(ow),
                "orijinal_boy": str(oh),
                "islem": "; ".join(islemler) or "yok (ozgun dosya)",
                "lisans_notu": "Han'ın yerel arşivinden aktarıldı; paylaşmadan önce kaynak telifi kontrol edilmeli",
                "inceleme": "görsel pafta ön-denetiminden geçti",
                "kaynak_rel": rel,
            })

    tmp = SICIL.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, ALAN)
        w.writeheader()
        w.writerows(satirlar)
    tmp.replace(SICIL)

    print(f"[OK] {len(satirlar)} kayıt yazıldı -> {SICIL} (yeni kopyalanan={kopyalanan}, zaten vardı={mevcut})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
