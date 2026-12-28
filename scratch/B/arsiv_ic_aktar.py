"""Seçilmiş 12 [IC01]-[IC12] (turk-tili.com 𐰱 eşleşmeleri + Han'ın yüklediği E41 görselleri)
ve 32 makro taşı ([K01]-[K16], [E01]-[E16]) mevcut yerel-arsiv-sicili.csv kayıtlarını
BOZMADAN etiketleme aracına ekler.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B))
import arsiv_aktar as AA

ARSIV_ROOT = Path(r"C:\Users\pc\Downloads\Göktürk Anıtları Resim ve Çizimleri\Orkhon Runestone")
PAFTA_IC_JSON = B / "arsiv_pafta_ic/pafta_ic_listesi.json"
UPLOAD_DIR = Path(r"C:\Users\pc\.gemini\antigravity\brain\e61d8a7b-f260-4101-8d27-fe3a9cdb440a\.user_uploaded")

IC_SECIM = [
    ("IC01", UPLOAD_DIR / "media_1798396568462_fb7da0f7.jpg", "arsiv-kemchik-chigrak-e41", "[IC01] Hemçik-Çırgaqı E41 — taş foto (Han yüklemesi)", "han-upload/e41_tas.jpg", "taş yazıt (Han yüklemesi)"),
    ("IC02", UPLOAD_DIR / "media_1798396568461_0b04928b.jpg", "arsiv-kemchik-chigrak-e41", "[IC02] Hemçik-Çırgaqı E41 — estampaj (Han yüklemesi)", "han-upload/e41_estampaj.jpg", "estampaj (Han yüklemesi)"),
    ("IC03", ARSIV_ROOT / "2 Yenisey/Yenisey Kemchik Chigrak E41/2648.jpg", "arsiv-kemchik-chigrak-e41", "[IC03] Hemçik-Çırgaqı E41 (2648.jpg)", "2 Yenisey/Yenisey Kemchik Chigrak E41/2648.jpg", "taş yazıt (yerel arşiv)"),
    ("IC04", ARSIV_ROOT / "2 Yenisey/Yenisey Kemchik Chigrak E41/2649.jpg", "arsiv-kemchik-chigrak-e41", "[IC04] Hemçik-Çırgaqı E41 (2649.jpg)", "2 Yenisey/Yenisey Kemchik Chigrak E41/2649.jpg", "taş yazıt (yerel arşiv)"),
    ("IC05", ARSIV_ROOT / "2 Yenisey/Yenisey Kemchik Chigrak E41/2652.jpg", "arsiv-kemchik-chigrak-e41", "[IC05] Hemçik-Çırgaqı E41 (2652.jpg)", "2 Yenisey/Yenisey Kemchik Chigrak E41/2652.jpg", "taş yazıt (yerel arşiv)"),
    ("IC06", ARSIV_ROOT / "2 Yenisey/Yenisey Kemchik Chigrak E41/2822.jpg", "arsiv-kemchik-chigrak-e41", "[IC06] Hemçik-Çırgaqı E41 (2822.jpg)", "2 Yenisey/Yenisey Kemchik Chigrak E41/2822.jpg", "taş yazıt (yerel arşiv)"),
    ("IC07", ARSIV_ROOT / "2 Yenisey/Yenisey Kemchik Chigrak E41/2823.jpg", "arsiv-kemchik-chigrak-e41", "[IC07] Hemçik-Çırgaqı E41 (2823.jpg)", "2 Yenisey/Yenisey Kemchik Chigrak E41/2823.jpg", "taş yazıt (yerel arşiv)"),
    ("IC08", ARSIV_ROOT / "2 Yenisey/Yenisey Uyk Turan E3/491.jpg", "arsiv-uyk-turan-e3", "[IC08] Uyuk-Turan E3 (491.jpg)", "2 Yenisey/Yenisey Uyk Turan E3/491.jpg", "taş yazıt (yerel arşiv)"),
    ("IC09", ARSIV_ROOT / "2 Yenisey/Yenisey Uyk Turan E3/493.jpg", "arsiv-uyk-turan-e3", "[IC09] Uyuk-Turan E3 (493.jpg)", "2 Yenisey/Yenisey Uyk Turan E3/493.jpg", "taş yazıt (yerel arşiv)"),
    ("IC10", ARSIV_ROOT / "2 Yenisey/Yenisey Uyk Turan E3/702.jpg", "arsiv-uyk-turan-e3", "[IC10] Uyuk-Turan E3 (702.jpg)", "2 Yenisey/Yenisey Uyk Turan E3/702.jpg", "taş yazıt (yerel arşiv)"),
    ("IC11", ARSIV_ROOT / "1 Orhon/34 Orhon Del Uul/2477.jpg", "arsiv-del-uul", "[IC11] Del Uul (2477.jpg)", "1 Orhon/34 Orhon Del Uul/2477.jpg", "taş yazıt (yerel arşiv)"),
    ("IC12", ARSIV_ROOT / "1 Orhon/34 Orhon Del Uul/9382.jpg", "arsiv-del-uul", "[IC12] Del Uul (9382.jpg)", "1 Orhon/34 Orhon Del Uul/9382.jpg", "taş yazıt (yerel arşiv)"),
]


def kopyala_ve_satir(kod: str, src: Path, grup: str, baslik: str, rel: str, ortam: str, mevcut_shas: set[str], mevcut_adlar: set[str]) -> dict | None:
    if not src.is_file():
        raise FileNotFoundError(f"Kaynak dosya yok: {src}")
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
        if max(im.size) > AA.KENAR:
            im = im.copy()
            im.thumbnail((AA.KENAR, AA.KENAR), Image.LANCZOS)
            islemler.append(f"uzun kenar {AA.KENAR} px'e kucultuldu")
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

    sha256 = hashlib.sha256(govde).hexdigest()
    if sha256 in mevcut_shas:
        print(f"  [ATLANDI - SHA zaten var] {kod} {src.name}")
        return None

    slug = AA.temiz_slug(Path(rel).parent.name + "-" + Path(rel).stem, 30)
    hedef_ad = f"arsiv-{kod.lower()}-{slug}{uz}"
    if hedef_ad in mevcut_adlar or (AA.HEDEF / hedef_ad).exists():
        print(f"  [ATLANDI - dosya adı var] {hedef_ad}")
        return None

    (AA.HEDEF / hedef_ad).write_bytes(govde)
    mevcut_shas.add(sha256)
    mevcut_adlar.add(hedef_ad)

    return {
        "dosya": f"pipeline/data/real_kaynak_arsiv/{hedef_ad}",
        "baslik": baslik,
        "kaynak_sayfa": "",
        "lisans": "Yerel arşiv (Han)",
        "lisans_url": "",
        "yazar": "Han yüklemesi" if "Han yüklemesi" in baslik else "Yerel arşiv",
        "atif": f"Orkhon Runestone / turk-tili.com 𐰱 eşleşmesi — {rel}",
        "indirme_tarihi": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": sha256,
        "grup": grup,
        "durum": "kullanilabilir",
        "ortam": ortam,
        "oncelik": "1",
        "en": str(ew),
        "boy": str(eh),
        "commons_dosya": "",
        "orijinal_sha1": sha1,
        "orijinal_en": str(ow),
        "orijinal_boy": str(oh),
        "islem": "; ".join(islemler) or "yok (ozgun dosya)",
        "lisans_notu": "Han'ın yerel arşivi/yüklemesi; paylaşmadan önce kaynak telifi kontrol edilmeli",
        "inceleme": "turk-tili.com 𐰱 (iç) odaklı görsel ön-denetimden geçti",
        "kaynak_rel": rel,
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not AA.SICIL.is_file():
        sys.exit(f"HATA: {AA.SICIL} bulunamadı.")
    eski_satirlar = list(csv.DictReader(open(AA.SICIL, encoding="utf-8-sig")))
    print(f"Mevcut yerel arşiv satırı: {len(eski_satirlar)}")

    mevcut_shas = {r["sha256"] for r in eski_satirlar}
    mevcut_adlar = {Path(r["dosya"]).name for r in eski_satirlar}
    # Commons real_kaynak sha256 değerlerini de ekle
    commons_sicil = AA.KOK / "veri/lisans-sicili.csv"
    if commons_sicil.is_file():
        for r in csv.DictReader(open(commons_sicil, encoding="utf-8-sig")):
            if r.get("sha256"):
                mevcut_shas.add(r["sha256"])

    yeni_ic = []
    for kod, src, grup, baslik, rel, ortam in IC_SECIM:
        sat = kopyala_ve_satir(kod, src, grup, baslik, rel, ortam, mevcut_shas, mevcut_adlar)
        if sat:
            yeni_ic.append(sat)

    yeni_ke = []
    ke_data = json.loads(PAFTA_IC_JSON.read_text(encoding="utf-8"))
    for g_kod in ("K", "E"):
        for it in ke_data.get(g_kod, []):
            kod = it["kod"]
            src = Path(it["path"])
            rel = it["rel"]
            grup = AA.grup_bul(rel, it["klasor"], g_kod)
            baslik = AA.baslik_temiz(it["ad"], kod, rel)
            sat = kopyala_ve_satir(kod, src, grup, baslik, rel, "taş yazıt (yerel arşiv)", mevcut_shas, mevcut_adlar)
            if sat:
                yeni_ke.append(sat)

    tum = yeni_ic + yeni_ke + eski_satirlar
    tmp = AA.SICIL.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, AA.ALAN)
        w.writeheader()
        w.writerows(tum)
    tmp.replace(AA.SICIL)

    print(f"[OK] Eklendi: +{len(yeni_ic)} IC, +{len(yeni_ke)} K/E (mevcut {len(eski_satirlar)} korundu -> toplam {len(tum)} arşiv kaydı)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
