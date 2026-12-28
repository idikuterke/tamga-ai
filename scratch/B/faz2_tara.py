"""Faz 2A: Wikimedia Commons'ta daha once taranmamis yeni Gokturkce/Yenisey/Talas/El yazmasi aday taramasi.

Yalniz okuma ve listeleme yapar; indirme YAPMAZ, veri/lisans-sicili.csv dosyasina dokunmaz.
Mevcut scratch/B/ag.py (rate-limit + audit) ve scratch/B/lisans.py (v2) modullerini kullanir.
"""
from __future__ import annotations

import csv
import html
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

B = Path(__file__).resolve().parent
KOK = B.parents[1]
sys.path.insert(0, str(B))

import ag
import lisans

import urllib.parse

KATEGORILER = [
    ("kat-yenisey", "Category:Yenisei inscriptions"),
    ("kat-rus-runic", "Category:Runic inscriptions in Russia"),
    ("kat-kalbak", "Category:Kalbak-Tash"),
    ("kat-minusinsk", "Category:Minusinsk Museum"),
    ("kat-old-turkic-ms", "Category:Old Turkic manuscripts"),
    ("kat-old-turkic-insc", "Category:Old Turkic inscriptions"),
    ("kat-old-turkic-text", "Category:Old Turkic text"),
    ("kat-orkhon", "Category:Orkhon inscriptions"),
    ("kat-tonyukuk", "Category:Tonyukuk inscriptions"),
    ("kat-kultigin", "Category:Kul Tigin inscription"),
    ("kat-bilge", "Category:Bilge Khagan inscription"),
    ("kat-irk-bitig", "Category:Irk Bitig"),
    ("kat-talas", "Category:Talas inscriptions"),
    ("kat-khoshoo", "Category:Khoshoo Tsaidam"),
    ("kat-kyiv", "Category:Kyiv letter"),
    ("kat-tuva-museum", "Category:National Museum of Tuva"),
    ("kat-khakass-museum", "Category:Khakassian National Museum"),
]

ONEKLER = [
    ("onek-irk", "Irk_bitig"),
    ("onek-Irk", "Irk_Bitig"),
    ("onek-or8212", "Or.8212"),
    ("onek-baghatur", "Baghatur"),
    ("onek-yenisei", "Yenisei"),
    ("onek-minusinsk", "Minusinsk"),
    ("onek-kalbak", "Kalbak"),
    ("onek-kultegin", "Kultegin"),
    ("onek-kultigin", "Kultigin"),
    ("onek-tonyukuk", "Tonyukuk"),
    ("onek-bilge", "Bilge_K"),
    ("onek-kuli", "Kuli_Ch"),
    ("onek-tariat", "Tariat"),
    ("onek-terkhin", "Terkhin"),
    ("onek-karabalgasun", "Karabalgasun"),
    ("onek-ongin", "Ongi"),
    ("onek-orkhon", "Orkhon_"),
    ("onek-orhun", "Orhun_"),
    ("onek-gokturk", "Gokturk"),
    ("onek-ru-yenisey", "Енисейск"),
    ("onek-ru-uyuk", "Уюк"),
    ("onek-ru-elegest", "Элегест"),
    ("onek-ru-kalbak", "Калбак"),
    ("onek-ru-minusinsk", "Минусинск"),
    ("onek-ru-talas", "Талас"),
    ("onek-ru-bichiktu", "Бичикту"),
    ("onek-ru-altyn", "Алтын-К"),
]

SORGU_LISTESI = KATEGORILER + ONEKLER

POZITIF_KELIMELER = (
    "orkhon", "orhun", "yenisei", "yenisey", "tonyukuk", "kultegin", "kul tigin", "bilge",
    "irk bitig", "or.8212", "talas", "turfan", "dunhuang", "stele", "stela", "стела",
    "inscription", "надпись", "рун", "runic", "manuscript", "рукопись", "камень", "бичээс",
    "жазу", "yazıt", "yazma", "kalbak", "калбак", "uyuk", "уюк", "elege", "элегест",
    "minusinsk", "минусинск", "baghatur", "turkic", "тюркск", "göktürk", "gokturk",
    "tariat", "terkhin", "shine usu", "kuli chur", "ongin", "karabalgasun",
)

NEGATIF_KELIMELER = (
    "map", "karte", "карта", "diagram", "chart", "logo", "flag", "coat of arms",
    "coin", "banknote", "stamp", "poster", "cover", "building", "exterior", "museum building",
    "statue", "bust", "portrait", "drawing", "illustration", "vector", "table", "alphabet",
    "font", "unicode", "screenshot", "plaque", "sign", "modern",
)


def temiz_metin(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def puanla(baslik: str, aciklama: str, gruplar: list[str], en: int, boy: int) -> tuple[int, list[str]]:
    metin = f"{baslik} {aciklama}".lower()
    puan = 0
    nedenler = []
    if any(k in metin for k in ("irk bitig", "or.8212", "manuscript", "turfan", "dunhuang", "рукопись")):
        puan += 45
        nedenler.append("el yazması/fırça önceliği (ş/iç/çeşitlilik)")
    if any(k in metin for k in ("yenisei", "yenisey", "енисей", "туюк", "уюк", "элегест", "алтын-кёль", "калбак", "talas", "талас")):
        puan += 35
        nedenler.append("yeni yazıt bölgesi (Yenisey/Talas/Altay)")
    if any(k in metin for k in ("stele", "stela", "стела", "inscription", "надпись", "yazıt", "бичээс", "жазу", "руническ", "runic")):
        puan += 25
        nedenler.append("taş yazıt/runik eşleşmesi")
    if any(k in metin for k in ("orkhon", "orhun", "tonyukuk", "kultegin", "bilge", "тоныкөк", "бiлге", "күлтегін", "хөшөө цайдам")):
        puan += 20
        nedenler.append("Orhun grubu")
    if any(k in metin for k in ("close", "detail", "section", "fragment", "близко", "фрагмент", "yakın", "деталь")):
        puan += 15
        nedenler.append("yakın/detay çekim")
    for k in NEGATIF_KELIMELER:
        if k in metin:
            puan -= 18
    if max(en, boy) >= 2500:
        puan += 20
        nedenler.append("yüksek çözünürlük (>=2500px)")
    elif max(en, boy) >= 1500:
        puan += 10
    if "old turkic" in metin or "древнетюрк" in metin:
        puan += 12
    return puan, nedenler


def mevcut_dosyalar() -> tuple[set[str], set[str]]:
    sicil_ad = set()
    sicil_yol = KOK / "veri/lisans-sicili.csv"
    if sicil_yol.exists():
        for r in csv.DictReader(open(sicil_yol, encoding="utf-8-sig")):
            if r.get("commons_dosya"):
                sicil_ad.add(r["commons_dosya"])
    kunye_ad = set()
    kunye_yol = B / "kunye.json"
    if kunye_yol.exists():
        kunye_ad = set(json.loads(kunye_yol.read_text(encoding="utf-8")).keys())
    return sicil_ad, kunye_ad


def baslik_topla() -> dict[str, set[str]]:
    bulunan: dict[str, set[str]] = {}
    taranan_kat: set[str] = set()
    alt_katlar: list[tuple[str, str]] = []

    for etiket, kat in KATEGORILER:
        if kat in taranan_kat:
            continue
        taranan_kat.add(kat)
        print(f"[KAT] {etiket}: {kat}", flush=True)
        j = ag.api(
            list="categorymembers",
            cmtitle=kat,
            cmnamespace="6|14",
            cmlimit=100,
        )
        for item in j.get("query", {}).get("categorymembers", []):
            t = item.get("title", "")
            ns = item.get("ns")
            if ns == 6 and t.startswith("File:"):
                bulunan.setdefault(t, set()).add(etiket)
            elif ns == 14 and t.startswith("Category:") and t not in taranan_kat:
                alt_katlar.append((etiket + ">alt", t))

    # 1 seviye alt kategoriler (max 25 tane, hizli kalsin)
    for etiket, kat in alt_katlar[:25]:
        if kat in taranan_kat:
            continue
        taranan_kat.add(kat)
        print(f"[ALT-KAT] {kat}", flush=True)
        j = ag.api(
            list="categorymembers",
            cmtitle=kat,
            cmnamespace=6,
            cmtype="file",
            cmlimit=100,
        )
        for item in j.get("query", {}).get("categorymembers", []):
            t = item.get("title", "")
            if t.startswith("File:"):
                bulunan.setdefault(t, set()).add(etiket)

    for etiket, onek in ONEKLER:
        print(f"[ONEK] {etiket}: {onek}", flush=True)
        j = ag.api(
            list="allimages",
            aiprefix=onek,
            ailimit=60,
        )
        for item in j.get("query", {}).get("allimages", []):
            t = "File:" + item.get("name", "").replace("_", " ")
            if t != "File:":
                bulunan.setdefault(t, set()).add(etiket)

    return bulunan


def kunye_getir(basliklar: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i in range(0, len(basliklar), 50):
        paket = basliklar[i:i + 50]
        print(f"[KUNYE] {i + 1}-{i + len(paket)} / {len(basliklar)}", flush=True)
        j = ag.api(
            titles="|".join(paket),
            prop="imageinfo|categories",
            iiprop="url|size|mime|sha1|extmetadata",
            cllimit=500,
        )
        for page in j.get("query", {}).get("pages", []):
            if page.get("missing") or "imageinfo" not in page:
                continue
            ii = page["imageinfo"][0]
            em = ii.get("extmetadata", {})
            kisa_lis = temiz_metin(em.get("LicenseShortName", {}).get("value", ""))
            lis_url = (em.get("LicenseUrl", {}).get("value", "") or "").strip()
            kategoriler = [c["title"] for c in page.get("categories", [])]
            durum, sec_lis, lis_neden = lisans.karar(kisa_lis, lis_url, kategoriler)
            out[page["title"]] = {
                "dosya": page["title"],
                "sayfa": ii.get("descriptionurl") or ("https://commons.wikimedia.org/wiki/" + quote(page["title"].replace(" ", "_"))),
                "url": ii.get("url", ""),
                "mime": ii.get("mime", ""),
                "en": int(ii.get("width", 0)),
                "boy": int(ii.get("height", 0)),
                "bayt": int(ii.get("size", 0)),
                "sha1": ii.get("sha1", ""),
                "yazar": temiz_metin(em.get("Artist", {}).get("value", ""))[:120],
                "aciklama": temiz_metin(em.get("ImageDescription", {}).get("value", ""))[:300],
                "tarih": temiz_metin(em.get("DateTimeOriginal", {}).get("value", ""))[:40],
                "lisans_ham": kisa_lis,
                "lisans_url": lis_url,
                "lisans_karar": durum,
                "lisans_secilen": sec_lis,
                "lisans_neden": lis_neden,
            }
    return out


def rapor_yaz(adaylar: list[dict], ist: dict, cikti_md: Path) -> None:
    # Mevcut 23 indirilen fotoğraftan 0 harf etiketlenmiş taş fotoğraflarını listele
    sifir_tas = []
    sicil_yol = KOK / "veri/lisans-sicili.csv"
    etiket_dir = B / "etiketler"
    if sicil_yol.exists():
        for r in csv.DictReader(open(sicil_yol, encoding="utf-8-sig")):
            if r["durum"] != "kullanilabilir" or "taş" not in r.get("ortam", "").lower():
                continue
            fid = Path(r["dosya"]).stem
            ep = etiket_dir / f"{fid}.json"
            harf = 0
            if ep.exists():
                d = json.loads(ep.read_text(encoding="utf-8"))
                harf = sum(1 for b in d.get("kutular", []) if b.get("etiket") and b["etiket"] not in ("harf_degil", "ayirici", "okunamiyor"))
            if harf == 0:
                sifir_tas.append((fid, r["baslik"], r["ortam"], f"{r['en']}x{r['boy']}", r["lisans"]))

    ust = [a for a in adaylar if a["puan"] >= 20][:40]
    if len(ust) < 25:
        ust = adaylar[:40]

    satirlar = [
        "# Faz 2A — Yeni Yazıt & El Yazması Aday Raporu",
        "",
        f"Tarih: {datetime.now().strftime('%d.%m.%Y %H:%M')} · **İndirme yapılmadı**, yalnız lisanslı aday listesi.",
        "",
        "## Özet",
        f"- Toplam taranan başlık: **{ist['toplam_baslik']}** ({len(SORGU_LISTESI)} sorgu/kategori)",
        f"- Önceki sicilde/künyede zaten görülen (atlanan): **{ist['eski_atlanan']}**",
        f"- Yeni künye çekilen: **{ist['yeni_kunye']}**",
        f"- Lisans dağılımı (yeni): `{dict(ist['lisans_dagilimi'])}`",
        f"- **İzinli + JPEG/PNG + ≥900 px yeni aday: {len(adaylar)}**",
        "",
        "## En umut verici yeni adaylar (puan sıralı)",
        "",
        "| # | Puan | Dosya | Grup/Sorgu | Çözünürlük | Lisans | Yazar | Neden değerli |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, a in enumerate(ust, 1):
        ad_kisa = a["dosya"][5:] if a["dosya"].startswith("File:") else a["dosya"]
        ad_link = f"[{ad_kisa}]({a['sayfa']})"
        yazar = (a["yazar"] or "—").replace("|", "/")[:40]
        neden = "; ".join(a["nedenler"]).replace("|", "/") or "genel eşleşme"
        satirlar.append(
            f"| {i} | {a['puan']} | {ad_link} | {', '.join(a['gruplar'])} | {a['en']}×{a['boy']} | {a['lisans_secilen']} | {yazar} | {neden} |"
        )

    satirlar += [
        "",
        "## Hatırlatma: Eldeki 23 fotoğrafta hiç etiketlenmemiş taş yazıtlar",
        "",
        "Yeni indirme yapmadan bile hemen etiketlemeye hazır olan yüksek değerli taş fotoğrafları:",
        "",
        "| Dosya kimliği | Başlık | Ortam | Çözünürlük | Lisans |",
        "|---|---|---|---|---|",
    ]
    for fid, baslik, ortam, boy, lis in sifir_tas:
        satirlar.append(f"| `{fid}` | {baslik} | {ortam} | {boy} | {lis} |")

    satirlar += [
        "",
        "## Sonraki adım",
        "- İnceleyip indirmek istediklerini seçersen `indir.py` ile SHA-1 doğrulamalı indirip `veri/lisans-sicili.csv` siciline ekleriz.",
        "- Eksik harfler: `sh_nopolar` (0), `syllable_ic` (0), `cluster_ld` (1), `syllable_ik` (4), `ny_nopolar` (6), `p_nopolar` (6).",
    ]
    cikti_md.write_text("\n".join(satirlar) + "\n", encoding="utf-8")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sicil_ad, kunye_ad = mevcut_dosyalar()
    gorusulen = sicil_ad | kunye_ad

    try:
        bulunan = baslik_topla()
    except (ag.PolitikaReddi, ag.Bekle) as h:
        print(f"DURDU (Commons API sınırı): {h}", flush=True)
        return 2

    yeni_basliklar = sorted(t for t in bulunan if t not in gorusulen)
    eski_atlanan = len(bulunan) - len(yeni_basliklar)
    print(f"Toplam: {len(bulunan)} | Eski (atlanan): {eski_atlanan} | Yeni: {len(yeni_basliklar)}", flush=True)

    try:
        kunyeler = kunye_getir(yeni_basliklar)
    except (ag.PolitikaReddi, ag.Bekle) as h:
        print(f"DURDU (Commons API sınırı): {h}", flush=True)
        return 2

    lis_sayac = Counter(v["lisans_karar"] for v in kunyeler.values())
    adaylar = []
    for t, r in kunyeler.items():
        if r["lisans_karar"] != "izinli":
            continue
        if r["mime"] not in ("image/jpeg", "image/png"):
            continue
        if max(r["en"], r["boy"]) < 900:
            continue
        gruplar = sorted(bulunan.get(t, ()))
        puan, nedenler = puanla(t, r["aciklama"], gruplar, r["en"], r["boy"])
        adaylar.append({**r, "gruplar": gruplar, "puan": puan, "nedenler": nedenler})

    adaylar.sort(key=lambda x: (-x["puan"], -max(x["en"], x["boy"]), x["dosya"]))

    (B / "faz2_adaylar.json").write_text(json.dumps(adaylar, ensure_ascii=False, indent=1), encoding="utf-8")
    csv_alan = [
        "puan", "dosya", "gruplar", "en", "boy", "mime", "lisans_secilen", "lisans_url",
        "yazar", "tarih", "sayfa", "nedenler", "aciklama", "lisans_neden",
    ]
    with open(B / "faz2_adaylar.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, csv_alan)
        w.writeheader()
        for a in adaylar:
            row = {k: a.get(k, "") for k in csv_alan}
            row["gruplar"] = ", ".join(a["gruplar"])
            row["nedenler"] = "; ".join(a["nedenler"])
            w.writerow(row)

    ist = {
        "toplam_baslik": len(bulunan),
        "eski_atlanan": eski_atlanan,
        "yeni_kunye": len(kunyeler),
        "lisans_dagilimi": lis_sayac,
        "zaman": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    rapor_yaz(adaylar, ist, B / "FAZ2-ADAY-RAPORU.md")
    print(f"[OK] {len(adaylar)} yeni izinli foto aday kaydedildi -> {B / 'FAZ2-ADAY-RAPORU.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
