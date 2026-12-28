"""Faz 2: real/ ve real_holdout/ kırpıntılarını birleştirip sızıntısız scratch/E/veri_faz2/ bölmesini kurar.

- holdout_yeni_kaynak (115 harf) ve holdout_ayni_yazma (184 harf): Faz 1 ile birebir aynı.
- holdout_yeni_tas: 6 yeni, eğitimde hiç görülmeyen anıt/yazma (~149 harf).
- dogrulama: eski 2 + 3 yeni çeşitli kaynak.
- egitim: kalan tüm etiketli fotoğraflar (38/38 sınıf!).
"""
from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

B = Path(__file__).resolve().parent
KOK = B.parents[2]
P_DATA = KOK / "pipeline/data"
CIKTI = KOK / "scratch/E/veri_faz2"

# Faz 1 ile birebir aynı kıyas holdout'ları
HOLDOUT_YENI_KAYNAK = {
    "astana-muze-stel",
    "bagatur-cigsi",
    "kul-tigin-anit",
    "kuli-cor",
    "agirsak-narin-kunta",
    "agirsak-utu-elga",
}
HOLDOUT_AYNI_YAZMA = {
    "irk-bitig-09",
    "irk-bitig-56",
}

# Yeni görülmemiş taş/yazma holdout'u (6 bağımsız anıt/yazma, nadir ic/ld eğitimde kalır)
HOLDOUT_YENI_TAS = {
    "arsiv-y10-yenisey-kyzyl-chiraa-1-e43-573",
    "arsiv-y08-yenisey-kyzyl-chiraa-2-e44-577",
    "arsiv-e08-yenisey-abakan-e48-754",
    "arsiv-o12-30-orhon-gurvalzhyn-uul-mounta",
    "arsiv-e02-yenisey-elegest-3-e53-643",
    "arsiv-e07-yenisey-elegest-3-e53-645",
    "arsiv-e09-yenisey-elegest-3-e53-601",
    "arsiv-e10-yenisey-elegest-3-e53-602",
    "arsiv-m14-mainz-377-t-ii-t-20-408-mainz0",
}

# Doğrulama: Faz 1'deki 2 + 3 yeni çeşitli kaynak
DOGRULAMA = {
    "irk-bitig-fal11",
    "tonyukuk-ozgun-11",
    "arsiv-y09-yenisey-kerbis-bary-e59-609",
    "arsiv-y11-yenisey-kerbis-bary-e59-611",
    "arsiv-m05-or-8212-1692-9384",
    "arsiv-o14-28-orhon-zuryin-ovoo-rock-i-ns",
}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    kaynak_dosyalar = {}
    labels = []
    ayrinti = []

    for sub in ("real", "real_holdout"):
        d = P_DATA / sub
        if not (d / "labels.jsonl").is_file():
            continue
        for line in open(d / "labels.jsonl", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            labels.append(r)
            kaynak_dosyalar[r["file"]] = d / "images" / r["file"]
        for line in open(d / "ayrinti.jsonl", encoding="utf-8"):
            if not line.strip():
                continue
            ayrinti.append(json.loads(line))

    foto_map = {r["file"]: r["foto"] for r in ayrinti}
    gruplar_foto = {
        "egitim": [],
        "dogrulama": [],
        "holdout_yeni_kaynak": [],
        "holdout_ayni_yazma": [],
        "holdout_yeni_tas": [],
    }

    for r in labels:
        f = foto_map[r["file"]]
        if f in HOLDOUT_YENI_KAYNAK:
            hedef = "holdout_yeni_kaynak"
        elif f in HOLDOUT_AYNI_YAZMA:
            hedef = "holdout_ayni_yazma"
        elif f in HOLDOUT_YENI_TAS:
            hedef = "holdout_yeni_tas"
        elif f in DOGRULAMA:
            hedef = "dogrulama"
        else:
            hedef = "egitim"
        gruplar_foto[hedef].append(r)

    if CIKTI.exists():
        arsiv = KOK / "_arsiv" / f"veri_faz2-{datetime.now():%Y%m%d-%H%M%S}"
        arsiv.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(CIKTI), str(arsiv))
        print("Eski veri_faz2 arşivlendi:", arsiv)

    CIKTI.mkdir(parents=True, exist_ok=True)
    with open(CIKTI / "ayrinti.jsonl", "w", encoding="utf-8") as fa:
        for r in ayrinti:
            fa.write(json.dumps(r, ensure_ascii=False) + "\n")

    for ad, liste in gruplar_foto.items():
        d = CIKTI / ad
        (d / "images").mkdir(parents=True, exist_ok=True)
        for r in liste:
            shutil.copy2(kaynak_dosyalar[r["file"]], d / "images" / r["file"])
        (d / "labels.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in liste),
            encoding="utf-8",
        )
        h = Counter(r["label"] for r in liste if r["label"] != "harf değil")
        neg = len(liste) - sum(h.values())
        fotolar = sorted({foto_map[r["file"]] for r in liste})
        print(f"{ad:22s} | foto={len(fotolar):2d} | harf={sum(h.values()):4d} | sinif={len(h):2d}/38 | neg={neg:3d}")

    # 38/38 kontrolü
    eg_harf = Counter(r["label"] for r in gruplar_foto["egitim"] if r["label"] != "harf değil")
    sema = json.loads((KOK / "gokturk_labels_v1_locked.json").read_text(encoding="utf-8"))
    tum_sinif = {c["id"] for c in sema["classes"]}
    eksik_eg = sorted(tum_sinif - set(eg_harf))
    if eksik_eg:
        print(f"UYARI: eğitimde eksik sınıflar: {eksik_eg}")
    else:
        print("[OK] eğitimde 38/38 sınıfın TAMAMI mevcut!")
    for nadir in ("syllable_ic", "cluster_ld", "sh_nopolar", "ny_nopolar", "syllable_ik", "p_nopolar"):
        print(f"  egitim[{nadir:12s}] = {eg_harf[nadir]}")

    # Kıyas holdout kontrolü
    hyk = sum(1 for r in gruplar_foto["holdout_yeni_kaynak"] if r["label"] != "harf değil")
    hay = sum(1 for r in gruplar_foto["holdout_ayni_yazma"] if r["label"] != "harf değil")
    print(f"[KIYAS] holdout_yeni_kaynak={hyk} (beklenen 115) | holdout_ayni_yazma={hay} (beklenen 184)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
