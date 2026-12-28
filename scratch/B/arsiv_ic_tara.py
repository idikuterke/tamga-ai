"""iç / ld / ş açısından zengin Orhun ve Yenisey taş anıtlarından yeni yakın çekim paftaları üretir."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B))
import arsiv_pafta_kur as A

CIKTI = B / "arsiv_pafta_ic"
ARSIV_KAYNAK = A.KOK / "pipeline/data/real_kaynak_arsiv"

GRUPLAR = {
    "K": [
        "1 Orhon/6 Kultegin's Memorial Complex",
        "1 Orhon/8 Tonyukuk's Memorial Complex",
        "1 Orhon/7 Bilge Kagan's Memorial Complex",
        "1 Orhon/15 Orhon El Etmish Bilge Kagan (Tariat Terh)",
        "1 Orhon/16 Orhon Tes",
        "1 Orhon/9 Orhon Kul Chur's Memorial Complex",
    ],
    "E": [
        "2 Yenisey/Yenisey Altyn  Kol E28",
        "2 Yenisey/Yenisey Altyn  Kol E29",
        "2 Yenisey/Yenisey Buy Bulun E42",
        "2 Yenisey/Yenisey Abakan E48",
        "2 Yenisey/Yenisey Kezheelig Hovu E45",
        "2 Yenisey/Yenisey Elegest 3 E53",
        "2 Yenisey/Yenisey Elegest 4 Eer Hol E70",
        "2 Yenisey/Yenisey Uyk Turan E3",
    ],
}


def tum_mevcut_hashler():
    shas = set()
    phs = []
    for d in (A.KAYNAK, ARSIV_KAYNAK):
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if not p.is_file() or p.suffix.lower() not in A.IMG_EXT:
                continue
            shas.add(A.sha256_dosya(p))
            g = A.oku_cv(p, gri=True)
            if g is not None:
                phs.append((p.name, A.phash4(g)))
    return shas, phs


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--yeniden_tara", action="store_true")
    ap.add_argument("--override")
    ap.add_argument("--onizleme", action="store_true", help="Görsel eleme için ilk 48'i 2-3 paftada üret")
    a = ap.parse_args()

    CIKTI.mkdir(parents=True, exist_ok=True)
    havuz_yol = CIKTI / "havuz_ic.json"

    if a.yeniden_tara or not havuz_yol.exists():
        mevcut_shas, mevcut_phs = tum_mevcut_hashler()
        print(f"Mevcut kontrol edilen fotoğraf: {len(mevcut_shas)}", flush=True)
        havuz = {}
        for g_kod, rel_dirs in GRUPLAR.items():
            adaylar = []
            seen = set()
            for rdir in rel_dirs:
                base = A.ARSIV / rdir
                if not base.exists():
                    continue
                for p in sorted(base.iterdir()):
                    if not p.is_file() or p.suffix.lower() not in A.IMG_EXT:
                        continue
                    low = p.name.lower()
                    if any(w in low for w in A.BAD_NAME_WORDS):
                        continue
                    g = A.oku_cv(p, gri=True)
                    if g is None:
                        continue
                    h, w = g.shape
                    if max(w, h) < 800 or min(w, h) < 350:
                        continue
                    sha = A.sha256_dosya(p)
                    if sha in seen:
                        continue
                    if A.cakisma_var_mi(sha, g, mevcut_shas, mevcut_phs):
                        continue
                    seen.add(sha)
                    puan = A.puanla_gorsel(g, w, h, is_ms=False)
                    if puan < 0:
                        continue
                    adaylar.append({
                        "path": str(p),
                        "rel": str(p.relative_to(A.ARSIV)).replace("\\", "/"),
                        "klasor": rdir,
                        "en": w,
                        "boy": h,
                        "puan": round(float(puan), 2),
                        "sha256": sha,
                        "ad": A.kisa_ad(p, g_kod),
                    })
            adaylar.sort(key=lambda x: -x["puan"])
            # Dengeli çeşitlilik: klasör başı max 10
            per_dir = defaultdict(int)
            cesitli = []
            for it in adaylar:
                if per_dir[it["klasor"]] >= 10:
                    continue
                per_dir[it["klasor"]] += 1
                cesitli.append(it)
                if len(cesitli) >= 48:
                    break
            havuz[g_kod] = cesitli
            print(f"[HAVUZ {g_kod}] {len(adaylar)} temiz aday -> {len(cesitli)} üst aday", flush=True)
        havuz_yol.write_text(json.dumps(havuz, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        havuz = json.loads(havuz_yol.read_text(encoding="utf-8"))

    if a.override:
        ov = json.loads(Path(a.override).read_text(encoding="utf-8"))
        mevcut_shas, mevcut_phs = tum_mevcut_hashler()
        secim = {}
        for g_kod in ("K", "E"):
            lst = []
            for idx, rel in enumerate(ov.get(g_kod, []), 1):
                p = A.ARSIV / rel
                if not p.is_file():
                    raise FileNotFoundError(f"Yok: {p}")
                g = A.oku_cv(p, gri=True)
                h, w = g.shape
                sha = A.sha256_dosya(p)
                cak = A.cakisma_var_mi(sha, g, mevcut_shas, mevcut_phs)
                if cak:
                    print(f"UYARI çakışma: {rel} ({cak})", flush=True)
                lst.append({
                    "kod": f"{g_kod}{idx:02d}",
                    "path": str(p),
                    "rel": rel.replace("\\", "/"),
                    "klasor": str(p.parent.relative_to(A.ARSIV)).replace("\\", "/"),
                    "en": w,
                    "boy": h,
                    "sha256": sha,
                    "ad": A.kisa_ad(p, g_kod),
                })
            secim[g_kod] = lst
        A.pafta_ciz(secim["K"], f"Pafta 4 — Orhun (iç / ld / ş) Yakın Çekimler (K01–K{len(secim['K']):02d})", CIKTI / "pafta_4_orhun_ic_ld.jpg")
        A.pafta_ciz(secim["E"], f"Pafta 5 — Yenisey (altun / içre / yaş) Stelleri (E01–E{len(secim['E']):02d})", CIKTI / "pafta_5_yenisey_ic_ld.jpg")
        (CIKTI / "pafta_ic_listesi.json").write_text(json.dumps(secim, ensure_ascii=False, indent=2), encoding="utf-8")
    elif a.onizleme:
        for g_kod in ("K", "E"):
            items = [{**it, "kod": f"{g_kod}{idx:02d}"} for idx, it in enumerate(havuz[g_kod], 1)]
            for start in range(0, len(items), 16):
                chunk = items[start:start + 16]
                no = start // 16 + 1
                A.pafta_ciz(chunk, f"Önizleme {g_kod} #{no} ({g_kod}{start+1:02d}–{g_kod}{start+len(chunk):02d})", CIKTI / f"oniz_{g_kod}_{no}.jpg")
    print("[OK]", CIKTI)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
