"""Faz 3: bitti=True işaretli, Faz 2 holdout dışı fotoğraflardan YOLO-det (0=harf, 1=ayirici) veri seti üretir."""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

B = Path(__file__).resolve().parent
KOK = B.parents[2]
sys.path.insert(0, str(KOK / "scratch/D"))
sys.path.insert(0, str(KOK / "scratch/B/etiketleme"))

import sunucu as S
import yolo_donustur as YD

ETIKET_DIR = KOK / "scratch/B/etiketler"
VERI_FAZ2 = KOK / "scratch/E/veri_faz2"
CIKTI = VERI_FAZ2 / "yolo_det"


def holdout_fotolari() -> set[str]:
    out = set()
    ay_yol = VERI_FAZ2 / "ayrinti.jsonl"
    if not ay_yol.is_file():
        raise FileNotFoundError(f"Önce bol_faz2.py çalıştırılmalı: {ay_yol}")
    foto_map = {r["file"]: r["foto"] for r in map(json.loads, open(ay_yol, encoding="utf-8"))}
    for h_ad in ("holdout_yeni_kaynak", "holdout_ayni_yazma", "holdout_yeni_tas"):
        lp = VERI_FAZ2 / h_ad / "labels.jsonl"
        if lp.is_file():
            for line in open(lp, encoding="utf-8"):
                if line.strip():
                    out.add(foto_map[json.loads(line)["file"]])
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    holdout_set = holdout_fotolari()
    fotolar = S.tum_fotograflari_yukle()

    secilen = []
    atlanan = {}
    for p in sorted(ETIKET_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        fid = d["foto"]
        neden = None
        if fid in holdout_set:
            neden = "faz2 holdout"
        elif fid not in fotolar:
            neden = "sicilde yok"
        elif not d.get("bitti"):
            neden = "bitti değil"
        elif any(b.get("etiket") is None for b in d.get("kutular", [])):
            neden = "etiketsiz kutu var"
        elif any(b.get("etiketleyen") != "Han" for b in d.get("kutular", [])):
            neden = "etiketleyen Han değil"
        elif not d.get("kutular"):
            neden = "kutu yok"
        if neden:
            atlanan[fid] = neden
        else:
            secilen.append((d, fotolar[fid]))

    print(f"Seçilen bitti=True fotoğraf: {len(secilen)} | Atlanan: {len(atlanan)}")
    if len(secilen) < 2:
        sys.exit("HATA: YOLO-det için yeterli fotoğraf yok.")

    # Grup bazında val seç (~%20; en az 1 taş grubu ve 1 el yazması grubu val'da olsun)
    grup_kutu = {}
    grup_ortam = {}
    for d, meta in secilen:
        g = meta["grup"]
        grup_kutu[g] = grup_kutu.get(g, 0) + len(d["kutular"])
        grup_ortam[g] = meta.get("ortam", "").lower()

    val_gruplari = set()
    # Önce küçük bir taş grubu
    tas_g = sorted((g for g in grup_kutu if "taş" in grup_ortam[g]), key=lambda g: (grup_kutu[g], g))
    yaz_g = sorted((g for g in grup_kutu if "taş" not in grup_ortam[g]), key=lambda g: (grup_kutu[g], g))
    if tas_g:
        val_gruplari.add(tas_g[0])
    if yaz_g:
        val_gruplari.add(yaz_g[0])
    # Eğer hala toplamın %18'inin altındaysa ek küçük gruplar ekle (en az 2 grup train'de kalsın)
    toplam_kutu = sum(grup_kutu.values())
    val_kutu = sum(grup_kutu[g] for g in val_gruplari)
    for g in sorted(grup_kutu, key=lambda g: (grup_kutu[g], g)):
        if g in val_gruplari:
            continue
        if len(grup_kutu) - len(val_gruplari) <= 2:
            break
        if val_kutu >= 0.18 * toplam_kutu:
            break
        val_gruplari.add(g)
        val_kutu += grup_kutu[g]

    if CIKTI.exists():
        arsiv = KOK / "_arsiv" / f"yolo_det-{datetime.now():%Y%m%d-%H%M%S}"
        arsiv.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(CIKTI), str(arsiv))
        print("Eski yolo_det arşivlendi:", arsiv)

    for split in ("train", "val"):
        (CIKTI / "images" / split).mkdir(parents=True, exist_ok=True)
        (CIKTI / "labels" / split).mkdir(parents=True, exist_ok=True)

    say = {"train": [0, 0, 0], "val": [0, 0, 0]}
    with open(CIKTI / "kaynak.jsonl", "w", encoding="utf-8") as fk:
        for d, meta in secilen:
            t = "val" if meta["grup"] in val_gruplari else "train"
            im = cv2.imdecode(np.fromfile(str(meta["yol"]), np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            for ek, karo_im, satirlar in YD.foto_isle(im, d, karo=640, ort=0.25):
                ad = f"{d['foto']}__{ek}"
                ok, buf = cv2.imencode(".jpg", karo_im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if not ok:
                    continue
                (CIKTI / "images" / t / f"{ad}.jpg").write_bytes(buf.tobytes())
                (CIKTI / "labels" / t / f"{ad}.txt").write_text("\n".join(satirlar) + ("\n" if satirlar else ""), encoding="utf-8")
                say[t][0] += 1
                say[t][1] += sum(1 for x in satirlar if x.startswith("0 "))
                say[t][2] += sum(1 for x in satirlar if x.startswith("1 "))
                fk.write(json.dumps({"karo": ad, "taraf": t, "foto": d["foto"], "grup": meta["grup"], "ortam": meta.get("ortam", ""), "aci": d.get("aci", 0)}, ensure_ascii=False) + "\n")

    (CIKTI / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\nnames:\n  0: harf\n  1: ayirici\n", encoding="utf-8")
    ozet = {
        "secilen_foto": [d["foto"] for d, _ in secilen],
        "val_gruplari": sorted(val_gruplari),
        "karo_harf_ayirici": say,
        "atlanan_ozet": {k: v for k, v in sorted(atlanan.items())},
    }
    (CIKTI / "ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] YOLO-det hazır -> {CIKTI}")
    print(f"  train: {say['train'][0]} karo, {say['train'][1]} harf, {say['train'][2]} ayirici")
    print(f"  val  : {say['val'][0]} karo, {say['val'][1]} harf, {say['val'][2]} ayirici")
    print(f"  val grupları: {sorted(val_gruplari)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
