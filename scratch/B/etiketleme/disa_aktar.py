"""Han'ın etiketlediği kutuları kırpar ve KAYNAK GRUBU bazlı böler.

  python disa_aktar.py --dene              # yalnız özet, hiçbir şey yazmaz
  python disa_aktar.py                     # pipeline/data/real ve real_holdout
  python disa_aktar.py --egitim-grubu X    # X grubunu eğitime ayır (holdout'a daha önce atanmadıysa)
  python disa_aktar.py --test --kayit D --cikti T   # yalnız etiketleyen=TEST kayıtlar, yalnız geçici klasöre

Kurallar: gerçek kipte yalnız etiketleyen=="Han" kutular alınır. Aynı grup (aynı yazıt/el yazması) ve pHash'i
benzeyen fotoğraflar tek birimdir, iki tarafa bölünmez. Bir kez atanan grup taraf değiştirmez (bolme dosyası).
Yeni gruplar küçükten büyüğe holdout'a girer; holdout 300'e ulaşınca kalan gruplar eğitime gider.
Kırpma: kutu + %12 pay, kareye tamamlanır, kenar dışı kopyalanarak doldurulur; fotoğrafın açısı uygulanır; yeniden boyutlandırılmaz.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sunucu as S

VERI = S.KOK / "pipeline/data"
BOLME = S.KOK / "veri/real-bolme.json"
HEDEF = 300
PHASH_ESIK = 10
# Harf olmayan örnekler 05_evaluate.py'nin tanıdığı tek adla çıkar; özgün etiket ayrinti.jsonl'da kalır. okunamiyor hiç çıkmaz.
GECERSIZ = {"ayirici": "harf değil", "harf_degil": "harf değil"}
import re
LISANS_RE = re.compile(r"(CC0|Public domain|CC BY(-SA)? (2\.0|2\.5|3\.0|4\.0)( [a-z]{2,4})?|Yerel arşiv \(Han\))")   # Han kararı 18.12.2026 + yerel arşiv


def oku(yol, gri=False):
    im = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_GRAYSCALE if gri else cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise SystemExit(f"görüntü açılamadı: {yol}")
    return im


def phash(gri):
    d = cv2.dct(np.float32(cv2.resize(gri, (32, 32), interpolation=cv2.INTER_AREA)))[:8, :8].flatten()[1:]
    return d > np.median(d)


def phash4(gri):
    """0/90/180/270 derece; döndürülmüş kopyalar da yakalansın."""
    return [phash(np.ascontiguousarray(np.rot90(gri, k))) for k in range(4)]


def birlestir(fotolar, hashler, esik=PHASH_ESIK):
    """foto -> birim kökü. Aynı grup adı, aynı özgün sha1 ya da benzer pHash birleştirir."""
    ata = {f: f for f in fotolar}

    def kok(a):
        while ata[a] != a:
            a = ata[a]
        return a
    ilk = {}
    for f, r in fotolar.items():
        for anahtar in (("g", r["grup"]), ("s", r.get("orijinal_sha1") or f)):
            if anahtar in ilk:
                ata[kok(f)] = kok(ilk[anahtar])
            else:
                ilk[anahtar] = f
    ids = sorted(fotolar)
    benzer = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            m = min(int(np.count_nonzero(hashler[a][0] != h)) for h in hashler[b])
            if m <= esik:
                if kok(a) != kok(b):
                    benzer.append((a, b, m))
                ata[kok(a)] = kok(b)
    return {f: kok(f) for f in fotolar}, benzer


def bol(birim_sayi, birim_grup, onceki, egitim=(), hedef=HEDEF, dolu=()):
    """birim -> real | real_holdout. birim_sayi yalnız harfleri sayar; dolu = yalnız ayraç/harf değil içeren birimler."""
    out, holdout = {}, 0
    for b, gruplar in birim_grup.items():
        eski = {onceki[g] for g in gruplar if g in onceki}
        istek = {"real"} if any(g in egitim for g in gruplar) else set()
        if len(eski | istek) > 1:
            raise SystemExit(f"DUR: birbirine bağlı gruplar iki tarafa atanmış: {sorted(gruplar)}. Elle karar gerekli; hiçbir şey yazılmadı.")
        if eski | istek:
            out[b] = (eski | istek).pop()
            holdout += birim_sayi.get(b, 0) if out[b] == "real_holdout" else 0
    for b in sorted((b for b in birim_grup if b not in out and (birim_sayi.get(b) or b in dolu)), key=lambda b: (birim_sayi[b], sorted(birim_grup[b]))):
        out[b] = "real_holdout" if holdout < hedef else "real"
        holdout += birim_sayi[b] if out[b] == "real_holdout" else 0
    return out


def kirp(im, kutu, aci, pay=0.12):
    x, y, w, h = kutu["x"], kutu["y"], kutu["w"], kutu["h"]
    k = int(round(max(w, h) * (1 + 2 * pay)))
    x0, y0 = int(round(x + w / 2 - k / 2)), int(round(y + h / 2 - k / 2))
    H, W = im.shape[:2]
    sol, ust, sag, alt = max(0, -x0), max(0, -y0), max(0, x0 + k - W), max(0, y0 + k - H)
    p = im[max(0, y0):min(H, y0 + k), max(0, x0):min(W, x0 + k)]
    if sol or ust or sag or alt:
        p = cv2.copyMakeBorder(p, ust, alt, sol, sag, cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(np.rot90(p, -(aci // 90)))     # aci saat yönünde


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--dene", action="store_true")
    a.add_argument("--test", action="store_true")
    a.add_argument("--kayit", type=Path)
    a.add_argument("--cikti", type=Path)
    a.add_argument("--egitim-grubu", nargs="*", default=[])
    a = a.parse_args(argv)
    kayit, cikti, bolme, kisi = S.GERCEK_KAYIT, VERI, BOLME, "Han"
    if a.test:
        if not a.kayit or not a.cikti:
            raise SystemExit("--test için --kayit ve --cikti gerekli")
        if a.cikti.resolve().is_relative_to(VERI.resolve()) or a.kayit.resolve().is_relative_to(S.GERCEK_KAYIT.resolve()):
            raise SystemExit("--test gerçek klasörlere dokunamaz")
        kayit, cikti, bolme, kisi = a.kayit, a.cikti, a.cikti / "real-bolme.json", "TEST"
    elif a.kayit or a.cikti:
        raise SystemExit("--kayit/--cikti yalnız --test ile")

    siniflar = {c["id"] for c in S.siniflari_yukle()}
    fotolar = S.fotograflari_yukle() if a.test else S.tum_fotograflari_yukle()
    bilinmeyen = set(a.egitim_grubu) - {f["grup"] for f in fotolar.values()}
    if bilinmeyen:
        raise SystemExit(f"bilinmeyen grup: {sorted(bilinmeyen)}")
    secilen, atlanan = {}, Counter()
    for p in sorted(kayit.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d["foto"] not in fotolar:
            atlanan["sicilde yok/kullanım dışı"] += 1
            continue
        f = fotolar[d["foto"]]
        if not LISANS_RE.fullmatch(f["lisans"]):
            raise SystemExit(f"izinsiz lisans: {d['foto']}: {f['lisans']}")
        if not (d["sha256"] == f["sha256"] == hashlib.sha256(f["yol"].read_bytes()).hexdigest()):
            raise SystemExit(f"DUR: fotoğraf etiketlemeden sonra değişmiş: {d['foto']}")
        for b in d["kutular"]:
            if b.get("etiket") is None:
                atlanan["etiketsiz"] += 1
            elif b["etiket"] not in siniflar and b["etiket"] not in GECERSIZ:
                atlanan[b["etiket"]] += 1
            elif b.get("etiketleyen") != kisi:
                atlanan["etiketleyen " + str(b.get("etiketleyen"))] += 1
            else:
                secilen.setdefault(d["foto"], (d, []))[1].append(b)
    if not secilen:
        print(f"{kisi} tarafından girilmiş kullanılabilir etiket yok; hiçbir şey yazılmadı. Atlanan: {dict(atlanan)}")
        return 0
    birim, benzer = birlestir(fotolar, {k: phash4(oku(v["yol"], True)) for k, v in fotolar.items()})
    sayi, grup = Counter(), {}
    for k, f in fotolar.items():
        grup.setdefault(birim[k], set()).add(f["grup"])
        sayi[birim[k]] += sum(b["etiket"] in siniflar for b in secilen[k][1]) if k in secilen else 0
    onceki = json.loads(bolme.read_text(encoding="utf-8")) if bolme.is_file() else {}
    dolu = {birim[k] for k in secilen}
    taraf = bol(sayi, grup, onceki, set(a.egitim_grubu), dolu=dolu)
    satir = {"real": [], "real_holdout": []}
    for k, (d, kutular) in sorted(secilen.items()):
        for b in kutular:
            satir[taraf[birim[k]]].append((k, d["aci"], b))
    for t, l in satir.items():
        c = Counter(b["etiket"] for _, _, b in l if b["etiket"] in siniflar)
        print(f"{t}: {sum(c.values())} harf, {len(c)}/38 sınıf, {len(l) - sum(c.values())} harf değil (ayraç dahil), gruplar: {sorted({fotolar[k]['grup'] for k, _, _ in l})}")
    print("pHash ile bağlanan farklı gruplar:", benzer or "yok", "| atlanan:", dict(atlanan))
    if a.dene:
        return 0
    damga = datetime.now().strftime("%Y%m%d-%H%M%S")
    cikti.mkdir(parents=True, exist_ok=True)
    for t, l in satir.items():
        if not l and not (cikti / t).exists():
            continue
        yeni = cikti / f".{t}.yeni-{damga}"
        (yeni / "images").mkdir(parents=True)
        if a.test:
            (yeni / "TEST-SAHTE-ETIKET.txt").write_text("Bu klasör denemedir; etiketler sahtedir, eğitimde/ölçümde kullanılmaz.\n", encoding="utf-8")
        acik = {}
        with open(yeni / "labels.jsonl", "w", encoding="utf-8") as f1, open(yeni / "ayrinti.jsonl", "w", encoding="utf-8") as f2:
            for k, aci, b in l:
                if k not in acik:
                    acik = {k: oku(fotolar[k]["yol"])}
                ad = f"{k}__{b['id']}.png"
                ok, veri = cv2.imencode(".png", kirp(acik[k], b, aci))
                (yeni / "images" / ad).write_bytes(veri.tobytes())
                r = fotolar[k]
                f1.write(json.dumps({"file": ad, "label": GECERSIZ.get(b["etiket"], b["etiket"]), "kaynak": r["kaynak_sayfa"], "grup": r["grup"]}, ensure_ascii=False) + "\n")
                f2.write(json.dumps({"file": ad, "foto": k, "kutu": [b["x"], b["y"], b["w"], b["h"]], "aci": aci, "ozgun_etiket": b["etiket"], "etiketleyen": b["etiketleyen"], "zaman": b["zaman"],
                                     "ortam": r.get("ortam", ""), "lisans": r["lisans"], "yazar": r["yazar"], "kutu_kaynagi": b["kaynak"]}, ensure_ascii=False) + "\n")
        if (cikti / t).exists():
            (cikti / "_arsiv").mkdir(exist_ok=True)
            shutil.move(str(cikti / t), str(cikti / "_arsiv" / f"{t}-{damga}"))
        os.replace(yeni, cikti / t)
    yeni_bolme = dict(onceki)
    for b, t in taraf.items():
        if sayi[b] or b in dolu or any(g in onceki or g in a.egitim_grubu for g in grup[b]):
            yeni_bolme.update({g: t for g in grup[b]})
    S.atomik_yaz(bolme, yeni_bolme)
    print("yazıldı:", cikti)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
