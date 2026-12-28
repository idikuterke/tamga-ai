"""Yerel harf etiketleme sunucusu (yalnız stdlib, yalnız 127.0.0.1).

  python sunucu.py                    # gerçek kullanım; kayıtlar scratch/B/etiketler/*.json
  python sunucu.py --test --kayit D   # deneme; etiketleyen "TEST", gerçek kayıt klasörü reddedilir

"etiketleyen" alanını istemci değil sunucu yazar. Otomatik denemeler --test ile yapılmalıdır.
"""
import argparse
import csv
import json
import math
import os
import re
import secrets
import sys
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

BURASI = Path(__file__).resolve().parent
KOK = BURASI.parents[2]
SEMA = KOK / "gokturk_labels_v1_locked.json"
FONT = KOK / "inputs/NotoSansOldTurkic-Regular.ttf"
SICIL = KOK / "veri/lisans-sicili.csv"
KAYNAK = KOK / "pipeline/data/real_kaynak"
ARSIV_SICIL = KOK / "veri/yerel-arsiv-sicili.csv"
ARSIV_KAYNAK = KOK / "pipeline/data/real_kaynak_arsiv"
ONERI = BURASI / "oneriler"
GERCEK_KAYIT = BURASI.parent / "etiketler"
HEDEF = 300
OZEL = {"harf_degil", "ayirici", "okunamiyor"}      # ayirici = söz ayracı (":" ya da Irk Bitig halkası)
STATIK = {"/": ("index.html", "text/html; charset=utf-8"), "/uygulama.js": ("uygulama.js", "text/javascript; charset=utf-8"),
          "/stil.css": ("stil.css", "text/css; charset=utf-8")}
KILIT = threading.Lock()
AZAMI_GOVDE = 4_000_000


def simdi():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def siniflari_yukle():
    d = json.loads(SEMA.read_text(encoding="utf-8"))
    out = []
    for c in d["classes"]:
        harf = []
        for s in c["sample_sources"]:
            if s.get("codepoint"):
                harf.append(chr(int(s["codepoint"][2:], 16)))
        out.append({"id": c["id"], "index": c["index"], "ses": c["sound"], "uyum": c["harmony"], "harfler": list(dict.fromkeys(harf))})
    return out


def fotograflari_yukle(sicil=SICIL, kaynak=KAYNAK):
    """Sicilde durum=kullanilabilir olan ve diskte bulunan fotoğraflar. Kimlik = dosya adının gövdesi."""
    out = {}
    with open(sicil, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["durum"] != "kullanilabilir":
                continue
            ad = Path(r["dosya"]).name
            p = kaynak / ad
            if p.is_file():
                out[p.stem] = {**r, "id": p.stem, "yol": p}
    return out


def tum_fotograflari_yukle():
    """Commons sicili + varsa yerel arşiv sicili (mevcut 23 + yerel arşiv)."""
    out = fotograflari_yukle(SICIL, KAYNAK)
    if ARSIV_SICIL.is_file() and ARSIV_KAYNAK.is_dir():
        for k, v in fotograflari_yukle(ARSIV_SICIL, ARSIV_KAYNAK).items():
            if k not in out:
                out[k] = v
    return out


def atomik_yaz(yol, veri):
    gecici = yol.with_name(f".{yol.stem}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    with open(gecici, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(gecici, yol)


class Hata(Exception):
    def __init__(self, kod, mesaj):
        super().__init__(mesaj)
        self.kod = kod


class Depo:
    def __init__(self, kayit, etiketleyen, siniflar, fotolar, oneri=ONERI):
        self.kayit, self.etiketleyen, self.siniflar, self.fotolar, self.oneri = Path(kayit), etiketleyen, siniflar, fotolar, oneri
        self.gecerli = {c["id"] for c in siniflar} | OZEL
        self.kayit.mkdir(parents=True, exist_ok=True)

    def _foto(self, fid):
        if fid not in self.fotolar:        # beyaz liste: kullanıcı girdisi hiç yola çevrilmez
            raise Hata(404, "bilinmeyen fotoğraf")
        return self.fotolar[fid]

    def oku(self, fid):
        f = self._foto(fid)
        p = self.kayit / f"{fid}.json"
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
        o = self.oneri / f"{fid}.json"
        d = json.loads(o.read_text(encoding="utf-8")) if o.is_file() else {"kutular": [], "aci": 0}
        return {"foto": fid, "dosya": f["dosya"], "sha256": f["sha256"], "grup": f["grup"], "surum": 0, "aci": d.get("aci", 0), "bitti": False,
                "kutular": [{"id": f"o{i}", "x": b[0], "y": b[1], "w": b[2], "h": b[3], "kaynak": "oneri", "etiket": None} for i, b in enumerate(d["kutular"])]}

    def yaz(self, fid, gelen):
        f = self._foto(fid)
        if not isinstance(gelen, dict) or not isinstance(gelen.get("kutular"), list) or len(gelen["kutular"]) > 5000:
            raise Hata(400, "biçim hatalı")
        if gelen.get("aci", 0) not in (0, 90, 180, 270):
            raise Hata(400, "açı 0/90/180/270 olmalı")
        W, H = int(f["en"]), int(f["boy"])
        with KILIT:
            eski = self.oku(fid)
            if gelen.get("surum") != eski["surum"]:
                raise Hata(409, "kayıt başka bir sekmede değişmiş; sayfayı yenile")
            onceki = {b["id"]: b for b in eski["kutular"]}
            kutular, gor = [], set()
            for b in gelen["kutular"]:
                if not isinstance(b, dict) or not re.fullmatch(r"[a-z0-9]{1,24}", str(b.get("id", ""))) or b["id"] in gor:
                    raise Hata(400, "kutu kimliği hatalı")
                gor.add(b["id"])
                sayi = [b.get(k) for k in "xywh"]
                if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in sayi):
                    raise Hata(400, "kutu sayıları hatalı")
                x, y, w, h = (int(round(v)) for v in sayi)
                if x < 0 or y < 0 or w < 4 or h < 4 or x + w > W or y + h > H:
                    raise Hata(400, "kutu görüntü dışında ya da çok küçük")
                et = b.get("etiket")
                if et is not None and (not isinstance(et, str) or et not in self.gecerli):
                    raise Hata(400, "geçersiz etiket")
                va = b.get("varyant") or None
                if va is not None and (not isinstance(va, str) or len(va) > 60 or not re.fullmatch(r"[^\x00-\x1f<>]+", va)):
                    raise Hata(400, "geçersiz varyant")
                if et is None or et in OZEL:
                    va = None
                e = onceki.get(b["id"])
                y_kutu = {"id": b["id"], "x": x, "y": y, "w": w, "h": h,
                          "kaynak": e["kaynak"] if e else "elle", "etiket": et}
                if va:
                    y_kutu["varyant"] = va
                if e and e.get("onceki_etiket") and et is not None:
                    y_kutu["onceki_etiket"] = e["onceki_etiket"]
                if et is not None:
                    ayni = e and e.get("etiket") == et and e.get("varyant") == va and all(e[k] == y_kutu[k] for k in "xywh") and e.get("etiketleyen")
                    y_kutu["etiketleyen"] = e["etiketleyen"] if ayni else self.etiketleyen
                    y_kutu["zaman"] = e["zaman"] if ayni else simdi()
                kutular.append(y_kutu)
            yeni = {"foto": fid, "dosya": f["dosya"], "sha256": f["sha256"], "grup": f["grup"], "en": W, "boy": H,
                    "surum": eski["surum"] + 1, "guncelleme": simdi(), "aci": gelen.get("aci", 0), "bitti": bool(gelen.get("bitti")), "kutular": kutular}
            atomik_yaz(self.kayit / f"{fid}.json", yeni)
        return yeni

    def durum(self):
        sinif = {c["id"]: 0 for c in self.siniflar}
        foto, grup, toplam = [], {}, 0
        for fid, f in self.fotolar.items():
            p = self.kayit / f"{fid}.json"
            d = self.oku(fid)
            say = {"harf": 0, "harf_degil": 0, "ayirici": 0, "okunamiyor": 0, "etiketsiz": 0}
            for b in d["kutular"]:
                e = b.get("etiket")
                if e is None:
                    say["etiketsiz"] += 1
                elif e in OZEL:
                    say[e] += 1
                else:
                    say["harf"] += 1
                    sinif[e] = sinif.get(e, 0) + 1
            toplam += say["harf"]
            g = grup.setdefault(f["grup"], {"foto": 0, "harf": 0})
            g["foto"] += 1
            g["harf"] += say["harf"]
            foto.append({"id": fid, "baslik": f["baslik"], "grup": f["grup"], "oncelik": f.get("oncelik", ""), "lisans": f["lisans"], "yazar": f["yazar"], "sayfa": f["kaynak_sayfa"],
                         "ortam": f.get("ortam", ""), "en": int(f["en"]), "boy": int(f["boy"]), "baslandi": p.is_file(), "bitti": d.get("bitti", False), **say})
        return {"hedef": HEDEF, "toplam": toplam, "etiketleyen": self.etiketleyen, "sinif": sinif, "grup": grup, "foto": foto}


class Istek(BaseHTTPRequestHandler):
    depo = None
    tahminci = None
    server_version = "etiketleme"
    sys_version = ""

    def log_message(self, *a):
        pass

    def _yolla(self, kod, govde, tur="application/json; charset=utf-8", onbellek="no-store"):
        if not isinstance(govde, bytes):
            govde = json.dumps(govde, ensure_ascii=False).encode()
        self.send_response(kod)
        self.send_header("Content-Type", tur)
        self.send_header("Content-Length", str(len(govde)))
        self.send_header("Cache-Control", onbellek)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(govde)

    def _host(self):
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        try:
            if not self._host():             # DNS rebinding
                raise Hata(403, "yabancı Host")
            yol = unquote(urlsplit(self.path).path)
            if yol in STATIK:
                ad, tur = STATIK[yol]
                return self._yolla(200, (BURASI / ad).read_bytes(), tur)
            if yol == "/font.ttf":
                return self._yolla(200, FONT.read_bytes(), "font/ttf", "max-age=3600")
            if yol == "/api/siniflar":
                return self._yolla(200, self.depo.siniflar)
            if yol == "/api/durum":
                return self._yolla(200, self.depo.durum())
            if yol == "/api/tahmin/durum":
                return self._yolla(200, self.tahminci.durum() if self.tahminci else {"hazir": False, "yuklu": False, "model": None, "arch": None})
            m = re.fullmatch(r"/api/foto/([^/]+)", yol)
            if m:
                return self._yolla(200, self.depo.oku(m[1]))
            m = re.fullmatch(r"/gorsel/([^/]+)", yol)
            if m:
                p = self.depo._foto(m[1])["yol"]
                return self._yolla(200, p.read_bytes(), "image/png" if p.suffix == ".png" else "image/jpeg", "max-age=3600")
            raise Hata(404, "yok")
        except Hata as h:
            self._yolla(h.kod, {"hata": str(h)})

    do_HEAD = do_GET

    def do_POST(self):
        try:
            port = self.server.server_address[1]
            if not self._host() or self.headers.get("Origin") not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
                raise Hata(403, "yabancı Origin")
            if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                raise Hata(415, "application/json gerekli")
            yol = unquote(urlsplit(self.path).path)
            if yol == "/api/tahmin":
                return self._tahmin_post()
            m = re.fullmatch(r"/api/foto/([^/]+)", yol)
            if not m:
                raise Hata(404, "yok")
            n = self.headers.get("Content-Length", "")
            if not n.isdigit() or int(n) > AZAMI_GOVDE:
                raise Hata(413, "gövde çok büyük")
            try:
                gelen = json.loads(self.rfile.read(int(n)))
            except ValueError:
                raise Hata(400, "JSON okunamadı")
            self._yolla(200, self.depo.yaz(m[1], gelen))
        except Hata as h:
            self.close_connection = True
            self._yolla(h.kod, {"hata": str(h)})

    def _tahmin_post(self):
        n = self.headers.get("Content-Length", "")
        if not n.isdigit() or int(n) > AZAMI_GOVDE:
            raise Hata(413, "gövde çok büyük")
        try:
            gelen = json.loads(self.rfile.read(int(n)))
        except ValueError:
            raise Hata(400, "JSON okunamadı")
        if not isinstance(gelen, dict):
            raise Hata(400, "biçim hatalı")
        fid = gelen.get("foto")
        if not isinstance(fid, str):
            raise Hata(400, "foto gerekli")
        f = self.depo._foto(fid)
        b = gelen.get("kutu")
        if not isinstance(b, dict):
            raise Hata(400, "kutu gerekli")
        sayi = [b.get(k) for k in "xywh"]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in sayi):
            raise Hata(400, "kutu sayıları hatalı")
        x, y, w, h = (int(round(v)) for v in sayi)
        W, H = int(f["en"]), int(f["boy"])
        if x < 0 or y < 0 or w < 4 or h < 4 or x + w > W or y + h > H:
            raise Hata(400, "kutu görüntü dışında ya da çok küçük")
        aci = gelen.get("aci", 0)
        if aci not in (0, 90, 180, 270):
            raise Hata(400, "açı 0/90/180/270 olmalı")
        if not self.tahminci or not self.tahminci.durum()["hazir"]:
            raise Hata(503, "model yüklü değil")
        try:
            sonuc = self.tahminci.tahmin_et(fid, f["yol"], {"x": x, "y": y, "w": w, "h": h}, aci)
        except FileNotFoundError:
            raise Hata(503, "model yüklü değil")
        except Exception as e:
            raise Hata(500, f"tahmin hatası: {type(e).__name__}: {e}")
        return self._yolla(200, sonuc)


class Sunucu(ThreadingHTTPServer):
    allow_reuse_address = False              # Windows'ta aynı porta ikinci kopya bağlanmasın
    daemon_threads = True


def kur(port, kayit, etiketleyen, fotolar=None, oneri=ONERI, model_yol="auto"):
    sys.path.insert(0, str(BURASI))
    import tahmin as T
    if model_yol == "auto":
        secilen_model = T.varsayilan_model_bul(KOK)
    elif model_yol in (None, "", "yok"):
        secilen_model = None
    else:
        secilen_model = Path(model_yol)
    tahminci = T.Tahminci(KOK, secilen_model)
    depo = Depo(kayit, etiketleyen, siniflari_yukle(), fotograflari_yukle() if fotolar is None else fotolar, oneri)
    return Sunucu(("127.0.0.1", port), type("I", (Istek,), {"depo": depo, "tahminci": tahminci}))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--port", type=int, default=8765)
    a.add_argument("--kayit")
    a.add_argument("--test", action="store_true")
    a.add_argument("--acma", action="store_true", help="tarayıcıyı kendiliğinden açma")
    a.add_argument("--model", default="auto", help="ön-tahmin modeli .pt yolu ('auto' veya 'yok')")
    a.add_argument("--yalniz-commons", action="store_true", help="yalnız Commons fotoğraflarını göster")
    a = a.parse_args()
    if a.test:
        if not a.kayit or Path(a.kayit).resolve() == GERCEK_KAYIT.resolve():
            sys.exit("--test için gerçek klasör dışında bir --kayit klasörü gerekli")
    elif a.kayit:
        sys.exit("--kayit yalnız --test ile kullanılır")
    fotolar = fotograflari_yukle() if a.yalniz_commons else tum_fotograflari_yukle()
    s = kur(a.port, a.kayit or GERCEK_KAYIT, "TEST" if a.test else "Han", fotolar=fotolar, model_yol=a.model)
    adres = f"http://127.0.0.1:{s.server_address[1]}/"
    print(f"Etiketleme sayfası: {adres}\nDurdurmak için Ctrl+C", flush=True)
    if not a.acma:
        webbrowser.open(adres)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
