"""Model ön-tahmin ucu (/api/tahmin/durum ve /api/tahmin) testleri. Gerçek kayıt klasörüne dokunmaz."""
import http.client
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "etiketleme"))
import sunucu as S


class TestTahmin(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        d = Path(self.t.name)
        self.kayit = d / "kayit"
        self.gercek = sorted((p.name, p.stat().st_mtime_ns) for p in S.GERCEK_KAYIT.glob("*"))

        # Gerçek bir Irk Bitig görselini yalnız-okuma olarak kullan
        foto_yol = S.KAYNAK / "irk-bitig-06.jpg"
        et_yol = S.GERCEK_KAYIT / "irk-bitig-06.json"
        self.assertTrue(foto_yol.is_file() and et_yol.is_file())
        ed = json.loads(et_yol.read_text(encoding="utf-8"))
        self.ornek_kutu = next(b for b in ed["kutular"] if b.get("etiket") and b["etiket"] not in S.OZEL)
        self.ornek_aci = ed.get("aci", 0)
        self.fotolar = {
            "irk-bitig-06": {
                "id": "irk-bitig-06",
                "yol": foto_yol,
                "dosya": ed["dosya"],
                "sha256": ed["sha256"],
                "grup": ed["grup"],
                "en": str(ed["en"]),
                "boy": str(ed["boy"]),
                "baslik": "TEST",
                "lisans": "Public domain",
                "yazar": "",
                "kaynak_sayfa": "",
                "ortam": "",
            }
        }
        self.s = S.kur(0, self.kayit, "TEST", self.fotolar, d / "oneri", model_yol="auto")
        self.port = self.s.server_address[1]
        threading.Thread(target=self.s.serve_forever, daemon=True).start()

    def tearDown(self):
        self.s.shutdown()
        self.s.server_close()
        self.t.cleanup()
        self.assertEqual(self.gercek, sorted((p.name, p.stat().st_mtime_ns) for p in S.GERCEK_KAYIT.glob("*")))

    def iste(self, method, path, govde=None, **bas):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        headers = {"Origin": f"http://127.0.0.1:{self.port}", "Content-Type": "application/json"} if method == "POST" else {}
        headers.update({k.replace("_", "-"): v for k, v in bas.items()})
        headers = {k: v for k, v in headers.items() if v is not None}
        c.request(method, path, json.dumps(govde) if isinstance(govde, (dict, list)) else govde, headers)
        r = c.getresponse()
        raw = r.read()
        c.close()
        try:
            data = json.loads(raw)
        except ValueError:
            data = raw
        return r.status, data

    def test_durum_ve_canli_tahmin(self):
        k, d = self.iste("GET", "/api/tahmin/durum")
        self.assertEqual(k, 200)
        self.assertTrue(d["hazir"])
        self.assertFalse(d["yuklu"])

        b = self.ornek_kutu
        k, t = self.iste(
            "POST",
            "/api/tahmin",
            {"foto": "irk-bitig-06", "aci": self.ornek_aci, "kutu": {"x": b["x"], "y": b["y"], "w": b["w"], "h": b["h"]}},
        )
        self.assertEqual(k, 200, t)
        self.assertIn(t["arch"], ("mobilenet_v2", "convnext_tiny", "efficientnet_v2_s", "swin_t", "resnet34"))
        self.assertEqual(len(t["top5"]), 5)
        self.assertTrue(all(0.0 <= x["olasilik"] <= 1.0 for x in t["top5"]))
        gecerli = {c["id"] for c in S.siniflari_yukle()} | {"harf_degil"}
        self.assertTrue(all(x["id"] in gecerli for x in t["top5"]))
        # Kayıt klasörüne hiçbir dosya yazılmamalı
        self.assertEqual(list(self.kayit.iterdir()), [])

        k2, d2 = self.iste("GET", "/api/tahmin/durum")
        self.assertEqual(k2, 200)
        self.assertTrue(d2["yuklu"])

    def test_guvenlik_ve_hatali_girdi(self):
        gecerli = {"foto": "irk-bitig-06", "aci": 0, "kutu": {"x": 10, "y": 10, "w": 30, "h": 30}}
        self.assertEqual(self.iste("POST", "/api/tahmin", gecerli, Origin="http://kotu.example")[0], 403)
        self.assertEqual(self.iste("GET", "/api/tahmin/durum", Host="kotu.example")[0], 403)
        self.assertEqual(self.iste("POST", "/api/tahmin", gecerli, Content_Type="text/plain")[0], 415)
        self.assertEqual(self.iste("POST", "/api/tahmin", {**gecerli, "foto": "../yok"})[0], 404)
        self.assertEqual(self.iste("POST", "/api/tahmin", {**gecerli, "aci": 45})[0], 400)
        self.assertEqual(self.iste("POST", "/api/tahmin", {**gecerli, "kutu": {"x": -1, "y": 0, "w": 20, "h": 20}})[0], 400)
        self.assertEqual(self.iste("POST", "/api/tahmin", {**gecerli, "kutu": {"x": 0, "y": 0, "w": 2, "h": 20}})[0], 400)
        self.assertEqual(self.iste("POST", "/api/tahmin", "{bozuk")[0], 400)


class TestTahminKapali(unittest.TestCase):
    def test_model_yok_503(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "x.png").write_bytes(b"\x89PNG-TEST")
            f = {"x": {"id": "x", "yol": d / "x.png", "dosya": "x.png", "sha256": "0" * 64, "grup": "g", "en": "100", "boy": "100", "baslik": "T", "lisans": "CC0", "yazar": "", "kaynak_sayfa": "", "ortam": ""}}
            s = S.kur(0, d / "kayit", "TEST", f, d / "oneri", model_yol="yok")
            port = s.server_address[1]
            threading.Thread(target=s.serve_forever, daemon=True).start()
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/api/tahmin/durum")
                r = c.getresponse()
                self.assertEqual(r.status, 200)
                self.assertFalse(json.loads(r.read())["hazir"])
                c.request(
                    "POST",
                    "/api/tahmin",
                    json.dumps({"foto": "x", "aci": 0, "kutu": {"x": 10, "y": 10, "w": 20, "h": 20}}),
                    {"Origin": f"http://127.0.0.1:{port}", "Content-Type": "application/json"},
                )
                r = c.getresponse()
                self.assertEqual(r.status, 503)
                c.close()
            finally:
                s.shutdown()
                s.server_close()


if __name__ == "__main__":
    unittest.main()
