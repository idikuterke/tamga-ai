"""Faz 4 birim testleri: satir_sirala, sozluk_indeks, cozucu."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

F_DIR = str(Path(__file__).resolve().parent)
if F_DIR not in sys.path:
    sys.path.insert(0, F_DIR)

import satir_sirala as SS
from sozluk_indeks import EDPTIndeks, ek_kok_eslestir
from cozucu import Faz4Cozucu


class TestSatirSirala(unittest.TestCase):
    def test_dondurme_0_90_180_270(self):
        k = [{"id": "a", "x": 10, "y": 20, "w": 30, "h": 40}]
        # cx=25, cy=40, W=200, H=100
        d0 = SS.kutulari_dondur(k, 200, 100, 0)[0]
        self.assertEqual((d0["rx"], d0["ry"], d0["rw"], d0["rh"]), (25, 40, 30, 40))

        d90 = SS.kutulari_dondur(k, 200, 100, 90)[0]
        self.assertEqual((d90["rx"], d90["ry"], d90["rw"], d90["rh"]), (60, 25, 40, 30))

        d180 = SS.kutulari_dondur(k, 200, 100, 180)[0]
        self.assertEqual((d180["rx"], d180["ry"], d180["rw"], d180["rh"]), (175, 60, 30, 40))

        d270 = SS.kutulari_dondur(k, 200, 100, 270)[0]
        self.assertEqual((d270["rx"], d270["ry"], d270["rw"], d270["rh"]), (40, 175, 40, 30))

    def test_rtl_siralama_ve_ayirici_bolme(self):
        # Tek yatay satır: sağdan sola a -> b -> ayirici -> c -> d
        kutular = [
            {"id": "d", "x": 20, "y": 100, "w": 20, "h": 30, "etiket": "n_back"},
            {"id": "c", "x": 50, "y": 102, "w": 20, "h": 30, "etiket": "d_back"},
            {"id": "sep", "x": 85, "y": 105, "w": 10, "h": 24, "etiket": "ayirici"},
            {"id": "b", "x": 120, "y": 98, "w": 20, "h": 30, "etiket": "vowel_o_u"},
            {"id": "a", "x": 150, "y": 100, "w": 20, "h": 30, "etiket": "b_back"},
        ]
        satirlar, kelimeler = SS.yaziti_kelimelere_ayir(kutular, 300, 200, aci=0, rtl=True)
        self.assertEqual(len(satirlar), 1)
        self.assertEqual([k["id"] for k in satirlar[0]], ["a", "b", "sep", "c", "d"])
        self.assertEqual(len(kelimeler), 2)
        self.assertEqual([k["id"] for k in kelimeler[0]["kutular"]], ["a", "b"])
        self.assertEqual([k["id"] for k in kelimeler[1]["kutular"]], ["c", "d"])
        self.assertTrue(kelimeler[1]["ayirici_var"])

    def test_dikey_tas_aci_90_rtl(self):
        # aci=90 saat yönünde dönünce üstte olan (y küçük) sağa (rx büyük) gelir
        kutular = [
            {"id": "ust", "x": 100, "y": 20, "w": 30, "h": 20, "etiket": "b_back"},
            {"id": "alt", "x": 100, "y": 60, "w": 30, "h": 20, "etiket": "d_back"},
        ]
        satirlar, kelimeler = SS.yaziti_kelimelere_ayir(kutular, 200, 200, aci=90, rtl=True)
        self.assertEqual(len(satirlar), 1)
        self.assertEqual([k["id"] for k in satirlar[0]], ["ust", "alt"])
        self.assertEqual(len(kelimeler), 1)

    def test_boslukla_kelime_bolme(self):
        kutular = [
            {"id": "k1", "x": 300, "y": 50, "w": 20, "h": 30, "etiket": "t_front"},
            {"id": "k2", "x": 275, "y": 50, "w": 20, "h": 30, "etiket": "r_front"},
            # Büyük boşluk (gap = 275 - 170 = 105 > 1.45 * 20)
            {"id": "k3", "x": 150, "y": 50, "w": 20, "h": 30, "etiket": "b_back"},
            {"id": "k4", "x": 125, "y": 50, "w": 20, "h": 30, "etiket": "n_back"},
        ]
        _satirlar, kelimeler = SS.yaziti_kelimelere_ayir(kutular, 400, 200, aci=0, rtl=True)
        self.assertEqual(len(kelimeler), 2)
        self.assertEqual([k["id"] for k in kelimeler[0]["kutular"]], ["k1", "k2"])
        self.assertEqual([k["id"] for k in kelimeler[1]["kutular"]], ["k3", "k4"])


class TestSozlukIndeks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.indeks = EDPTIndeks()

    def test_exact_edpt_kelimeler(self):
        for w in ("bodun", "teŋri", "tengri", "kağan", "kagan", "türk"):
            tur, kok, ek, entries = ek_kok_eslestir(w, self.indeks.edpt_dict)
            # tengri digraph olarak 'teŋri' şeklinde kontrol edilir
            if w == "tengri":
                w_norm = "teŋri"
                tur, kok, ek, entries = ek_kok_eslestir(w_norm, self.indeks.edpt_dict)
            self.assertEqual(tur, "exact", msg=f"{w} exact bulunmalıydı, bulunan={tur}/{kok}/{ek}")
            self.assertTrue(len(entries) > 0)

    def test_ek_kok_eslesme(self):
        for w, beklenen_kok in (("bodunum", "bodun"), ("kıldım", "kıl"), ("teŋride", "teŋri")):
            tur, kok, ek, entries = ek_kok_eslestir(w, self.indeks.edpt_dict)
            self.assertIn(tur, ("exact", "stem"), msg=f"{w} bulunamadı")
            if tur == "stem":
                self.assertEqual(kok, beklenen_kok)
                self.assertTrue(len(ek) > 0)
            self.assertTrue(len(entries) > 0)


class TestFaz4Cozucu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.indeks = EDPTIndeks()
        cls.cozucu = Faz4Cozucu(cls.indeks)

    def _dist(self, **pairs) -> dict[str, float]:
        # Kalan olasılığı kutupsuz vowel_a_e'ye değil, tekdüze küçük paya dağıt
        kalan = max(0.0, 1.0 - sum(pairs.values()))
        d = {c: 0.0 for c in self.indeks.class_ids}
        d.update(pairs)
        if kalan > 0:
            # Sadece verilmeyen sınıflara dağıt
            diger = [c for c in self.indeks.class_ids if c not in pairs]
            pay = kalan / len(diger)
            for c in diger:
                d[c] = pay
        return d

    def test_belirsiz_kutup_duzeltme(self):
        # 3 kesin kalın ünsüz + 1 belirsiz ince(0.36)/kalın(0.30) Top-1
        mat = [
            self._dist(b_back=0.95),
            self._dist(vowel_o_u=0.95),
            self._dist(d_back=0.95),
            self._dist(n_front=0.36, n_back=0.30),
        ]
        res = self.cozucu.coz_kelime(mat)
        self.assertEqual(res["ham_top1_dizi"][3], "n_front")
        self.assertEqual(res["en_iyi_dizi"][3], "n_back")
        self.assertEqual(res["kutup"], "back")
        self.assertTrue(len(res["degisen_konumlar"]) == 1)

    def test_yuksek_guvenli_harf_bozulmaz(self):
        # 0.99 güvenle verilmiş ince harf, 2 kalın harf olsa bile zorla değiştirilmemeli
        mat = [
            self._dist(b_back=0.98),
            self._dist(vowel_o_u=0.95),
            self._dist(d_back=0.98),
            self._dist(n_front=0.99, n_back=0.002),
        ]
        res = self.cozucu.coz_kelime(mat)
        self.assertEqual(res["en_iyi_dizi"][3], "n_front")
        self.assertEqual(len(res["degisen_konumlar"]), 0)

    def test_edpt_esitlik_bozma(self):
        # 'bodun' (EDPT exact) vs sözlükte olmayan 'bopn' (p_nopolar) çok yakın olasılıkta EDPT öne çıkmalı
        mat = [
            self._dist(b_back=0.90),
            self._dist(vowel_o_u=0.90),
            self._dist(d_back=0.35, p_nopolar=0.37),
            self._dist(n_back=0.90),
        ]
        res = self.cozucu.coz_kelime(mat)
        self.assertEqual(res["en_iyi_dizi"], ["b_back", "vowel_o_u", "d_back", "n_back"])
        self.assertEqual(res["sozluk_eslesme"]["tur"], "exact")


class TestKalibrasyon(unittest.TestCase):
    def test_sicaklik_asiri_guvenli_nll_dusurur(self):
        import numpy as np
        from kalibre import sicaklik_optimize_et

        rng = np.random.default_rng(42)
        n, c = 120, 6
        targets = rng.integers(0, c, size=n)
        logits = rng.normal(0.0, 1.0, size=(n, c))
        # Çoğu örnek doğru ama %20 yanlış; çok yüksek logit ölçeğiyle aşırı güvenli yap
        for i in range(n):
            if i % 5 == 0:
                wrong = (targets[i] + 1) % c
                logits[i, wrong] += 3.0
            else:
                logits[i, targets[i]] += 3.0
        logits *= 4.0  # yapay aşırı güven (T* > 1 olmalı)

        res = sicaklik_optimize_et(logits, targets)
        self.assertGreater(res["temperature"], 1.5)
        self.assertLess(res["nll_after"], res["nll_before"])
        self.assertLess(res["ece_after"], res["ece_before"])


if __name__ == "__main__":
    unittest.main()
