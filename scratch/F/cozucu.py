"""Faz 4: Kutup-farkındalıklı ışın araması (beam search) + Eski Türkçe uyum + EDPT çözücü."""
from __future__ import annotations

import math
from typing import Sequence

from sozluk_indeks import EDPTIndeks

NEG_AD = "invalid_hard_negative"
EPS = 1e-9


def _normalize_olasiliklar(
    olasilik_matrisi: Sequence,
    idx_to_sinif: dict[int, str] | None,
    valid_classes: set[str],
) -> tuple[list[dict[str, float]], list[float]]:
    """Her konum için 38 harf olasılık sözlüğü (neg çıkarılmış, yeniden normalize) ve neg_prob listesi döner."""
    harf_satirlari: list[dict[str, float]] = []
    neg_olasiliklari: list[float] = []

    for row in olasilik_matrisi:
        if isinstance(row, dict):
            ham = {str(k): float(v) for k, v in row.items()}
        else:
            if idx_to_sinif is None:
                raise ValueError("Dizi biçimli olasılık matrisi için idx_to_sinif gerekli")
            ham = {idx_to_sinif[i]: float(v) for i, v in enumerate(row)}

        neg_p = max(0.0, ham.get(NEG_AD, 0.0) + ham.get("harf_degil", 0.0))
        harf_dict = {k: max(0.0, v) for k, v in ham.items() if k in valid_classes}
        toplam = sum(harf_dict.values())
        if toplam <= 0.0:
            # Güvenli tekdüze yedek
            esit = 1.0 / max(1, len(valid_classes))
            harf_dict = {k: esit for k in valid_classes}
        else:
            harf_dict = {k: v / toplam for k, v in harf_dict.items()}

        harf_satirlari.append(harf_dict)
        neg_olasiliklari.append(round(neg_p, 4))

    return harf_satirlari, neg_olasiliklari


class Faz4Cozucu:
    """Top-K olasılıklarını ünlü/ünsüz uyumu ve EDPT sözlüğü ile yeniden sıralayan çözücü."""

    def __init__(
        self,
        indeks: EDPTIndeks,
        beam_width: int = 32,
        top_k: int = 5,
        aday_havuzu: int = 20,
        lambda_harm: float = 1.6,
        lambda_soft: float = 0.7,
        lambda_edpt_exact: float = 1.2,
        lambda_edpt_stem: float = 0.6,
        max_lex_gain: float = 1.8,
        neg_esik: float = 0.5,
    ):
        self.indeks = indeks
        self.beam_width = beam_width
        self.top_k = top_k
        self.aday_havuzu = aday_havuzu
        self.lambda_harm = lambda_harm
        self.lambda_soft = lambda_soft
        self.lambda_edpt_exact = lambda_edpt_exact
        self.lambda_edpt_stem = lambda_edpt_stem
        self.max_lex_gain = max_lex_gain
        self.neg_esik = neg_esik

    def _uyum_cezasi_sabit(self, class_id: str, pole: str) -> float:
        sh = self.indeks.strict_harmony(class_id)
        if sh is not None and sh != pole:
            return -self.lambda_harm
        soh = self.indeks.soft_harmony(class_id)
        if soh is not None and soh != pole:
            return -self.lambda_soft
        return 0.0

    def _isin_ara_sabit_kutup(self, topk_list: list[list[tuple[str, float]]], pole: str) -> list[tuple[tuple[str, ...], float, float]]:
        # durum: (seq, visual_logp, harm_score)
        beam: list[tuple[tuple[str, ...], float, float]] = [((), 0.0, 0.0)]
        for adim_secenekleri in topk_list:
            yeni: list[tuple[tuple[str, ...], float, float]] = []
            for seq, v_lp, h_sc in beam:
                for cid, lp in adim_secenekleri:
                    ceza = self._uyum_cezasi_sabit(cid, pole)
                    yeni.append((seq + (cid,), v_lp + lp, h_sc + ceza))
            yeni.sort(key=lambda x: x[1] + x[2], reverse=True)
            beam = yeni[: self.beam_width]
        return beam

    def _isin_ara_serbest(self, topk_list: list[list[tuple[str, float]]]) -> list[tuple[tuple[str, ...], float, float]]:
        # durum: (seq, visual_logp, harm_score, son_kutup)
        gecis_ceza = -self.lambda_harm * 0.8
        beam: list[tuple[tuple[str, ...], float, float, str | None]] = [((), 0.0, 0.0, None)]
        for adim_secenekleri in topk_list:
            yeni: list[tuple[tuple[str, ...], float, float, str | None]] = []
            for seq, v_lp, h_sc, son_kutup in beam:
                for cid, lp in adim_secenekleri:
                    sh = self.indeks.strict_harmony(cid)
                    ceza = 0.0
                    yeni_kutup = son_kutup
                    if sh is not None:
                        if son_kutup is not None and sh != son_kutup:
                            ceza = gecis_ceza
                        yeni_kutup = sh
                    yeni.append((seq + (cid,), v_lp + lp, h_sc + ceza, yeni_kutup))
            yeni.sort(key=lambda x: x[1] + x[2], reverse=True)
            beam = yeni[: self.beam_width]
        return [(s, v, h) for s, v, h, _ in beam]

    def coz_kelime(
        self,
        olasilik_matrisi: Sequence,
        idx_to_sinif: dict[int, str] | None = None,
    ) -> dict:
        if not olasilik_matrisi:
            return {
                "en_iyi_dizi": [],
                "ham_top1_dizi": [],
                "degisen_konumlar": [],
                "gokturkce": "",
                "en_iyi_okuma": "",
                "kutup": None,
                "sozluk_eslesme": None,
                "adaylar": [],
                "neg_uyarilar": [],
            }

        harf_satirlari, neg_probs = _normalize_olasiliklar(
            olasilik_matrisi, idx_to_sinif, self.indeks.class_ids
        )

        neg_uyarilar = [
            {"index": i, "neg_olasilik": p}
            for i, p in enumerate(neg_probs)
            if p >= self.neg_esik
        ]

        # Her konum için top-k (class_id, logp) ve ham top-1
        topk_list: list[list[tuple[str, float]]] = []
        ham_top1: list[str] = []
        for row in harf_satirlari:
            sirali = sorted(row.items(), key=lambda kv: kv[1], reverse=True)
            ham_top1.append(sirali[0][0])
            topk_list.append([(cid, math.log(max(p, EPS))) for cid, p in sirali[: self.top_k]])

        # Aşama A: 3 kutup-farkındalıklı beam (kalın / ince / serbest)
        aday_sozluk: dict[tuple[str, ...], tuple[float, float]] = {}
        for beam in (
            self._isin_ara_sabit_kutup(topk_list, "back"),
            self._isin_ara_sabit_kutup(topk_list, "front"),
            self._isin_ara_serbest(topk_list),
        ):
            for seq, v_lp, h_sc in beam:
                mevcut = aday_sozluk.get(seq)
                if mevcut is None or (v_lp + h_sc) > (mevcut[0] + mevcut[1]):
                    aday_sozluk[seq] = (v_lp, h_sc)

        # Ham top-1'in havuzda olduğundan emin ol
        ham_t = tuple(ham_top1)
        if ham_t not in aday_sozluk:
            v_lp_ham = sum(math.log(max(harf_satirlari[i][c], EPS)) for i, c in enumerate(ham_top1))
            # Ham top-1 için en iyi beam skoruna denk uyum puanı hesapla
            h_back = sum(self._uyum_cezasi_sabit(c, "back") for c in ham_top1)
            h_front = sum(self._uyum_cezasi_sabit(c, "front") for c in ham_top1)
            aday_sozluk[ham_t] = (v_lp_ham, max(h_back, h_front))

        # Aşama A sonrası ilk M benzersiz aday
        sirali_havuz = sorted(
            aday_sozluk.items(),
            key=lambda kv: kv[1][0] + kv[1][1],
            reverse=True,
        )[: self.aday_havuzu]
        # Ham top-1 kesildiyse de karşılaştırma için ekle
        if ham_t not in dict(sirali_havuz):
            sirali_havuz.append((ham_t, aday_sozluk[ham_t]))

        # Aşama B: EDPT sözlük yeniden sıralama (güçlü görsel kanıtı ezmeyecek şekilde sınırlı)
        degerlendirilmis: list[dict] = []
        sozluk_aktif = (self.lambda_edpt_exact > 0.0) or (self.lambda_edpt_stem > 0.0)
        for seq, (v_lp, h_sc) in sirali_havuz:
            soz_res = None
            lex_bonus = 0.0
            if sozluk_aktif and len(seq) >= 2:
                soz_res = self.indeks.kelime_sozluk_degerlendir(seq)
                tur = soz_res["eslesme_turu"]
                if tur == "exact" and len(seq) >= 2:
                    lex_bonus = min(self.lambda_edpt_exact, self.max_lex_gain)
                elif tur == "stem" and len(seq) >= 3:
                    lex_bonus = min(self.lambda_edpt_stem, self.max_lex_gain)
            degerlendirilmis.append({
                "seq": seq,
                "visual_logp": v_lp,
                "harmony_score": h_sc,
                "lex_bonus": lex_bonus,
                "total_score": v_lp + h_sc + lex_bonus,
                "sozluk": soz_res,
            })

        degerlendirilmis.sort(key=lambda x: x["total_score"], reverse=True)
        en_iyi = degerlendirilmis[0]
        en_iyi_seq = en_iyi["seq"]

        # Eğer en iyi aday sözlükle henüz değerlendirilmediyse (örn. sadece uyum modu), okuma üret
        en_iyi_soz = en_iyi["sozluk"]
        if en_iyi_soz is None:
            en_iyi_soz = self.indeks.kelime_sozluk_degerlendir(en_iyi_seq)

        ham_entry = next((x for x in degerlendirilmis if x["seq"] == ham_t), None)
        degisen_konumlar: list[dict] = []
        for i, (once, sonra) in enumerate(zip(ham_top1, en_iyi_seq)):
            if once == sonra:
                continue
            h_fark = en_iyi["harmony_score"] - (ham_entry["harmony_score"] if ham_entry else 0.0)
            l_fark = en_iyi["lex_bonus"] - (ham_entry["lex_bonus"] if ham_entry else 0.0)
            if h_fark > 0 and l_fark > 0:
                neden = "uyum+sozluk"
            elif l_fark > 0:
                neden = "sozluk"
            elif h_fark > 0:
                neden = "uyum"
            else:
                neden = "beam"
            degisen_konumlar.append({
                "index": i,
                "once": once,
                "sonra": sonra,
                "once_p": round(harf_satirlari[i][once], 4),
                "sonra_p": round(harf_satirlari[i][sonra], 4),
                "neden": neden,
            })

        adaylar_cikti = []
        for x in degerlendirilmis[:5]:
            sr = x["sozluk"]
            adaylar_cikti.append({
                "dizi": list(x["seq"]),
                "gokturkce": self.indeks.dizi_to_unicode(x["seq"]),
                "okuma": sr["en_iyi_okuma"] if sr else "",
                "eslesme_turu": sr["eslesme_turu"] if sr else None,
                "visual_logp": round(x["visual_logp"], 3),
                "harmony_score": round(x["harmony_score"], 3),
                "lex_bonus": round(x["lex_bonus"], 3),
                "total_score": round(x["total_score"], 3),
            })

        return {
            "en_iyi_dizi": list(en_iyi_seq),
            "ham_top1_dizi": ham_top1,
            "degisen_konumlar": degisen_konumlar,
            "gokturkce": self.indeks.dizi_to_unicode(en_iyi_seq),
            "en_iyi_okuma": en_iyi_soz["en_iyi_okuma"],
            "kutup": self.indeks.kutup_belirle(en_iyi_seq),
            "sozluk_eslesme": {
                "tur": en_iyi_soz["eslesme_turu"],
                "eslesenler": en_iyi_soz["eslesenler"],
                "kok_ek": en_iyi_soz["kok_ek"],
            },
            "adaylar": adaylar_cikti,
            "neg_uyarilar": neg_uyarilar,
        }
