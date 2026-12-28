"""Faz 4: Eski Türkçe ünlü/ünsüz uyum tabloları, hızlı EDPT ters dizini ve kök/ek eşleştirici.

``pipeline/product/rules_engine.py`` ve ``gokturk_labels_v1_locked.json`` dosyalarını
salt-okunur kullanır; hiçbir korumalı dosyaya dokunmaz.
"""
from __future__ import annotations

import contextlib
import functools
import io
import json
import sys
from collections import Counter
from pathlib import Path

KOK_VARSAYILAN = Path(r"C:\Users\pc\gokturk_studio")

BACK_VOWELS = set("aıou")
FRONT_VOWELS = set("eiöü")

# Fonolojik yumuşak kutup öncelikleri (kesin ünsüz kutupları şemadan gelir)
SOFT_BACK_CLASSES = {"vowel_o_u", "syllable_ok", "syllable_ik"}
SOFT_FRONT_CLASSES = {"vowel_oe_ue", "syllable_oek"}
VOWEL_CLASSES = {"vowel_a_e", "vowel_i_i", "vowel_o_u", "vowel_oe_ue"}

# Eski Türkçe çekim / yapım ekleri (uzundan kısaya sıralı)
BACK_SUFFIXES = tuple(sorted(
    [
        "lar", "dan", "tan", "dım", "tım", "mış", "duk", "sar", "çı", "lık", "sız", "mız",
        "da", "ta", "ka", "ga", "dı", "tı", "ıp",
        "ım", "um", "ıŋ", "uŋ", "ıg", "ug", "ın", "un", "sı",
        "ı", "m", "ŋ", "g",
    ],
    key=len,
    reverse=True,
))

FRONT_SUFFIXES = tuple(sorted(
    [
        "ler", "den", "ten", "dim", "tim", "miş", "dük", "ser", "çi", "lik", "siz", "miz",
        "de", "te", "ke", "ge", "di", "ti", "ip",
        "im", "üm", "iŋ", "üŋ", "ig", "üg", "in", "ün", "si",
        "i", "m", "ŋ", "g",
    ],
    key=len,
    reverse=True,
))


def _rules_engine_yukle(kok: Path):
    prod_dir = str(kok / "pipeline" / "product")
    if prod_dir not in sys.path:
        sys.path.insert(0, prod_dir)
    import rules_engine as re_mod
    return re_mod


def _kelime_uyum_kutbu(kelime: str) -> str | None:
    unluler = [ch for ch in kelime if ch in BACK_VOWELS or ch in FRONT_VOWELS]
    if not unluler:
        return None
    kalin = sum(1 for ch in unluler if ch in BACK_VOWELS)
    ince = len(unluler) - kalin
    if kalin > 0 and ince == 0:
        return "back"
    if ince > 0 and kalin == 0:
        return "front"
    return "mixed"


def ek_kok_eslestir(
    latin_word: str,
    edpt_dict,
    max_katman: int = 2,
    min_kok_uzunluk: int = 2,
) -> tuple[str | None, str, str, list[dict]]:
    """Verilen Latin okuma adayını önce tam, yoksa 1–2 katman uyum-tutarlı ek soyarak EDPT'de arar.

    Döner: ``(tur, kok, ek_zinciri, eslesen_girdiler)``
      - ``tur``: ``"exact"`` | ``"stem"`` | ``None``
    """
    if not latin_word:
        return None, "", "", []

    norm = latin_word.strip().lower().replace("ñ", "ŋ").replace(":", "").replace("-", "")
    if not norm:
        return None, "", "", []

    tam = edpt_dict.match(norm)
    if tam:
        return "exact", norm, "", tam

    # 1–2 katmanlı BFS (önce 1 ek, sonra 2 ek)
    def _uyumlu_ek_dene(kalan: str, ek_kutbu: str, ek_listesi: tuple[str, ...]):
        sonuclar = []
        for ek in ek_listesi:
            if not kalan.endswith(ek):
                continue
            kok = kalan[: -len(ek)]
            if len(kok) < min_kok_uzunluk:
                continue
            kok_kutup = _kelime_uyum_kutbu(kok)
            # Kök ünlüleri ile ek kutbu çelişmemeli (ünlüsüz/nötr köke izin ver)
            if kok_kutup in ("back", "front") and kok_kutup != ek_kutbu:
                continue
            sonuclar.append((kok, ek))
        return sonuclar

    # Önce tek ek katmanı
    kuyruk: list[tuple[str, str, int, str | None]] = []
    for ek_kutup, ek_listesi in (("back", BACK_SUFFIXES), ("front", FRONT_SUFFIXES)):
        for kok, ek in _uyumlu_ek_dene(norm, ek_kutup, ek_listesi):
            es = edpt_dict.match(kok)
            if es:
                return "stem", kok, f"+{ek}", es
            if max_katman >= 2:
                kuyruk.append((kok, f"+{ek}", 1, ek_kutup))

    # İkinci ek katmanı (ilk ekle aynı kutup)
    if max_katman >= 2:
        gorulen: set[str] = set()
        for kalan, ek_zincir, _derinlik, onceki_kutup in kuyruk:
            if kalan in gorulen:
                continue
            gorulen.add(kalan)
            ek_listesi = BACK_SUFFIXES if onceki_kutup == "back" else FRONT_SUFFIXES
            for kok, ek in _uyumlu_ek_dene(kalan, onceki_kutup, ek_listesi):
                es = edpt_dict.match(kok)
                if es:
                    return "stem", kok, f"+{ek}{ek_zincir}", es

    return None, "", "", []


class EDPTIndeks:
    """EDPT sözlüğü üzerinde hızlı ters dizi dizini, uyum tablosu ve önbellekli değerlendirme."""

    def __init__(self, kok: str | Path = KOK_VARSAYILAN):
        self.kok = Path(kok)
        self.sema_yol = self.kok / "gokturk_labels_v1_locked.json"
        self.sozluk_yol = self.kok / "pipeline" / "data" / "edpt_wordlist.json"

        with open(self.sema_yol, encoding="utf-8") as f:
            self.schema = json.load(f)

        self.class_meta: dict[str, dict] = {c["id"]: c for c in self.schema["classes"]}
        self.class_ids: set[str] = set(self.class_meta.keys())
        self.strict_back: set[str] = {
            cid for cid, m in self.class_meta.items() if m.get("harmony") == "back"
        }
        self.strict_front: set[str] = {
            cid for cid, m in self.class_meta.items() if m.get("harmony") == "front"
        }
        self.soft_back: set[str] = set(SOFT_BACK_CLASSES) & self.class_ids
        self.soft_front: set[str] = set(SOFT_FRONT_CLASSES) & self.class_ids
        self.class_to_glyph: dict[str, str] = {
            cid: (m.get("glyph_ref") or {}).get("core_orhun", "")
            for cid, m in self.class_meta.items()
        }

        re_mod = _rules_engine_yukle(self.kok)
        self.edpt_dict = re_mod.EDPTDictionary(self.sozluk_yol)
        self.spelling_engine = re_mod.SpellingEngine(self.sema_yol)
        self.spelling_decoder = re_mod.SpellingDecoder(self.sema_yol, self.sozluk_yol)

        self.seq_to_words: dict[tuple[str, ...], list[str]] = {}
        self.skel_to_words: dict[tuple[str, ...], list[str]] = {}
        self._ters_dizin_kur()

        self._degerlendir_cache = functools.lru_cache(maxsize=8192)(self._kelime_sozluk_degerlendir_uncached)

    def _temiz_dizi(self, seq: list[str]) -> tuple[str, ...] | None:
        temiz = tuple(c for c in seq if c in self.class_ids)
        if not temiz or len(temiz) != len([c for c in seq if c != ":"]):
            return None
        return temiz

    def _ekle(self, seq: tuple[str, ...], kelime: str) -> None:
        lst = self.seq_to_words.setdefault(seq, [])
        if kelime not in lst:
            lst.append(kelime)
        skel = tuple(c for c in seq if c not in VOWEL_CLASSES)
        if skel:
            slst = self.skel_to_words.setdefault(skel, [])
            if kelime not in slst:
                slst.append(kelime)

    def _ters_dizin_kur(self) -> None:
        # SpellingEngine.expected_sequence 'ng'/'é' için stderr'e uyarı yazar; sessize al
        with contextlib.redirect_stderr(io.StringIO()):
            for norm in self.edpt_dict.entries_by_norm.keys():
                if not norm or " " in norm:
                    continue
                for fn in (
                    self.spelling_engine.expected_sequence,
                    self.spelling_engine.letter_by_letter_sequence,
                ):
                    try:
                        seq = fn(norm)
                    except Exception:
                        continue
                    temiz = self._temiz_dizi(seq)
                    if temiz:
                        self._ekle(temiz, norm)

    def strict_harmony(self, class_id: str) -> str | None:
        if class_id in self.strict_back:
            return "back"
        if class_id in self.strict_front:
            return "front"
        return None

    def soft_harmony(self, class_id: str) -> str | None:
        if class_id in self.soft_back:
            return "back"
        if class_id in self.soft_front:
            return "front"
        return None

    def dizi_to_unicode(self, seq: list[str] | tuple[str, ...]) -> str:
        return "".join(self.class_to_glyph.get(c, "?") for c in seq)

    def kutup_belirle(self, seq: list[str] | tuple[str, ...]) -> str | None:
        kutuplar = [self.strict_harmony(c) for c in seq]
        kutuplar = [k for k in kutuplar if k is not None]
        if not kutuplar:
            yum = [self.soft_harmony(c) for c in seq]
            yum = [k for k in yum if k is not None]
            if not yum:
                return None
            return Counter(yum).most_common(1)[0][0]
        return Counter(kutuplar).most_common(1)[0][0]

    def kelime_sozluk_degerlendir(self, seq_tuple: tuple[str, ...]) -> dict:
        return self._degerlendir_cache(tuple(seq_tuple))

    def _kelime_sozluk_degerlendir_uncached(self, seq_tuple: tuple[str, ...]) -> dict:
        if not seq_tuple:
            return {
                "eslesme_turu": None,
                "en_iyi_okuma": "",
                "eslesenler": [],
                "kok_ek": None,
            }

        # 1. Hızlı ters dizin kontrolü (geleneksel + modern kodlama)
        ters_eslesenler = self.seq_to_words.get(seq_tuple, [])
        if ters_eslesenler:
            # En sade / sözlükte doğrudan bulunan ilk kelimeyi seç
            secili = ters_eslesenler[0]
            return {
                "eslesme_turu": "exact",
                "en_iyi_okuma": secili,
                "eslesenler": list(ters_eslesenler[:5]),
                "kok_ek": None,
            }

        # 2. SpellingDecoder adayları + tam ve ek/kök eşleştirmesi
        dec = self.spelling_decoder.decode_sequence(list(seq_tuple), mode="geleneksel")
        dogrulanan = dec.get("dictionary_matched_candidates", [])
        if dogrulanan:
            en_iyi = dec.get("best_guess_reading") or dogrulanan[0]["candidate"]
            eslesen_adlar: list[str] = []
            for m in dogrulanan:
                c = m.get("candidate")
                if c and c not in eslesen_adlar:
                    eslesen_adlar.append(c)
            return {
                "eslesme_turu": "exact",
                "en_iyi_okuma": en_iyi,
                "eslesenler": eslesen_adlar[:5],
                "kok_ek": None,
            }

        # Ek/kök araması (adaylar üzerinde — en kısadan uzuna, en çok 48 aday)
        adaylar = [dec.get("best_guess_reading", "")]
        adaylar.extend(u.get("candidate", "") for u in dec.get("unmatched_candidates", []))
        gorulen: set[str] = set()
        aday_liste = []
        for a in adaylar:
            if a and a not in gorulen:
                gorulen.add(a)
                aday_liste.append(a)
        aday_liste = sorted(aday_liste, key=len)[:48]

        for cand in aday_liste:
            tur, kok, ek_zincir, _entries = ek_kok_eslestir(cand, self.edpt_dict)
            if tur == "exact":
                return {
                    "eslesme_turu": "exact",
                    "en_iyi_okuma": cand,
                    "eslesenler": [kok],
                    "kok_ek": None,
                }
            if tur == "stem":
                return {
                    "eslesme_turu": "stem",
                    "en_iyi_okuma": cand,
                    "eslesenler": [kok],
                    "kok_ek": f"{kok}{ek_zincir}",
                }

        # 3. Son çare: ünsüz iskeleti eşleşmesi yalnızca uzunluk >= 3 ve aynı uzunluklu okuma yoksa
        #    (çok gevşek olabileceği için exact yerine stem olarak işaretlenmez, sadece okuma önerisi)
        return {
            "eslesme_turu": None,
            "en_iyi_okuma": dec.get("best_guess_reading") or self.spelling_decoder._direct_reading(list(seq_tuple)),
            "eslesenler": [],
            "kok_ek": None,
        }
