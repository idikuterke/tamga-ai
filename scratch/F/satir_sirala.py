"""Faz 4: Satır kümeleme, okuma yönü (RTL/dikey taş) ve kelime bölme.

Hem yatay el yazmaları (aci=0/180) hem de dikey taş yazıtlar (aci=90/270) için
ölçekten bağımsız (medyan harf boyuna göre) satır ve kelime sıralaması yapar.
"""
from __future__ import annotations

import statistics


AYIRICI_ETIKETLER = {"ayirici", "word_separator", "literal_colon", "colon", ":", "⁚"}


def _ayirici_mi(kutu: dict) -> bool:
    et = kutu.get("etiket")
    tip = kutu.get("tip")
    if isinstance(et, str) and et.lower() in AYIRICI_ETIKETLER:
        return True
    if isinstance(tip, str) and tip.lower() in AYIRICI_ETIKETLER:
        return True
    return False


def kutulari_dondur(kutular: list[dict], W: float, H: float, aci: int = 0) -> list[dict]:
    """Kutuları np.rot90(im, -(aci // 90)) ile birebir aynı dik yatay koordinatlara taşır.

    Her kutuya ``rx, ry, rw, rh, rx0, rx1, ry0, ry1`` alanlarını ekler; özgün
    kutu sözlüğünü değiştirmez (sığ kopya döner).
    """
    aci = int(aci) % 360
    if aci not in (0, 90, 180, 270):
        raise ValueError(f"Desteklenmeyen açı: {aci} (0, 90, 180, 270 bekleniyor)")

    out: list[dict] = []
    for k in kutular:
        x = float(k["x"])
        y = float(k["y"])
        w = float(k["w"])
        h = float(k["h"])
        cx = x + w / 2.0
        cy = y + h / 2.0

        if aci == 0:
            rx, ry, rw, rh = cx, cy, w, h
        elif aci == 90:
            rx, ry, rw, rh = float(H) - cy, cx, h, w
        elif aci == 180:
            rx, ry, rw, rh = float(W) - cx, float(H) - cy, w, h
        else:  # 270
            rx, ry, rw, rh = cy, float(W) - cx, h, w

        yeni = dict(k)
        yeni.update({
            "rx": rx,
            "ry": ry,
            "rw": rw,
            "rh": rh,
            "rx0": rx - rw / 2.0,
            "rx1": rx + rw / 2.0,
            "ry0": ry - rh / 2.0,
            "ry1": ry + rh / 2.0,
        })
        out.append(yeni)
    return out


def satirlara_ayir(
    kutular: list[dict],
    W: float,
    H: float,
    aci: int = 0,
    rtl: bool = True,
    satir_esik_carpani: float = 0.65,
) -> list[list[dict]]:
    """Kutuları dikleştirilmiş koordinatlarda satırlara ayırır ve sıralar.

    Satırlar yukarıdan aşağı (``line_mean_ry`` artan), satır içi kutular
    ``rtl=True`` ise sağdan sola (``rx`` azalan), ``rtl=False`` ise soldan sağa
    sıralanır.
    """
    if not kutular:
        return []

    donmus = kutulari_dondur(kutular, W, H, aci=aci)
    yukseklikler = [k["rh"] for k in donmus if k["rh"] > 0]
    med_h = statistics.median(yukseklikler) if yukseklikler else 1.0
    esik = max(1.0, satir_esik_carpani * med_h)

    sirali_y = sorted(donmus, key=lambda k: k["ry"])
    satirlar: list[list[dict]] = []
    satir_ort_y: list[float] = []

    for k in sirali_y:
        if not satirlar:
            satirlar.append([k])
            satir_ort_y.append(k["ry"])
            continue

        # En yakın mevcut satırı bul
        en_iyi_i = min(range(len(satir_ort_y)), key=lambda i: abs(k["ry"] - satir_ort_y[i]))
        if abs(k["ry"] - satir_ort_y[en_iyi_i]) <= esik:
            satirlar[en_iyi_i].append(k)
            satir_ort_y[en_iyi_i] = sum(x["ry"] for x in satirlar[en_iyi_i]) / len(satirlar[en_iyi_i])
        else:
            satirlar.append([k])
            satir_ort_y.append(k["ry"])

    # Satırları yukarıdan aşağı sırala
    esli = sorted(zip(satir_ort_y, satirlar), key=lambda p: p[0])
    sonuc: list[list[dict]] = []
    for _ort_y, sk in esli:
        sk_sirali = sorted(sk, key=lambda k: k["rx"], reverse=rtl)
        sonuc.append(sk_sirali)
    return sonuc


def kelimelere_bol(
    satir_kutulari: list[dict],
    satir_idx: int = 0,
    bosluk_carpani: float | None = None,
    rtl: bool = True,
) -> list[dict]:
    """Sıralı bir satırı ``ayirici`` kutularına ve/veya yatay boşluğa göre kelimelere böler.

    Dönen her öğe:
      ``{"satir": int, "kelime": int, "kutular": [...], "ayirici_var": bool}``
    """
    if not satir_kutulari:
        return []

    satirda_ayirici_var = any(_ayirici_mi(k) for k in satir_kutulari)
    if bosluk_carpani is None:
        etkin_carpan = 2.2 if satirda_ayirici_var else 1.45
    else:
        etkin_carpan = float(bosluk_carpani)

    genislikler = [k["rw"] for k in satir_kutulari if not _ayirici_mi(k) and k.get("rw", 0) > 0]
    med_w = statistics.median(genislikler) if genislikler else 0.0
    bosluk_esik = etkin_carpan * med_w if (etkin_carpan > 0 and med_w > 0) else None

    kelimeler: list[dict] = []
    mevcut: list[dict] = []
    ayirici_gordu = False

    def _bosluk(onceki: dict, sonraki: dict) -> float:
        if "rx0" not in onceki or "rx1" not in sonraki:
            return 0.0
        if rtl:
            return onceki["rx0"] - sonraki["rx1"]
        return sonraki["rx0"] - onceki["rx1"]

    def _kapat(ayirici_sonrasi: bool = False) -> None:
        nonlocal mevcut, ayirici_gordu
        if mevcut:
            kelimeler.append({
                "satir": satir_idx,
                "kelime": len(kelimeler),
                "kutular": mevcut,
                "ayirici_var": ayirici_gordu or ayirici_sonrasi,
            })
            mevcut = []
        ayirici_gordu = False

    for k in satir_kutulari:
        if _ayirici_mi(k):
            _kapat(ayirici_sonrasi=True)
            ayirici_gordu = True
            continue

        if mevcut and bosluk_esik is not None:
            gap = _bosluk(mevcut[-1], k)
            if gap > bosluk_esik:
                _kapat(ayirici_sonrasi=False)

        mevcut.append(k)

    _kapat(ayirici_sonrasi=False)
    return kelimeler


def yaziti_kelimelere_ayir(
    kutular: list[dict],
    W: float,
    H: float,
    aci: int = 0,
    rtl: bool = True,
    satir_esik_carpani: float = 0.65,
    bosluk_carpani: float | None = None,
) -> tuple[list[list[dict]], list[dict]]:
    """Tüm kutuları satırlara ve kelimelere ayırır; ``(satirlar, kelimeler)`` döner."""
    satirlar = satirlara_ayir(kutular, W, H, aci=aci, rtl=rtl, satir_esik_carpani=satir_esik_carpani)
    tum_kelimeler: list[dict] = []
    for s_idx, satir in enumerate(satirlar):
        tum_kelimeler.extend(kelimelere_bol(satir, satir_idx=s_idx, bosluk_carpani=bosluk_carpani, rtl=rtl))
    return satirlar, tum_kelimeler
