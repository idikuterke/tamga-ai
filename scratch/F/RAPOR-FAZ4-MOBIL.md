# Faz 4 Raporu: Olasılıksal Yazıt Çözücü Ablasyon Kıyaslaması

- **Model(ler):** `scratch/E/bulut_sonuc/en_iyi_mobil/best_model.pt` (`mobilenet_v2`, seed=123, ep=18, T=0.9858)
- **Değerlendirilen fotoğraf:** 23 (`bitti=True`)
- **EDPT ters dizin:** 8703 benzersiz dizi / 9393 madde başı
- **Ağırlıklar:** `lambda_harm=1.6`, `lambda_soft=0.7`, `lambda_edpt_exact=1.2`, `lambda_edpt_stem=0.6`, `max_lex_gain=1.8`

## 1. Ana Kıyaslama (Eğitim/Doğrulama vs Holdout)

| Küme | Harf (n) | Ham Top-1 | Faz 4 (Sadece Uyum) | Faz 4 (Uyum + EDPT) | Düzeltme / Bozma / Nötr |
|---|---:|---:|---:|---:|---:|
| **Holdout** | 322 | 280/322 (%86.96) | 280/322 (%86.96) | 281/322 (%87.27) | +2 / -1 / 3 |
| **Eğitim/Doğrulama** | 912 | 903/912 (%99.01) | 903/912 (%99.01) | 902/912 (%98.90) | +0 / -1 / 1 |
| **TOPLAM** | 1234 | 1183/1234 (%95.87) | 1183/1234 (%95.87) | 1183/1234 (%95.87) | +2 / -2 / 4 |

## 2. Alt Bölme Dağılımı

| Alt Bölme | n | Ham Top-1 | Sadece Uyum | Uyum + EDPT | Fark (Uyum+EDPT) |
|---|---:|---:|---:|---:|---:|
| `holdout_yeni_kaynak` | 10 | 10/10 (%100.0) | 10/10 (%100.0) | 10/10 (%100.0) | +0 |
| `holdout_ayni_yazma` | 184 | 174/184 (%94.6) | 174/184 (%94.6) | 175/184 (%95.1) | +1 |
| `holdout_yeni_tas` | 128 | 96/128 (%75.0) | 96/128 (%75.0) | 96/128 (%75.0) | +0 |
| `dogrulama` | 53 | 52/53 (%98.1) | 52/53 (%98.1) | 52/53 (%98.1) | +0 |
| `egitim` | 859 | 851/859 (%99.1) | 851/859 (%99.1) | 850/859 (%99.0) | -1 |

## 3. Sözlük Eşleşme Oranı (Kelime Bazlı)

- **Eğitim/Doğrulama:** tam=146/276 (%52.9), kök+ek=23/276 (%8.3), toplam=169/276 (%61.2)
- **Holdout:** tam=38/81 (%46.9), kök+ek=5/81 (%6.2), toplam=43/81 (%53.1)

## 4. Fotoğraf Bazlı Özet

| Fotoğraf | Bölme | Açı | n | Ham Top-1 | Uyum | Uyum+EDPT | Fark |
|---|---|---:|---:|---:|---:|---:|---:|
| `arsiv-m06-u-174a-b-tm-336-408-u0174absei` | `egitim` | 180° | 6 | 6 | 6 | 6 | +0 |
| `arsiv-m07-or-8212-76-1863` | `egitim` | 0° | 61 | 59 | 59 | 59 | +0 |
| `arsiv-m08-u-179-tm-334-408-u0179seite1` | `egitim` | 0° | 11 | 11 | 11 | 11 | +0 |
| `arsiv-m09-mainz-169a-b-c-d-t-i-mainz0169` | `egitim` | 0° | 6 | 5 | 5 | 5 | +0 |
| `arsiv-m10-u-181-t-ii-t-408-u0181verso` | `egitim` | 0° | 21 | 20 | 20 | 20 | +0 |
| `arsiv-m11-u-179-tm-334-408-u0179seite2` | `egitim` | 0° | 8 | 8 | 8 | 8 | +0 |
| `arsiv-m12-irk-bitig-kitabin-resmi-image` | `egitim` | 0° | 106 | 106 | 106 | 106 | +0 |
| `arsiv-m13-mainz-169a-b-c-d-t-i-mainz0169` | `egitim` | 0° | 4 | 4 | 4 | 4 | +0 |
| `arsiv-m14-mainz-377-t-ii-t-20-408-mainz0` | `holdout_yeni_tas` | 0° | 45 | 37 | 37 | 37 | +0 |
| `arsiv-m15-irk-bitig-kitabin-resmi-image` | `egitim` | 0° | 104 | 104 | 104 | 104 | +0 |
| `arsiv-m16-irk-bitig-kitabin-resmi-image` | `egitim` | 0° | 111 | 110 | 110 | 110 | +0 |
| `arsiv-o12-30-orhon-gurvalzhyn-uul-mounta` | `holdout_yeni_tas` | 0° | 13 | 5 | 5 | 5 | +0 |
| `arsiv-y01-yenisey-begre-e-11-540` | `egitim` | 270° | 12 | 12 | 12 | 12 | +0 |
| `arsiv-y08-yenisey-kyzyl-chiraa-2-e44-577` | `holdout_yeni_tas` | 270° | 25 | 21 | 22 | 22 | +1 |
| `arsiv-y10-yenisey-kyzyl-chiraa-1-e43-573` | `holdout_yeni_tas` | 90° | 45 | 33 | 32 | 32 | -1 |
| `irk-bitig-06` | `egitim` | 0° | 111 | 110 | 110 | 109 | -1 |
| `irk-bitig-07` | `egitim` | 0° | 104 | 103 | 103 | 103 | +0 |
| `irk-bitig-08` | `egitim` | 0° | 89 | 89 | 89 | 89 | +0 |
| `irk-bitig-09` | `holdout_ayni_yazma` | 0° | 120 | 119 | 119 | 120 | +1 |
| `irk-bitig-53` | `egitim` | 0° | 105 | 104 | 104 | 104 | +0 |
| `irk-bitig-56` | `holdout_ayni_yazma` | 0° | 64 | 55 | 55 | 55 | +0 |
| `irk-bitig-fal11` | `dogrulama` | 0° | 53 | 52 | 52 | 52 | +0 |
| `kul-tigin-anit` | `holdout_yeni_kaynak` | 90° | 10 | 10 | 10 | 10 | +0 |

## 5. Değişen Harf Kayıtları (Uyum + EDPT)

| Durum | Fotoğraf | Bölme | Önce (p) | Sonra (p) | Gerçek | Neden | Okuma |
|---|---|---|---|---|---|---|---|
| DUZELTME | `arsiv-y08-yenisey-kyzyl-chiraa-2-e44-577` | `holdout_yeni_tas` | `k_front` (0.5442) | `m_nopolar` (0.1858) | `m_nopolar` | uyum | `ldm` |
| BOZMA | `arsiv-y10-yenisey-kyzyl-chiraa-1-e43-573` | `holdout_yeni_tas` | `b_front` (0.3846) | `m_nopolar` (0.3558) | `b_front` | uyum | `oömiyotmm` |
| BOZMA | `irk-bitig-06` | `egitim` | `b_front` (0.5113) | `n_front` (0.2919) | `b_front` | sozluk | `emin` |
| DUZELTME | `irk-bitig-09` | `holdout_ayni_yazma` | `g_back` (0.3767) | `d_back` (0.2889) | `d_back` | sozluk | `adığ` |
| NOTR | `irk-bitig-56` | `holdout_ayni_yazma` | `k_back` (0.2945) | `l_front` (0.2157) | `r_front` | uyum | `lkrib` |
| NOTR | `irk-bitig-56` | `holdout_ayni_yazma` | `b_back` (0.1826) | `r_front` (0.1541) | `l_front` | uyum | `lkrib` |
| NOTR | `irk-bitig-56` | `holdout_ayni_yazma` | `vowel_oe_ue` (0.2501) | `s_front` (0.088) | `l_back` | sozluk | `us` |
| NOTR | `irk-bitig-fal11` | `dogrulama` | `m_nopolar` (0.3502) | `s_back` (0.1687) | `ny_nopolar` | sozluk | `sığ` |

## 6. Örnek Çözülmüş Satırlar

### `irk-bitig-06` (`egitim`, açı=0°)
- Satır 01: `𐱅𐰤 ⁚ 𐰾𐰃 ⁚ 𐰢𐰤 ⁚ 𐰀𐰞𐰀 ⁚ 𐱃𐰞𐰍 ⁚ 𐰖` → etin[exact] si emin[exact] ala[exact] atalığ[exact] ay[exact]
- Satır 02: `𐰖𐰺𐰣 ⁚ 𐰚𐰃𐰲𐰀 ⁚ 𐰆𐰞 ⁚ 𐱅𐰭𐰼𐰃 ⁚ 𐰢` → ayran[exact] kiçe ol[exact] teŋri[exact] am[exact]
- Satır 03: `𐰺𐰞𐱃𐰆𐰣 ⁚ 𐰇𐰼𐰏𐰃 ⁚ 𐰤 ⁚ 𐰖𐰺𐰣 ⁚ 𐰚𐰃` → rlton örgi[stem] en[exact] ayran[exact] eki[exact]

### `irk-bitig-07` (`egitim`, açı=0°)
- Satır 01: `𐰴𐰆𐰺𐰴𐰢𐰃𐰾 ⁚ 𐰍 ⁚ 𐱃𐰞𐰢𐰴𐰺` → korkmıs ağ[exact] tlmkr
- Satır 02: `𐰴𐰆𐰺𐰴𐰢𐰀 ⁚ 𐱅 ⁚ 𐰀 ⁚ 𐰴𐰆𐰽 ⁚ 𐰢𐰤` → korkma et[exact] a kos emin[exact]
- Satır 03: `𐰃𐰢𐰾 ⁚ 𐰴𐰆𐱃 ⁚ 𐰋 ⁚ 𐱃𐰣𐰢 ⁚ 𐱅𐰇𐰾𐰃` → ims kut[exact] ev[exact] tanm[stem] tüsi[stem]

### `arsiv-y10-yenisey-kyzyl-chiraa-1-e43-573` (`holdout_yeni_tas`, açı=90°)
- Satır 01: `𐰢𐰆𐰨𐰖𐰢𐰀 ⁚ 𐰆𐰇𐰢𐰃𐰖𐰆𐱃𐰢𐰢` → moncyma oömiyotmm
- Satır 02: `𐰇𐰢𐰖𐰃𐱃𐰃𐰆𐰆𐰦𐰀` → ömayitioona
- Satır 03: `𐰇𐰆𐰃𐰢𐰓𐰢𐰢𐰲𐰤𐰃𐰏𐰼 ⁚ 𐰢𐱅𐰑𐰺𐱃𐰋` → öoımdmmçnigr mtdrtb

### `arsiv-o12-30-orhon-gurvalzhyn-uul-mounta` (`holdout_yeni_tas`, açı=0°)
- Satır 01: `𐰖𐰠𐰴𐰖𐰴𐰆𐰞𐰖 ⁚ 𐱃𐰖𐱅𐱅𐰢` → ylkykoly taytatım[stem]

### `kul-tigin-anit` (`holdout_yeni_kaynak`, açı=90°)
- Satır 01: `𐰉𐰞𐰉𐰞𐱅𐰃𐰚𐰢` → blbltikm
- Satır 02: `𐱅𐰇` → tü[exact]

