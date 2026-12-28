# Faz 4 Raporu: Olasılıksal Yazıt Çözücü Ablasyon Kıyaslaması

- **Model(ler):** `scratch/E/bulut_sonuc/en_iyi/best_model.pt` (`convnext_tiny`, seed=42, ep=22, T=1.1654) + `scratch/E/bulut_sonuc/en_iyi_mobil/best_model.pt` (`mobilenet_v2`, seed=123, ep=18, T=0.9858)
- **Değerlendirilen fotoğraf:** 23 (`bitti=True`)
- **EDPT ters dizin:** 8703 benzersiz dizi / 9393 madde başı
- **Ağırlıklar:** `lambda_harm=1.6`, `lambda_soft=0.7`, `lambda_edpt_exact=1.2`, `lambda_edpt_stem=0.6`, `max_lex_gain=1.8`

## 1. Ana Kıyaslama (Eğitim/Doğrulama vs Holdout)

| Küme | Harf (n) | Ham Top-1 | Faz 4 (Sadece Uyum) | Faz 4 (Uyum + EDPT) | Düzeltme / Bozma / Nötr |
|---|---:|---:|---:|---:|---:|
| **Holdout** | 322 | 291/322 (%90.37) | 291/322 (%90.37) | 291/322 (%90.37) | +1 / -1 / 2 |
| **Eğitim/Doğrulama** | 912 | 900/912 (%98.68) | 901/912 (%98.79) | 900/912 (%98.68) | +2 / -2 / 2 |
| **TOPLAM** | 1234 | 1191/1234 (%96.52) | 1192/1234 (%96.60) | 1191/1234 (%96.52) | +3 / -3 / 4 |

## 2. Alt Bölme Dağılımı

| Alt Bölme | n | Ham Top-1 | Sadece Uyum | Uyum + EDPT | Fark (Uyum+EDPT) |
|---|---:|---:|---:|---:|---:|
| `holdout_yeni_kaynak` | 10 | 9/10 (%90.0) | 9/10 (%90.0) | 9/10 (%90.0) | +0 |
| `holdout_ayni_yazma` | 184 | 175/184 (%95.1) | 176/184 (%95.7) | 176/184 (%95.7) | +1 |
| `holdout_yeni_tas` | 128 | 107/128 (%83.6) | 106/128 (%82.8) | 106/128 (%82.8) | -1 |
| `dogrulama` | 53 | 52/53 (%98.1) | 52/53 (%98.1) | 52/53 (%98.1) | +0 |
| `egitim` | 859 | 848/859 (%98.7) | 849/859 (%98.8) | 848/859 (%98.7) | +0 |

## 3. Sözlük Eşleşme Oranı (Kelime Bazlı)

- **Eğitim/Doğrulama:** tam=148/276 (%53.6), kök+ek=23/276 (%8.3), toplam=171/276 (%62.0)
- **Holdout:** tam=36/81 (%44.4), kök+ek=5/81 (%6.2), toplam=41/81 (%50.6)

## 4. Fotoğraf Bazlı Özet

| Fotoğraf | Bölme | Açı | n | Ham Top-1 | Uyum | Uyum+EDPT | Fark |
|---|---|---:|---:|---:|---:|---:|---:|
| `arsiv-m06-u-174a-b-tm-336-408-u0174absei` | `egitim` | 180° | 6 | 6 | 6 | 6 | +0 |
| `arsiv-m07-or-8212-76-1863` | `egitim` | 0° | 61 | 58 | 58 | 58 | +0 |
| `arsiv-m08-u-179-tm-334-408-u0179seite1` | `egitim` | 0° | 11 | 10 | 10 | 10 | +0 |
| `arsiv-m09-mainz-169a-b-c-d-t-i-mainz0169` | `egitim` | 0° | 6 | 6 | 6 | 5 | -1 |
| `arsiv-m10-u-181-t-ii-t-408-u0181verso` | `egitim` | 0° | 21 | 20 | 21 | 21 | +1 |
| `arsiv-m11-u-179-tm-334-408-u0179seite2` | `egitim` | 0° | 8 | 8 | 8 | 8 | +0 |
| `arsiv-m12-irk-bitig-kitabin-resmi-image` | `egitim` | 0° | 106 | 105 | 105 | 104 | -1 |
| `arsiv-m13-mainz-169a-b-c-d-t-i-mainz0169` | `egitim` | 0° | 4 | 4 | 4 | 4 | +0 |
| `arsiv-m14-mainz-377-t-ii-t-20-408-mainz0` | `holdout_yeni_tas` | 0° | 45 | 38 | 38 | 38 | +0 |
| `arsiv-m15-irk-bitig-kitabin-resmi-image` | `egitim` | 0° | 104 | 103 | 103 | 103 | +0 |
| `arsiv-m16-irk-bitig-kitabin-resmi-image` | `egitim` | 0° | 111 | 110 | 110 | 110 | +0 |
| `arsiv-o12-30-orhon-gurvalzhyn-uul-mounta` | `holdout_yeni_tas` | 0° | 13 | 10 | 10 | 10 | +0 |
| `arsiv-y01-yenisey-begre-e-11-540` | `egitim` | 270° | 12 | 12 | 12 | 12 | +0 |
| `arsiv-y08-yenisey-kyzyl-chiraa-2-e44-577` | `holdout_yeni_tas` | 270° | 25 | 22 | 22 | 22 | +0 |
| `arsiv-y10-yenisey-kyzyl-chiraa-1-e43-573` | `holdout_yeni_tas` | 90° | 45 | 37 | 36 | 36 | -1 |
| `irk-bitig-06` | `egitim` | 0° | 111 | 110 | 110 | 111 | +1 |
| `irk-bitig-07` | `egitim` | 0° | 104 | 103 | 103 | 103 | +0 |
| `irk-bitig-08` | `egitim` | 0° | 89 | 89 | 89 | 89 | +0 |
| `irk-bitig-09` | `holdout_ayni_yazma` | 0° | 120 | 120 | 120 | 120 | +0 |
| `irk-bitig-53` | `egitim` | 0° | 105 | 104 | 104 | 104 | +0 |
| `irk-bitig-56` | `holdout_ayni_yazma` | 0° | 64 | 55 | 56 | 56 | +1 |
| `irk-bitig-fal11` | `dogrulama` | 0° | 53 | 52 | 52 | 52 | +0 |
| `kul-tigin-anit` | `holdout_yeni_kaynak` | 90° | 10 | 9 | 9 | 9 | +0 |

## 5. Değişen Harf Kayıtları (Uyum + EDPT)

| Durum | Fotoğraf | Bölme | Önce (p) | Sonra (p) | Gerçek | Neden | Okuma |
|---|---|---|---|---|---|---|---|
| NOTR | `arsiv-m07-or-8212-76-1863` | `egitim` | `s_front` (0.4351) | `vowel_a_e` (0.3077) | `vowel_i_i` | uyum | `kılatayrık` |
| BOZMA | `arsiv-m09-mainz-169a-b-c-d-t-i-mainz0169` | `egitim` | `vowel_o_u` (0.5621) | `cluster_nc` (0.217) | `vowel_o_u` | sozluk | `ugan` |
| DUZELTME | `arsiv-m10-u-181-t-ii-t-408-u0181verso` | `egitim` | `k_front` (0.3924) | `m_nopolar` (0.2201) | `m_nopolar` | uyum | `moly` |
| BOZMA | `arsiv-m12-irk-bitig-kitabin-resmi-image` | `egitim` | `d_back` (0.4819) | `y_back` (0.4449) | `d_back` | sozluk | `yana` |
| BOZMA | `arsiv-y10-yenisey-kyzyl-chiraa-1-e43-573` | `holdout_yeni_tas` | `b_front` (0.3474) | `m_nopolar` (0.3189) | `b_front` | uyum | `ogmıyotmo` |
| DUZELTME | `irk-bitig-06` | `egitim` | `syllable_oek` (0.3549) | `vowel_a_e` (0.1272) | `vowel_a_e` | sozluk | `altun` |
| NOTR | `irk-bitig-56` | `holdout_ayni_yazma` | `t_front` (0.4106) | `vowel_oe_ue` (0.2493) | `k_back` | uyum | `ybyö` |
| DUZELTME | `irk-bitig-56` | `holdout_ayni_yazma` | `r_back` (0.3781) | `vowel_oe_ue` (0.3337) | `vowel_oe_ue` | uyum | `lögi` |
| NOTR | `irk-bitig-56` | `holdout_ayni_yazma` | `b_back` (0.2391) | `l_front` (0.1443) | `r_front` | uyum | `leklin` |
| NOTR | `irk-bitig-fal11` | `dogrulama` | `k_front` (0.3627) | `s_back` (0.0871) | `ny_nopolar` | uyum+sozluk | `sığ` |

## 6. Örnek Çözülmüş Satırlar

### `irk-bitig-06` (`egitim`, açı=0°)
- Satır 01: `𐱅𐰤 ⁚ 𐰾𐰃 ⁚ 𐰢𐰤 ⁚ 𐰀𐰞𐰀 ⁚ 𐱃𐰞𐰍 ⁚ 𐰖` → etin[exact] si emin[exact] ala[exact] atalığ[exact] ay[exact]
- Satır 02: `𐰖𐰺𐰣 ⁚ 𐰚𐰃𐰲𐰀 ⁚ 𐰆𐰞 ⁚ 𐱅𐰭𐰼𐰃 ⁚ 𐰢` → ayran[exact] kiçe ol[exact] teŋri[exact] am[exact]
- Satır 03: `𐰀𐰞𐱃𐰆𐰣 ⁚ 𐰇𐰼𐰏𐰃 ⁚ 𐰤 ⁚ 𐰖𐰺𐰣 ⁚ 𐰚𐰃` → altun[exact] örgi[stem] en[exact] ayran[exact] eki[exact]

### `irk-bitig-07` (`egitim`, açı=0°)
- Satır 01: `𐰴𐰆𐰺𐰴𐰢𐰃𐰾 ⁚ 𐰍 ⁚ 𐱃𐰞𐰢𐰴𐰺` → korkmıs ağ[exact] tlmkr
- Satır 02: `𐰴𐰆𐰺𐰴𐰢𐰀 ⁚ 𐱅 ⁚ 𐰀 ⁚ 𐰴𐰆𐰽 ⁚ 𐰢𐰤` → korkma et[exact] a kos emin[exact]
- Satır 03: `𐰃𐰢𐰾 ⁚ 𐰴𐰆𐱃 ⁚ 𐰋 ⁚ 𐱃𐰣𐰢 ⁚ 𐱅𐰇𐰾𐰃` → ims kut[exact] ev[exact] tanm[stem] tüsi[stem]

### `arsiv-y10-yenisey-kyzyl-chiraa-1-e43-573` (`holdout_yeni_tas`, açı=90°)
- Satır 01: `𐰦𐰆𐰑𐰣𐰢𐰀 ⁚ 𐰆𐰍𐰢𐰃𐰖𐰆𐱃𐰢𐰆` → ndodnma ogmıyotmo
- Satır 02: `𐱅𐰢𐰖𐰃𐱃𐰃𐰉𐰆𐰦𐰀` → tamyıtıbona
- Satır 03: `𐰇𐰆𐰃𐰢𐰓𐰢𐰢𐰲𐰤𐰇𐰏𐰼 ⁚ 𐰢𐱅𐰑𐰺𐱃𐰋` → öoımdmmçnögr mtdrtb

### `arsiv-o12-30-orhon-gurvalzhyn-uul-mounta` (`holdout_yeni_tas`, açı=0°)
- Satır 01: `𐱅𐰠𐱅𐰃𐰴𐰆𐰞𐰃 ⁚ 𐰋𐰃𐱅𐱅𐰢` → tltıkolı bittem[stem]

### `kul-tigin-anit` (`holdout_yeni_kaynak`, açı=90°)
- Satır 01: `𐰉𐰞𐰉𐰞𐰃𐰃𐰚𐰢` → blbliikm
- Satır 02: `𐱅𐰇` → tü[exact]

