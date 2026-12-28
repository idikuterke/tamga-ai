# Faz 4 Raporu: Olasılıksal Yazıt Çözücü Ablasyon Kıyaslaması

- **Model:** `scratch/E/bulut_sonuc/en_iyi/best_model.pt` (`mobilenet_v2`, Faz 1 kazananı)
- **Değerlendirilen fotoğraf:** 23 (`bitti=True`)
- **EDPT ters dizin:** 8703 benzersiz dizi / 9393 madde başı
- **Ağırlıklar:** `lambda_harm=1.6`, `lambda_soft=0.7`, `lambda_edpt_exact=1.2`, `lambda_edpt_stem=0.6`, `max_lex_gain=1.8`

## 1. Ana Kıyaslama (Eğitim/Doğrulama vs Holdout)

| Küme | Harf (n) | Ham Top-1 | Faz 4 (Sadece Uyum) | Faz 4 (Uyum + EDPT) | Düzeltme / Bozma / Nötr |
|---|---:|---:|---:|---:|---:|
| **Holdout** | 322 | 269/322 (%83.54) | 271/322 (%84.16) | 272/322 (%84.47) | +5 / -2 / 7 |
| **Eğitim/Doğrulama** | 912 | 865/912 (%94.85) | 866/912 (%94.96) | 867/912 (%95.07) | +4 / -2 / 3 |
| **TOPLAM** | 1234 | 1134/1234 (%91.90) | 1137/1234 (%92.14) | 1139/1234 (%92.30) | +9 / -4 / 10 |

## 2. Alt Bölme Dağılımı

| Alt Bölme | n | Ham Top-1 | Sadece Uyum | Uyum + EDPT | Fark (Uyum+EDPT) |
|---|---:|---:|---:|---:|---:|
| `holdout_yeni_kaynak` | 10 | 8/10 (%80.0) | 8/10 (%80.0) | 8/10 (%80.0) | +0 |
| `holdout_ayni_yazma` | 184 | 174/184 (%94.6) | 174/184 (%94.6) | 175/184 (%95.1) | +1 |
| `holdout_yeni_tas` | 128 | 87/128 (%68.0) | 89/128 (%69.5) | 89/128 (%69.5) | +2 |
| `dogrulama` | 53 | 53/53 (%100.0) | 53/53 (%100.0) | 53/53 (%100.0) | +0 |
| `egitim` | 859 | 812/859 (%94.5) | 813/859 (%94.6) | 814/859 (%94.8) | +2 |

## 3. Sözlük Eşleşme Oranı (Kelime Bazlı)

- **Eğitim/Doğrulama:** tam=145/276 (%52.5), kök+ek=22/276 (%8.0), toplam=167/276 (%60.5)
- **Holdout:** tam=38/81 (%46.9), kök+ek=4/81 (%4.9), toplam=42/81 (%51.9)

## 4. Fotoğraf Bazlı Özet

| Fotoğraf | Bölme | Açı | n | Ham Top-1 | Uyum | Uyum+EDPT | Fark |
|---|---|---:|---:|---:|---:|---:|---:|
| `arsiv-m06-u-174a-b-tm-336-408-u0174absei` | `egitim` | 180° | 6 | 6 | 6 | 6 | +0 |
| `arsiv-m07-or-8212-76-1863` | `egitim` | 0° | 61 | 48 | 48 | 48 | +0 |
| `arsiv-m08-u-179-tm-334-408-u0179seite1` | `egitim` | 0° | 11 | 6 | 6 | 6 | +0 |
| `arsiv-m09-mainz-169a-b-c-d-t-i-mainz0169` | `egitim` | 0° | 6 | 3 | 3 | 3 | +0 |
| `arsiv-m10-u-181-t-ii-t-408-u0181verso` | `egitim` | 0° | 21 | 13 | 14 | 15 | +2 |
| `arsiv-m11-u-179-tm-334-408-u0179seite2` | `egitim` | 0° | 8 | 6 | 5 | 5 | -1 |
| `arsiv-m12-irk-bitig-kitabin-resmi-image` | `egitim` | 0° | 106 | 102 | 102 | 102 | +0 |
| `arsiv-m13-mainz-169a-b-c-d-t-i-mainz0169` | `egitim` | 0° | 4 | 4 | 4 | 4 | +0 |
| `arsiv-m14-mainz-377-t-ii-t-20-408-mainz0` | `holdout_yeni_tas` | 0° | 45 | 32 | 35 | 35 | +3 |
| `arsiv-m15-irk-bitig-kitabin-resmi-image` | `egitim` | 0° | 104 | 98 | 98 | 97 | -1 |
| `arsiv-m16-irk-bitig-kitabin-resmi-image` | `egitim` | 0° | 111 | 109 | 109 | 110 | +1 |
| `arsiv-o12-30-orhon-gurvalzhyn-uul-mounta` | `holdout_yeni_tas` | 0° | 13 | 8 | 7 | 7 | -1 |
| `arsiv-y01-yenisey-begre-e-11-540` | `egitim` | 270° | 12 | 10 | 11 | 11 | +1 |
| `arsiv-y08-yenisey-kyzyl-chiraa-2-e44-577` | `holdout_yeni_tas` | 270° | 25 | 17 | 16 | 16 | -1 |
| `arsiv-y10-yenisey-kyzyl-chiraa-1-e43-573` | `holdout_yeni_tas` | 90° | 45 | 30 | 31 | 31 | +1 |
| `irk-bitig-06` | `egitim` | 0° | 111 | 110 | 110 | 110 | +0 |
| `irk-bitig-07` | `egitim` | 0° | 104 | 104 | 104 | 104 | +0 |
| `irk-bitig-08` | `egitim` | 0° | 89 | 89 | 89 | 89 | +0 |
| `irk-bitig-09` | `holdout_ayni_yazma` | 0° | 120 | 120 | 120 | 120 | +0 |
| `irk-bitig-53` | `egitim` | 0° | 105 | 104 | 104 | 104 | +0 |
| `irk-bitig-56` | `holdout_ayni_yazma` | 0° | 64 | 54 | 54 | 55 | +1 |
| `irk-bitig-fal11` | `dogrulama` | 0° | 53 | 53 | 53 | 53 | +0 |
| `kul-tigin-anit` | `holdout_yeni_kaynak` | 90° | 10 | 8 | 8 | 8 | +0 |

## 5. Değişen Harf Kayıtları (Uyum + EDPT)

| Durum | Fotoğraf | Bölme | Önce (p) | Sonra (p) | Gerçek | Neden | Okuma |
|---|---|---|---|---|---|---|---|
| NOTR | `arsiv-m07-or-8212-76-1863` | `egitim` | `n_back` (0.1021) | `vowel_i_i` (0.0866) | `c_nopolar` | uyum | `oıork` |
| NOTR | `arsiv-m08-u-179-tm-334-408-u0179seite1` | `egitim` | `ny_nopolar` (0.5522) | `n_back` (0.2449) | `b_back` | sozluk | `ağan` |
| DUZELTME | `arsiv-m10-u-181-t-ii-t-408-u0181verso` | `egitim` | `vowel_o_u` (0.2248) | `k_front` (0.2179) | `k_front` | sozluk | `kü` |
| DUZELTME | `arsiv-m10-u-181-t-ii-t-408-u0181verso` | `egitim` | `r_front` (0.4071) | `z_nopolar` (0.1916) | `z_nopolar` | uyum | `zyorart` |
| BOZMA | `arsiv-m11-u-179-tm-334-408-u0179seite2` | `egitim` | `vowel_i_i` (0.1267) | `vowel_a_e` (0.0909) | `vowel_i_i` | sozluk | `nag` |
| NOTR | `arsiv-m11-u-179-tm-334-408-u0179seite2` | `egitim` | `r_front` (0.1708) | `r_back` (0.159) | `k_back` | uyum | `riy` |
| DUZELTME | `arsiv-m14-mainz-377-t-ii-t-20-408-mainz0` | `holdout_yeni_tas` | `r_front` (0.2313) | `m_nopolar` (0.1847) | `m_nopolar` | uyum | `nomınnom` |
| DUZELTME | `arsiv-m14-mainz-377-t-ii-t-20-408-mainz0` | `holdout_yeni_tas` | `r_front` (0.2123) | `m_nopolar` (0.108) | `m_nopolar` | uyum | `nomınnom` |
| DUZELTME | `arsiv-m14-mainz-377-t-ii-t-20-408-mainz0` | `holdout_yeni_tas` | `r_front` (0.1164) | `k_back` (0.1157) | `k_back` | uyum+sozluk | `akın` |
| BOZMA | `arsiv-m15-irk-bitig-kitabin-resmi-image` | `egitim` | `d_front` (0.3377) | `m_nopolar` (0.0649) | `d_front` | uyum+sozluk | `mamagka` |
| DUZELTME | `arsiv-m16-irk-bitig-kitabin-resmi-image` | `egitim` | `n_back` (0.6358) | `b_back` (0.2463) | `b_back` | sozluk | `bol` |
| NOTR | `arsiv-o12-30-orhon-gurvalzhyn-uul-mounta` | `holdout_yeni_tas` | `y_back` (0.1592) | `vowel_i_i` (0.1039) | `t_front` | uyum | `ılrykolı` |
| BOZMA | `arsiv-o12-30-orhon-gurvalzhyn-uul-mounta` | `holdout_yeni_tas` | `t_front` (0.3289) | `p_nopolar` (0.2574) | `t_front` | uyum | `bipzm` |
| NOTR | `arsiv-o12-30-orhon-gurvalzhyn-uul-mounta` | `holdout_yeni_tas` | `r_front` (0.1611) | `z_nopolar` (0.1135) | `d_front` | uyum | `bipzm` |
| DUZELTME | `arsiv-y01-yenisey-begre-e-11-540` | `egitim` | `r_front` (0.1964) | `g_back` (0.1818) | `g_back` | uyum | `maktg` |
| BOZMA | `arsiv-y08-yenisey-kyzyl-chiraa-2-e44-577` | `holdout_yeni_tas` | `k_front` (0.42) | `m_nopolar` (0.136) | `k_front` | uyum | `omt` |
| NOTR | `arsiv-y08-yenisey-kyzyl-chiraa-2-e44-577` | `holdout_yeni_tas` | `r_front` (0.1661) | `cluster_ld` (0.089) | `r_back` | uyum | `lbonomatadla` |
| NOTR | `arsiv-y08-yenisey-kyzyl-chiraa-2-e44-577` | `holdout_yeni_tas` | `l_front` (0.1479) | `vowel_o_u` (0.1059) | `m_nopolar` | uyum | `lano` |
| NOTR | `arsiv-y10-yenisey-kyzyl-chiraa-1-e43-573` | `holdout_yeni_tas` | `r_front` (0.1827) | `syllable_ic` (0.1651) | `g_back` | uyum | `oçmıyotañm` |
| DUZELTME | `arsiv-y10-yenisey-kyzyl-chiraa-1-e43-573` | `holdout_yeni_tas` | `b_front` (0.4022) | `m_nopolar` (0.1692) | `m_nopolar` | uyum | `otbptm` |
| NOTR | `irk-bitig-56` | `holdout_ayni_yazma` | `b_back` (0.4747) | `r_front` (0.2054) | `l_front` | uyum | `lkrib` |
| NOTR | `irk-bitig-56` | `holdout_ayni_yazma` | `vowel_oe_ue` (0.1785) | `syllable_oek` (0.098) | `l_back` | sozluk | `ok` |
| DUZELTME | `irk-bitig-56` | `holdout_ayni_yazma` | `n_back` (0.4447) | `b_back` (0.4179) | `b_back` | sozluk | `bu` |

## 6. Örnek Çözülmüş Satırlar

### `irk-bitig-06` (`egitim`, açı=0°)
- Satır 01: `𐱅𐰤 ⁚ 𐰾𐰃 ⁚ 𐰢𐰤 ⁚ 𐰀𐰞𐰀 ⁚ 𐱃𐰞𐰍 ⁚ 𐰖` → etin[exact] si emin[exact] ala[exact] atalığ[exact] ay[exact]
- Satır 02: `𐰖𐰺𐰣 ⁚ 𐰚𐰃𐰲𐰀 ⁚ 𐰆𐰞 ⁚ 𐱅𐰭𐰼𐰃 ⁚ 𐰢` → ayran[exact] kiçe ol[exact] teŋri[exact] am[exact]
- Satır 03: `𐰪𐰞𐱃𐰆𐰣 ⁚ 𐰇𐰼𐰏𐰃 ⁚ 𐰤 ⁚ 𐰖𐰺𐰣 ⁚ 𐰚𐰃` → ñlton örgi[stem] en[exact] ayran[exact] eki[exact]

### `irk-bitig-07` (`egitim`, açı=0°)
- Satır 01: `𐰴𐰆𐰺𐰴𐰢𐰃𐰾 ⁚ 𐰍 ⁚ 𐱃𐰞𐰢𐰴𐰺` → korkmıs ağ[exact] tlmkr
- Satır 02: `𐰴𐰆𐰺𐰴𐰢𐰀 ⁚ 𐱅 ⁚ 𐰀 ⁚ 𐰴𐰆𐰽 ⁚ 𐰢𐰤` → korkma et[exact] a kos emin[exact]
- Satır 03: `𐰃𐰢𐰾 ⁚ 𐰴𐰆𐱃 ⁚ 𐰋 ⁚ 𐱃𐰣𐰢 ⁚ 𐱅𐰇𐰾𐰃` → ims kut[exact] ev[exact] tanm[stem] tüsi[stem]

### `arsiv-y10-yenisey-kyzyl-chiraa-1-e43-573` (`holdout_yeni_tas`, açı=90°)
- Satır 01: `𐰖𐰆𐰨𐰖𐰢𐰃 ⁚ 𐰆𐰱𐰢𐰃𐰖𐰆𐱃𐰪𐰢` → yoncymı oçmıyotañm
- Satır 02: `𐰃𐰢𐰖𐰃𐱃𐰃𐰉𐰆𐰖𐰀` → ımyıtıboya
- Satır 03: `𐰇𐰆𐰃𐰢𐰓𐰢𐰢𐰲𐰤𐰃𐰏𐰼 ⁚ 𐰆𐱅𐰋𐰯𐱃𐰢` → öoımdmmçnigr otbptm

### `arsiv-o12-30-orhon-gurvalzhyn-uul-mounta` (`holdout_yeni_tas`, açı=0°)
- Satır 01: `𐰃𐰠𐰼𐰖𐰴𐰆𐰞𐰃 ⁚ 𐰉𐰃𐰯𐰔𐰢` → ılrykolı bipzm

### `kul-tigin-anit` (`holdout_yeni_kaynak`, açı=90°)
- Satır 01: `𐰉𐰞𐰉𐰞𐰯𐰃𐰚𐰢` → blblpikm
- Satır 02: `𐰜𐰇` → kü[exact]

