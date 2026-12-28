# Faz 4 Raporu: Olasılıksal Yazıt Çözücü Ablasyon Kıyaslaması

- **Model(ler):** `scratch/E/bulut_sonuc/en_iyi/best_model.pt` (`convnext_tiny`, seed=7, ep=19, T=1.1580)
- **Değerlendirilen fotoğraf:** 23 (`bitti=True`)
- **EDPT ters dizin:** 8703 benzersiz dizi / 9393 madde başı
- **Ağırlıklar:** `lambda_harm=1.6`, `lambda_soft=0.7`, `lambda_edpt_exact=1.2`, `lambda_edpt_stem=0.6`, `max_lex_gain=1.8`

## 1. Ana Kıyaslama (Eğitim/Doğrulama vs Holdout)

| Küme | Harf (n) | Ham Top-1 | Faz 4 (Sadece Uyum) | Faz 4 (Uyum + EDPT) | Düzeltme / Bozma / Nötr |
|---|---:|---:|---:|---:|---:|
| **Holdout** | 322 | 289/322 (%89.75) | 289/322 (%89.75) | 290/322 (%90.06) | +1 / -0 / 2 |
| **Eğitim/Doğrulama** | 912 | 903/912 (%99.01) | 904/912 (%99.12) | 903/912 (%99.01) | +1 / -1 / 0 |
| **TOPLAM** | 1234 | 1192/1234 (%96.60) | 1193/1234 (%96.68) | 1193/1234 (%96.68) | +2 / -1 / 2 |

## 2. Alt Bölme Dağılımı

| Alt Bölme | n | Ham Top-1 | Sadece Uyum | Uyum + EDPT | Fark (Uyum+EDPT) |
|---|---:|---:|---:|---:|---:|
| `holdout_yeni_kaynak` | 10 | 8/10 (%80.0) | 8/10 (%80.0) | 9/10 (%90.0) | +1 |
| `holdout_ayni_yazma` | 184 | 176/184 (%95.7) | 176/184 (%95.7) | 176/184 (%95.7) | +0 |
| `holdout_yeni_tas` | 128 | 105/128 (%82.0) | 105/128 (%82.0) | 105/128 (%82.0) | +0 |
| `dogrulama` | 53 | 52/53 (%98.1) | 53/53 (%100.0) | 53/53 (%100.0) | +1 |
| `egitim` | 859 | 851/859 (%99.1) | 851/859 (%99.1) | 850/859 (%99.0) | -1 |

## 3. Sözlük Eşleşme Oranı (Kelime Bazlı)

- **Eğitim/Doğrulama:** tam=146/276 (%52.9), kök+ek=22/276 (%8.0), toplam=168/276 (%60.9)
- **Holdout:** tam=39/81 (%48.1), kök+ek=4/81 (%4.9), toplam=43/81 (%53.1)

## 4. Fotoğraf Bazlı Özet

| Fotoğraf | Bölme | Açı | n | Ham Top-1 | Uyum | Uyum+EDPT | Fark |
|---|---|---:|---:|---:|---:|---:|---:|
| `arsiv-m06-u-174a-b-tm-336-408-u0174absei` | `egitim` | 180° | 6 | 6 | 6 | 6 | +0 |
| `arsiv-m07-or-8212-76-1863` | `egitim` | 0° | 61 | 59 | 59 | 59 | +0 |
| `arsiv-m08-u-179-tm-334-408-u0179seite1` | `egitim` | 0° | 11 | 11 | 11 | 11 | +0 |
| `arsiv-m09-mainz-169a-b-c-d-t-i-mainz0169` | `egitim` | 0° | 6 | 5 | 5 | 5 | +0 |
| `arsiv-m10-u-181-t-ii-t-408-u0181verso` | `egitim` | 0° | 21 | 21 | 21 | 21 | +0 |
| `arsiv-m11-u-179-tm-334-408-u0179seite2` | `egitim` | 0° | 8 | 8 | 8 | 8 | +0 |
| `arsiv-m12-irk-bitig-kitabin-resmi-image` | `egitim` | 0° | 106 | 104 | 104 | 104 | +0 |
| `arsiv-m13-mainz-169a-b-c-d-t-i-mainz0169` | `egitim` | 0° | 4 | 4 | 4 | 4 | +0 |
| `arsiv-m14-mainz-377-t-ii-t-20-408-mainz0` | `holdout_yeni_tas` | 0° | 45 | 35 | 35 | 35 | +0 |
| `arsiv-m15-irk-bitig-kitabin-resmi-image` | `egitim` | 0° | 104 | 103 | 103 | 102 | -1 |
| `arsiv-m16-irk-bitig-kitabin-resmi-image` | `egitim` | 0° | 111 | 111 | 111 | 111 | +0 |
| `arsiv-o12-30-orhon-gurvalzhyn-uul-mounta` | `holdout_yeni_tas` | 0° | 13 | 9 | 9 | 9 | +0 |
| `arsiv-y01-yenisey-begre-e-11-540` | `egitim` | 270° | 12 | 12 | 12 | 12 | +0 |
| `arsiv-y08-yenisey-kyzyl-chiraa-2-e44-577` | `holdout_yeni_tas` | 270° | 25 | 24 | 24 | 24 | +0 |
| `arsiv-y10-yenisey-kyzyl-chiraa-1-e43-573` | `holdout_yeni_tas` | 90° | 45 | 37 | 37 | 37 | +0 |
| `irk-bitig-06` | `egitim` | 0° | 111 | 111 | 111 | 111 | +0 |
| `irk-bitig-07` | `egitim` | 0° | 104 | 103 | 103 | 103 | +0 |
| `irk-bitig-08` | `egitim` | 0° | 89 | 89 | 89 | 89 | +0 |
| `irk-bitig-09` | `holdout_ayni_yazma` | 0° | 120 | 119 | 119 | 119 | +0 |
| `irk-bitig-53` | `egitim` | 0° | 105 | 104 | 104 | 104 | +0 |
| `irk-bitig-56` | `holdout_ayni_yazma` | 0° | 64 | 57 | 57 | 57 | +0 |
| `irk-bitig-fal11` | `dogrulama` | 0° | 53 | 52 | 53 | 53 | +1 |
| `kul-tigin-anit` | `holdout_yeni_kaynak` | 90° | 10 | 8 | 8 | 9 | +1 |

## 5. Değişen Harf Kayıtları (Uyum + EDPT)

| Durum | Fotoğraf | Bölme | Önce (p) | Sonra (p) | Gerçek | Neden | Okuma |
|---|---|---|---|---|---|---|---|
| BOZMA | `arsiv-m15-irk-bitig-kitabin-resmi-image` | `egitim` | `y_front` (0.2168) | `cluster_nc` (0.1087) | `y_front` | sozluk | `ini` |
| NOTR | `arsiv-y10-yenisey-kyzyl-chiraa-1-e43-573` | `holdout_yeni_tas` | `y_back` (0.3692) | `vowel_oe_ue` (0.2109) | `t_front` | uyum | `öoımbmmçnögr` |
| NOTR | `irk-bitig-56` | `holdout_ayni_yazma` | `b_back` (0.441) | `cluster_ld` (0.1393) | `r_front` | uyum | `ldklis` |
| DUZELTME | `irk-bitig-fal11` | `dogrulama` | `k_front` (0.4708) | `ny_nopolar` (0.3584) | `ny_nopolar` | uyum | `ñig` |
| DUZELTME | `kul-tigin-anit` | `holdout_yeni_kaynak` | `g_back` (0.2812) | `t_front` (0.2468) | `t_front` | sozluk | `tü` |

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
- Satır 01: `𐰦𐰆𐰑𐰣𐰢𐰀 ⁚ 𐰆𐰇𐰢𐰃𐰖𐰆𐱃𐰋𐰢` → ndodnma oömiyotbm
- Satır 02: `𐱅𐰢𐰖𐰃𐱃𐰃𐰉𐰆𐰦𐰀` → tamyıtıbona
- Satır 03: `𐰇𐰆𐰃𐰢𐰋𐰢𐰢𐰲𐰤𐰇𐰏𐰼 ⁚ 𐰓𐱅𐰑𐰺𐱃𐰢` → öoımbmmçnögr dtdrtm

### `arsiv-o12-30-orhon-gurvalzhyn-uul-mounta` (`holdout_yeni_tas`, açı=0°)
- Satır 01: `𐱅𐰠𐰼𐰃𐰴𐰆𐰞𐰃 ⁚ 𐰉𐰴𐱅𐰼𐰢` → tlrıkolı bktrm

### `kul-tigin-anit` (`holdout_yeni_kaynak`, açı=90°)
- Satır 01: `𐰉𐰞𐰉𐰶𐱅𐰃𐰚𐰢` → blabktıkm
- Satır 02: `𐱅𐰇` → tü[exact]

