# Canlı / Kardeş Proje Yan Yana A/B Kıyaslama Raporu

Hiçbir canlı veya kardeş projeye dokunulmadan salt-okunur ölçülmüştür (`conf_threshold=0.6`, ham softmax).

## 1. Modeller

| Model | Mimari | Boyut | CPU (1 glif) | Doğrulama Sıcaklık `T*` | Not |
|---|---|---:|---:|---:|---|
| `public_canli` | `mobilenet_v2` | 8.9 MB | 8.9 ms | 1.0000 | SONLU_OLMAYAN (['features.2.conv.1.1.running_var']) |
| `studio_vision_eski` | `mobilenet_v2` | 8.9 MB | 7.5 ms | 1.0000 | SONLU_OLMAYAN (['features.1.conv.0.1.running_var', 'features.6.conv.1.1.running_var']) |
| `verify_eski` | `mobilenet_v2` | 8.9 MB | 10.1 ms | 1.0000 | SONLU_OLMAYAN (['features.4.conv.1.1.running_var']) |
| `faz2_mobil_s123` | `mobilenet_v2` | 8.9 MB | 11.2 ms | 0.9858 | temiz |
| `faz2_convnext_s42` | `convnext_tiny` | 106.3 MB | 50.8 ms | 1.1654 | temiz |

## 2. Alan Bazlı Top-1 Doğruluk Özeti (%)

| Model | `public_holdout` | `studio_val (n=500)` | `arc_engraved (n=380)` | `holdout_yeni_kaynak` | `holdout_ayni_yazma` | `holdout_yeni_tas` |
|---|---:|---:|---:|---:|---:|---:|
| `public_canli` | 63/150 (**%42.0**) | 374/500 (**%74.8**) | 23/380 (**%6.0**) | 1/115 (**%0.9**) | 0/184 (**%0.0**) | 0/149 (**%0.0**) |
| `studio_vision_eski` | 78/150 (**%52.0**) | 489/500 (**%97.8**) | 38/380 (**%10.0**) | 6/115 (**%5.2**) | 10/184 (**%5.4**) | 5/149 (**%3.4**) |
| `verify_eski` | 75/150 (**%50.0**) | 490/500 (**%98.0**) | 76/380 (**%20.0**) | 5/115 (**%4.3**) | 9/184 (**%4.9**) | 7/149 (**%4.7**) |
| `faz2_mobil_s123` | 83/150 (**%55.3**) | 494/500 (**%98.8**) | 267/380 (**%70.3**) | 100/115 (**%87.0**) | 174/184 (**%94.6**) | 111/149 (**%74.5**) |
| `faz2_convnext_s42` | 81/150 (**%54.0**) | 493/500 (**%98.6**) | 289/380 (**%76.0**) | 97/115 (**%84.3**) | 173/184 (**%94.0**) | 121/149 (**%81.2**) |

## 3. Ayrıntılı Tablo (`conf >= 0.6` Kabul Kesinliği, Kapsam ve Negatif Sahte Pozitif)

| Alan | Model | Top-1 | ≥0.6 Kabul (doğru/kabul) | Kesinlik | Kapsam | `harf_degil` FP |
|---|---|---:|---:|---:|---:|---:|
| `public_holdout` | `public_canli` | 63/150 (%42.0) | 61/69 | %88.4 | %46.0 | — |
| `public_holdout` | `studio_vision_eski` | 78/150 (%52.0) | 75/101 | %74.3 | %67.3 | — |
| `public_holdout` | `verify_eski` | 75/150 (%50.0) | 75/88 | %85.2 | %58.7 | — |
| `public_holdout` | `faz2_mobil_s123` | 83/150 (%55.3) | 73/84 | %86.9 | %56.0 | — |
| `public_holdout` | `faz2_convnext_s42` | 81/150 (%54.0) | 81/111 | %73.0 | %74.0 | — |
| `studio_val (n=500)` | `public_canli` | 374/500 (%74.8) | 347/386 | %89.9 | %77.2 | — |
| `studio_val (n=500)` | `studio_vision_eski` | 489/500 (%97.8) | 486/489 | %99.4 | %97.8 | — |
| `studio_val (n=500)` | `verify_eski` | 490/500 (%98.0) | 484/486 | %99.6 | %97.2 | — |
| `studio_val (n=500)` | `faz2_mobil_s123` | 494/500 (%98.8) | 492/496 | %99.2 | %99.2 | — |
| `studio_val (n=500)` | `faz2_convnext_s42` | 493/500 (%98.6) | 492/499 | %98.6 | %99.8 | — |
| `arc_engraved (n=380)` | `public_canli` | 23/380 (%6.0) | 11/14 | %78.6 | %3.7 | — |
| `arc_engraved (n=380)` | `studio_vision_eski` | 38/380 (%10.0) | 24/39 | %61.5 | %10.3 | — |
| `arc_engraved (n=380)` | `verify_eski` | 76/380 (%20.0) | 62/70 | %88.6 | %18.4 | — |
| `arc_engraved (n=380)` | `faz2_mobil_s123` | 267/380 (%70.3) | 213/234 | %91.0 | %61.6 | — |
| `arc_engraved (n=380)` | `faz2_convnext_s42` | 289/380 (%76.0) | 284/336 | %84.5 | %88.4 | — |
| `holdout_yeni_kaynak` | `public_canli` | 1/115 (%0.9) | 1/1 | %100.0 | %0.9 | 0/14 |
| `holdout_yeni_kaynak` | `studio_vision_eski` | 6/115 (%5.2) | 6/21 | %28.6 | %18.3 | 2/14 |
| `holdout_yeni_kaynak` | `verify_eski` | 5/115 (%4.3) | 5/10 | %50.0 | %8.7 | 0/14 |
| `holdout_yeni_kaynak` | `faz2_mobil_s123` | 100/115 (%87.0) | 87/93 | %93.5 | %80.9 | 1/14 |
| `holdout_yeni_kaynak` | `faz2_convnext_s42` | 97/115 (%84.3) | 96/114 | %84.2 | %99.1 | 2/14 |
| `holdout_ayni_yazma` | `public_canli` | 0/184 (%0.0) | 0/5 | %0.0 | %2.7 | 0/43 |
| `holdout_ayni_yazma` | `studio_vision_eski` | 10/184 (%5.4) | 3/19 | %15.8 | %10.3 | 11/43 |
| `holdout_ayni_yazma` | `verify_eski` | 9/184 (%4.9) | 2/18 | %11.1 | %9.8 | 5/43 |
| `holdout_ayni_yazma` | `faz2_mobil_s123` | 174/184 (%94.6) | 172/176 | %97.7 | %95.7 | 0/43 |
| `holdout_ayni_yazma` | `faz2_convnext_s42` | 173/184 (%94.0) | 173/180 | %96.1 | %97.8 | 0/43 |
| `holdout_yeni_tas` | `public_canli` | 0/149 (%0.0) | 0/0 | %0.0 | %0.0 | 0/3 |
| `holdout_yeni_tas` | `studio_vision_eski` | 5/149 (%3.4) | 2/6 | %33.3 | %4.0 | 0/3 |
| `holdout_yeni_tas` | `verify_eski` | 7/149 (%4.7) | 5/6 | %83.3 | %4.0 | 0/3 |
| `holdout_yeni_tas` | `faz2_mobil_s123` | 111/149 (%74.5) | 95/108 | %88.0 | %72.5 | 0/3 |
| `holdout_yeni_tas` | `faz2_convnext_s42` | 121/149 (%81.2) | 120/140 | %85.7 | %94.0 | 1/3 |

## 4. Notlar
- `public_holdout` içindeki görseller `gokturk_public/data/holdout` klasöründen doğrudan okunmuştur (stil/sentetik).
- `studio_val (n=500)` ve `arc_engraved (n=380)` deterministik tabakalı örneklemdir (`seed=42`).
- Gerçek holdout setleri (`holdout_yeni_kaynak`, `holdout_ayni_yazma`, `holdout_yeni_tas`) `dar` kırpmayla ölçülmüştür.
- Canlı `gokturk_public`, `E:\gokturk_verify` ve `E:\gokturk_vision` şu an 39-sınıflı `mobilenet_v2` yükler (`idx_to_class.json` birebir aynı); **`faz2_mobil_s123` (8.9 MB) sıfır kod değişikliğiyle doğrudan değiştirilebilir (drop-in)**.
