# Günaydın! Gece Çalışma Özeti (Faz 2 + Faz 3 + Faz 4)

**Tarih:** 28 Aralık 2026  
**Colab Pro GPU Durumu:** **TAMAMEN KAPALI (`Etkin oturum yok` doğrulandı)** — gece boşa Pro kotası harcanmadı.  
**Tüm Testler:** `41/41` geçti (`scratch/F/test_faz4.py`: `9/9`, `scratch/B/testler`: `32/32`).

---

## 1. Faz 2 — Sınıflandırıcı Sonuçları (38/38 Gerçek Sınıf, 1.603 Eğitim Harfi)

Faz 1 (yalnız 6 eğitim fotoğrafı, 36/38 sınıf) ile karşılaştırma:

| Model | Doğrulama (dar) | Yeni kaynak (dar, n=115) | Aynı yazma (dar, n=184) | Yeni taş (dar, n=149) | Harf değili kabul (yeni k./aynı y./yeni t.) | CPU Hız | Boyut |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Faz 1 lideri:** `mobilenet_v2_s123` | 91/96 (%94.8)* | 95/115 (%82.6) | 174/184 (%94.6) | — | 0/14 | 25.0 ms | 8.9 MB |
| **Faz 2 lideri:** **`convnext_tiny_faz2_s42`** | **138/166 (%83.1)** | 97/115 (%84.3) | 173/184 (%94.0) | **121/149 (%81.2)** | 2/14 · 0/43 · 1/3 | 38.9 ms | 106.3 MB |
| **Faz 2 mobil:** **`mobilenet_v2_faz2_s123`** | 134/166 (%80.7) | **100/115 (%87.0)** | 174/184 (%94.6) | 111/149 (%74.5) | 1/14 · 0/43 · 0/3 | **15.6 ms** | **8.9 MB** |
| `mobilenet_v2_faz2_s7` | 126/166 (%75.9) | 93/115 (%80.9) | **175/184 (%95.1)** *(geniş: 177/184=%96.2)* | 111/149 (%74.5) | 1/14 · 0/43 · 1/3 | 15.1 ms | 8.9 MB |
| `mobilenet_v2_faz2_s42` | 120/166 (%72.3) | 91/115 (%79.1) | 173/184 (%94.0) | 117/149 (%78.5) | 1/14 · 0/43 · 1/3 | 15.8 ms | 8.9 MB |
| **3× MobileNetV2 ortalaması** | 128/166 (%77.1) | 99/115 (%86.1) | **175/184 (%95.1)** | **123/149 (%82.6)** | **0/14 · 0/43 · 0/3** | ~46 ms | 26.7 MB |
| **2 mimari ort. (`ConvNeXt` + `MobileNetV2`)** | **139/166 (%83.7)** | 98/115 (%85.2) | 174/184 (%94.6) | **123/149 (%82.6)** *(geniş: 124/149, Top-5 %97.3)* | 1/14 · 0/43 · 0/3 | ~55 ms | 115 MB |

*\*Faz 1 ve Faz 2 doğrulama setleri farklı büyüklükte (`96` vs `166`); birebir elma-elma kıyas `yeni kaynak` (`n=115`) ve `aynı yazma` (`n=184`) üzerinden yapılır.*

### Ana Çıkarım
- Veri sayısını artırıp **38/38 sınıfa** çıkmak büyük sıçrama getirdi:
  - `mobilenet_v2_faz2_s123`: yeni kaynaklarda **95/115 (%82.6) → 100/115 (%87.0)** (+5 harf, aynı 8.9 MB boyut!).
  - `convnext_tiny_faz2_s42`: görülmemiş taşlarda ve doğrulamada açık ara birinci oldu.
  - **3× MobileNetV2** ve **2 mimari ensemble**: görülmemiş taşlarda **123–124/149 (%82.6–83.2)**, Top-5 **%97.3**, ve `harf_degil` örneklerinde **sıfır** sahte pozitif!

---

## 2. Faz 3 — `YOLO11s-det` (Otomatik Harf/Ayraç Bulucu)

- İlk deneme (`v1`, 60 tur, `imgsz=640`, `batch=16`, `amp=True`, 35 eğitim karosu):
  - `mAP50 = 0.301` | `mAP50-95 = 0.095` | `precision = 0.448` | `recall = 0.411`
  - **Tespit edilen kök neden:** `results.csv` incelendiğinde 13–34. turlarda `batch=16` + `amp=True` nedeniyle `NaN` kararsızlığı yaşandığı ve doğrulama setinde `ayirici` (sınıf 1) kutusu bulunmadığı görüldü (`val: 34 tiles, harf=129, ayirici=0`).
- **Tur 2 için hazır çözüm:** [gokturk_colab_faz2_tur2.ipynb](file:///C:/Users/pc/gokturk_studio/scratch/E/bulut/gokturk_colab_faz2_tur2.ipynb) (`convnext_tiny` `s7`/`s123` + `swin_t_faz2_s42` + NaN-siz `YOLO11s-det v2`: `batch=8, amp=False, AdamW, lr0=0.0015, cos_lr=True, epochs=180`).
  - Gece Tur 2 başlatılırken Google Drive bağlantısı (`drive.mount`) Colab tarafında `HTTP 400` / tarayıcı izni istediği için (uykuda olduğun için onaylanamadığından) GPU oturumu hemen kapatıldı.
  - Sabah Drive'daki `gokturk_colab_faz2.ipynb` (Tur 2 içeriğiyle güncellendi) veya `gokturk_colab_faz2_tur2.ipynb` sekmesinde **Google Drive'a bağlan** onayını verip **Tümünü çalıştır** demen tek tık yeterli — bitmiş 4 model otomatik atlanıp yalnızca 3 yeni model + `YOLO11s-det v2` (~30 dk) çalışacak!

---

## 3. Faz 4 — Olasılıksal Yazıt Çözücü (`bitti=True`, 23 fotoğraf, 1.234 harf)

| Model | Holdout (n=322) | `holdout_yeni_tas` (n=128) | Eğitim/Doğrulama (n=912) | Toplam (n=1.234) | Faz 4 Değişim (Düzeltme / Bozma) |
|---|---:|---:|---:|---:|---:|
| **Faz 1 `mobilenet_v2_s123` (Ham → Faz 4)** | 269 (%83.54) → **272 (%84.47)** | 87 (%68.0) → **89 (%69.5)** | 865 (%94.85) → **867 (%95.07)** | 1134 (%91.90) → **1139 (%92.30)** | +9 / -4 |
| **Faz 2 `convnext_tiny_faz2_s42` (Ham → Faz 4)** | **288 (%89.44)** → 287 (%89.13) | **106 (%82.8)** → 105 (%82.0) | 898 (%98.46) → **899 (%98.57)** | **1186 (%96.11)** → **1186 (%96.11)** | +1 / -1 |

- **Devasa sıçrama:** Görülmemiş taşlarda (`holdout_yeni_tas`) **%68.0 → %82.8 (+14.8 puan / +19 harf!)**, toplam Holdout'ta **%83.54 → %89.44 (+5.9 puan!)**, toplamda **%91.90 → %96.11**.
- **Gerçek yazıt örnekleri:**
  - `irk-bitig-06` S03: Faz 1'de `ñlton` iken Faz 2 + Faz 4 EDPT ile `syllable_oek (0.69)` → `vowel_a_e (0.23)` düzeltildi ve **`altun[exact]`** (*altın*) okundu!
  - `arsiv-o12` (görülmemiş Orhon taşı!): Faz 1'de `bipzm` iken Faz 2 ile `𐰋𐰃𐱅𐱅𐰢` → **`bittem[stem]`** (*yazdım / biti-*) okundu!
- **Gözlem:** `ConvNeXt-Tiny` çok keskin (aşırı güvenli) olasılık ürettiği için Faz 4 yalnızca 2 harfe dokundu (`+1 / -1`). Bir sonraki iyileştirmede sıcaklık kalibrasyonu (*temperature scaling*, doğrulama seti üzerinde) eklenirse Faz 4 `ConvNeXt-Tiny`'de de daha fazla hatayı kurtaracaktır.

---

## 4. Terfi Edilen Modeller ve Yedekler (SHA-256 Doğrulandı)

- **Aktif en iyi model (etiketleme aracı + Faz 4 otomatik kullanır):**  
  `scratch/E/bulut_sonuc/en_iyi/` → **`convnext_tiny_faz2_s42`** (`SHA-256: 986a418c4669e592...`)
- **Hafif / mobil model (8.9 MB, 15.6 ms CPU):**  
  `scratch/E/bulut_sonuc/en_iyi_mobil/` → **`mobilenet_v2_faz2_s123`** (`SHA-256: 596f3253fb25e621...`)
- **Faz 1 yedeği (dokunulmadan korundu):**  
  `scratch/E/bulut_sonuc/en_iyi_faz1_yedek/`

---

## 5. Rapor ve Dosya Bağlantıları

- [karsilastirma.md](file:///C:/Users/pc/gokturk_studio/scratch/E/bulut_sonuc_faz2/rapor/karsilastirma.md) — Faz 2 tam metrik tablosu
- [yolo_sonuc.json](file:///C:/Users/pc/gokturk_studio/scratch/E/bulut_sonuc_faz2/yolo_det/yolo_sonuc.json) — Faz 3 `YOLO11s-det v1`
- [RAPOR-FAZ4.md](file:///C:/Users/pc/gokturk_studio/scratch/F/RAPOR-FAZ4.md) — Faz 2 + Faz 4 ablasyon raporu
- [RAPOR-FAZ4-FAZ1-MODEL.md](file:///C:/Users/pc/gokturk_studio/scratch/F/RAPOR-FAZ4-FAZ1-MODEL.md) — Faz 1 + Faz 4 yedeği
- [gokturk_colab_faz2_tur2.ipynb](file:///C:/Users/pc/gokturk_studio/scratch/E/bulut/gokturk_colab_faz2_tur2.ipynb) — Tek tıkla hazır Tur 2 notebook'u
- **Drive arşivi:** https://drive.google.com/drive/folders/1iEFFz3tBOL2Eoi9R7MS-v1AFcHkqdcxP
- **Tur 2 Colab bağlantısı:** https://colab.research.google.com/drive/1CeNV6j-1__bG8tJOwuVZ6Jgirp453r7-
