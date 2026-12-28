# Devir brief'i: Göktürkçe harf tanıma (27.12.2026)

Kullanıcı: Han. Türkçe, kısa ve sade konuş. Önce bu dosyayı, sonra `CLAUDE.md` §1 ve §5'i oku.
`STATUS.md` ve `scratch/ORKESTRASYON_RAPORU.md` 18 Aralık'ta kaldı; çelişirse bu dosya geçerli.

## Amaç
Yazıt fotoğrafı, el yazması, dövme ve takıdaki Göktürkçe harfi tanıyan model. Canlıdaki model yalnız fontla üretilmiş görsellerle eğitildi; gerçek fotoğrafta neredeyse hiç bilemiyor. Hedef: yeni modeli kanıtlayıp Han'ın onayıyla canlıya almak.

## Klasörler
- Çalışma: `C:\Users\pc\gokturk_studio` (dal `master`, değişiklikler commit edilmedi)
- Canlı servis: `C:\Users\pc\gokturk_public` (dokunma)
- Yedek: `E:\yedek\gokturk_2026-12-25` (`siparisler/` ve yeniden üretilebilen büyük setler hariç)

| Yol (`gokturk_studio` içinde) | Ne |
|---|---|
| `gokturk_labels_v1_locked.json` | 38 sınıf, kilitli. 39. sınıf (index 38) "harf değil" |
| `scratch/B/etiketleme/` | Etiketleme sayfası (`BASLAT.bat`), kılavuz `scratch/B/NASIL-ETIKETLENIR.md` |
| `scratch/B/etiketler/` | Han'ın etiketleri; asıl kaynak |
| `scratch/B/etiketleme/disa_aktar.py` | Etiketleri `pipeline/data/real_holdout/` içine kırpıntı olarak yazar |
| `scratch/E/bol.py` | Kırpıntıları fotoğraf bazında `scratch/E/veri/` içine böler |
| `scratch/E/egit.py` | Eğitim (yalnız CPU) |
| `scratch/E/olc_gece.py`, `gece.py` | Holdout ölçümü; gece sırası (Windows'a özel) |
| `scratch/E/gece2/` | Son modeller ve `SONUC.md` |
| `scratch/E/hata/` | Yanlış okunan harflerin görselleri |

## Kardeş projeler
- `E:\gokturk_verify`: Damga Stüdyosu; yazıyı levhaya/görsele basar, harfleri kontrol eder. `notebooks/train_mobilenetv2_v2.ipynb` Kaggle eğitim notebook'u; Colab için örnek alınabilir (denenmedi).
- `E:\gokturk_vision`: taş/kazan yüzeyine yazı işler, harf yanlışsa teslimi durdurur. Kontrol modeli oyulmuş yazıda zayıf (24/64).
- İkisi de aynı 38 sınıfı kullanır, yeni modeli henüz kullanmaz. Görseli farklı hazırladıkları için modeli değiştirmeden önce eskisiyle yan yana ölç.
- İkisinde de commit edilmemiş kasım değişiklikleri var ve yedekte yoklar; üzerine yazma.
- `tamga-ai-public` sitesi Han tarafından şimdilik kapatıldı; arıza değil.

## Yapılanlar
- A: Eğitimin çökme nedeni arandı; eğitim koruma ve kaldığı yerden devamla sağlamlaştırıldı.
- B: 23 lisanslı fotoğraf toplandı, etiketleme sayfası yapıldı. Han 917 harf (36/38 sınıf) etiketledi, ayrıca 199 "harf değil" kırpıntısı var. 37 yanlış etiket Han'ın onayıyla düzeltildi.
- C: Ölçüm düzeni kuruldu.
- D: Harf bulma el yazmasında iyileşti (F1 0,34 → 0,85). Taşta hâlâ çalışmıyor (F1 0).
- E: Sentetik ve gerçek karışık eğitim iki gece çalıştı. YOLO kıyası yapılmadı.
- F: Canlıya alma başlamadı ve onaylanmadı.

## Sonuç (dar kırpma, ayrılmış fotoğraflar)
| Model | Yeni kaynaklar | Aynı el yazmasının yeni sayfaları |
|---|---|---|
| Canlı | 1/115 (%1) | 0/184 |
| **`gece2/karisik_s42` (seçilen)** | **90/115 (%78)** | **175/184 (%95)** |
| 3 modelin ortalaması | 95/115 (%83) | 173/184 (%94) |

Seçim doğrulama setine göre yapıldı. Ortalamanın üstünlüğü holdout'a bakınca görüldü; yeni fotoğrafla sınanmadan kesin sayılmaz. İkinci gece birinciye göre yeni kaynaklarda belirgin fark yaratmadı: aynı veriyle yeniden eğitmek pek kazandırmıyor.

Zayıf noktalar: Bağatur Çigşi fırça yazısı, Çince üstüne binen Irk Bitig 56, bulanık Kül Tigin ve Küli Çor. ı/i harfi a/e diye okunuyor; ince k, t, b ile m karışıyor. ş ve iç için hiç gerçek örnek yok; ld, ny, kalın d, p, ık, ok, ök, nd 1-4 örnekte.

## Kaldığımız yer ve sıradaki işler
1. **Yeni fotoğraf (en çok bu kazandırır):** ş ve iç içeren harfler, başka fırça yazmaları, net taş fotoğrafları. Lisans: `veri/LISANS-KARARI.md`, sicil: `veri/lisans-sicili.csv`. Etiketi Han verir, uydurma.
2. Han etiketleyince: `disa_aktar.py --dene`, `disa_aktar.py`, sonra `bol.py`. **`bol.py` listesinde olmayan her fotoğrafı `holdout_yeni_kaynak`'a koyar**; eğitime girecekleri `EGITIM` kümesine önceden yaz. Bir fotoğraf tek tarafa girer. En az bir yeni fotoğraf hiç bakılmamış test olarak kalsın.
3. Eğitimi Colab'a taşı (aşağıda).
4. Taş yüzeyde harf bulucu (ayrı iş).
5. F: Han'ın açık onayıyla.

## Colab
Han 27.12.2026'da eğitim verisinin Google Colab'a yüklenmesine izin verdi. Henüz hiçbir şey yüklenmedi, notebook yazılmadı.

Yüklenecek dosyalar (klasör yapısı aynen korunur, toplam 206 MB; eğitim verisinin bu listeyle açıldığı yerelde denendi, tam eğitim denenmedi):
```
gokturk_labels_v1_locked.json
pipeline/04_train_classifier.py
pipeline/05_evaluate.py
pipeline/data/dataset/  clean/  augmented/  negatives/
pipeline/data/real_holdout/ayrinti.jsonl      (yalnız bu dosya)
scratch/E/egit.py  dar.py
scratch/E/veri/egitim/  dogrulama/
```
- `holdout_*` klasörlerini yükleme; model bilgisayara indirilip burada ölçülür.
- `siparisler/`, `MM_gorsel`, fontlar ve `rules_engine` yüklenmez. Drive klasörü paylaşıma kapalı kalsın.
- `egit.py` GPU kullanmıyor. Kopyasında (`egit_gpu.py`) model `.to("cuda")` yapılmalı (optimizer'dan önce), her adımda `x, y` GPU'ya taşınmalı, `T.degerlendir(..., "cpu")` çağrıları `"cuda"` olmalı. `kalici_oku` kayıtları CPU'ya açar; optimizer durumunun GPU'ya geçtiğini kontrol et, `rng` CPU'da kalmalı.
- Görseller her turda CPU'da üretilir; GPU'ya rağmen darboğaz burası olabilir. Önce 1 turluk denemeyle süreyi ölç, `--isci` değerini çekirdek sayısına göre ayarla.
- `--out` Drive'da olsun; oturum kapanırsa aynı komut `devam.pt`'den sürer.
- Son gecenin ayarı: `python egit.py --out <klasör> --epochs 20 --adet 6000 --seed 42` (diğer tohumlar 7 ve 123).
- `gece.py` Colab'da çalışmaz. Yeni modeli `olc_gece.py`'deki `main([(ad, yol, 0)], cikti)` ile yerelde ölç.

## Değişmez kurallar
- Colab izni yalnız yukarıdaki listeyi kapsar; Gemini izni aşağıda. Hugging Face, EVREN ve başka servislere veri, etiket, font, model gitmez.
- **Gemini izni (Han, 27.12.2026):** Antigravity içindeki Gemini yazıt/harf görsellerini, etiketleri ve eğitim/ölçüm kodunu okuyabilir. Font, `rules_engine`, model ağırlığı (`.pt`) ve `siparisler/` okutulmaz. Gemini'nin harf tahmini etiket sayılmaz; etiketi Han onaylar. Holdout görsellerine bakıp eğitimi ona göre ayarlama.
- `gokturk_labels_v1_locked.json`, `data/holdout`, `gokturk_public` ve `best.pt` değiştirilmez. Silmek yok, `_arsiv/`'e taşı.
- Modeli holdout'a bakarak seçme. Han istemeden commit etme.

## Bilgisayar uyarısı
23-25 Aralık'ta 4 mavi ekran oldu. RAM'den şüpheleniliyor, kanıt yok, bellek testi yapılmadı. Çözülene kadar yerelde uzun eğitim çalıştırma. Ayrıntı: `scratch/BRIEF-donanim.md`.
