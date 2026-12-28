# Bulut Eğitim Kullanım Kılavuzu (Colab & Kaggle)

Bu klasördeki hat, bilgisayarını yormadan Göktürkçe harf tanıma modellerini (`mobilenet_v2`, `convnext_tiny`, `efficientnet_v2_s`, `swin_t`, `resnet34`) GPU üzerinde eğitip karşılaştırır.

## 1. Paketi oluştur / güncelle (yerelde)
Yeni fotoğraf etiketleyip `disa_aktar.py` ve `bol.py` çalıştırdıktan sonra tek komutla paketi yenile:

```powershell
C:\Python313\python.exe C:\Users\pc\gokturk_studio\scratch\E\bulut\paketle.py
```

Çıktı: `C:\Users\pc\gokturk_studio\scratch\E\bulut\gokturk_bulut_paket.zip`  
*(Holdout'u hariç tutmak istersen sonuna `--holdout_yok` ekle.)*

## 2. Google Colab'da çalıştırma
1. Google Drive'ında `gokturk_bulut` klasörü oluştur ve `gokturk_bulut_paket.zip` dosyasını yükle.
2. [gokturk_colab_egitim.ipynb](gokturk_colab_egitim.ipynb) dosyasını Colab'da aç.
3. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seç ve **Tümünü çalıştır** de.
   - Çıktılar otomatik olarak Drive'daki `gokturk_bulut/modeller/` altına kaydedilir.
   - Oturum koparsa aynı notebook'u tekrar çalıştır: bitenler (`TAMAM`) atlanır, yarım kalanlar `devam.pt`'den sürer.
   - Sonuçta `gokturk_bulut/en_iyi_modeller.zip` ve `gokturk_bulut/rapor/karsilastirma.md` oluşur.

## 3. Kaggle'da çalıştırma
1. `gokturk_bulut_paket.zip` dosyasını Kaggle Datasets'e **Private Dataset** olarak yükle.
2. [gokturk_kaggle_egitim.ipynb](gokturk_kaggle_egitim.ipynb) dosyasını Kaggle'a içe aktar ve dataset'i ekle (**+ Add Input**).
3. Sağ panelden **Accelerator: GPU T4 x2** (veya P100) seç, **Internet: On** yap ve **Run All** / **Save & Run All** çalıştır.
   - Sonuçta `/kaggle/working/gokturk_bulut_cikti.zip` oluşur; indirip sakla.

## 4. Kazanan modeli yerelde doğrulama / saklama
İndirdiğin zip'i örneğin `C:\Users\pc\gokturk_studio\scratch\E\bulut_sonuc\` içine açıp eski `gece2` modeliyle yan yana kıyasla:

```powershell
C:\Python313\python.exe C:\Users\pc\gokturk_studio\scratch\E\bulut\olc_bulut.py `
  --modeller_dir C:\Users\pc\gokturk_studio\scratch\E\bulut_sonuc\modeller `
  --ek_model gece2_s42=C:\Users\pc\gokturk_studio\scratch\E\gece2\karisik_s42\best_model.pt `
  --cikti C:\Users\pc\gokturk_studio\scratch\E\bulut_sonuc\yerel_olcum `
  --cpu_hiz
```

> Not: Oracle Cloud (ARM/GPU) veya başka bir Linux sunucuda aynı zip'i açıp `python scratch/E/bulut/egit_gpu.py --kok <klasor> --out <cikti> --arch convnext_tiny` komutuyla doğrudan çalıştırabilirsin.
