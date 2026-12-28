# CLAUDE.md — Göktürk Vision & Verify · Orkestrasyon Brifi (Faz V1)

> Kalıcı talimat. Hazırlanma: 17 Ara 2026 (claude.ai oturumu, Han onayıyla).
> Sen **orkestratörsün**: işi paralel iş akışlarına böl, her akışı ayrı alt ajana (Task/subagent) ver,
> sonuçları birleştir, çakışmaları sen çöz. Kendin kod yazmak yerine dağıt + denetle.

## 0. Hedef

Göktürkçe (Orhun, 38+1 sınıf, şema `gokturk_labels_v1_locked.json` — KİLİTLİ, değiştirilmez) harf sınıflandırıcı ve
kelime segmentasyonunu **sentetik font render'ından gerçek dünyaya** taşımak:
yazıt fotoğrafı, dövme, takı/nakış, el yazısı.

Başarı ölçütleri (Faz V1 sonu):
1. Eğitim NaN'sız, tekrarlanabilir (seed sabit), `best.pt` seçimi doğrulanmış.
2. **Gerçek dünya holdout seti** (≥300 görsel, elle etiketli) üzerinde mevcut model vs yeni model raporu.
3. En az bir alternatif mimari (YOLO-cls) yerelde kıyaslanmış.
4. Verify servisinde (`gokturk_public`) yeni model, eski modelle A/B karşılaştırmalı, Han onayına hazır.

## 1. 🔴 Veri güvenliği — DEĞİŞMEZ (önce oku)

Kaynak: `E:\EVREN Aİ DEVLET\CLAUDE.md`. Orada Göktürkçe veri seti, etiketler, yazım kuralı motoru ve font hattı
**KIRMIZI**: onay verilse bile EVREN'e gönderilmez; EVREN'e veri seti/model yüklenmez.
Han EVREN'in bu süreçte kullanılmasını istedi → aşağıdaki **sınır** içinde kullanılır. Sınırı genişletmek
yalnız Han'ın o dosyaya yazdığı açık ekle olur; sen genişletmeyi önerme, atlatmaya çalışma.

| Ne | EVREN | Ücretsiz dış API | Yerel |
|---|---|---|---|
| Göktürkçe görseller, etiketler, veri seti, holdout | ❌ | ❌ | ✅ |
| Model ağırlıkları (.pt), font dosyaları, yazım kuralı motoru (`rules_engine`) | ❌ | ❌ | ✅ |
| Müşteri/sipariş görselleri (`siparisler/`) | ❌ | ❌ | ✅ — yalnız Han'ın müşteri izni kayıtlıysa veri setine |
| Göktürkçe içermeyen genel eğitim kodu (train loop, augment, metrik) | 🟡 dosya bazında Han onayı | 🟡 aynı | ✅ |
| Genel teknik soru, kütüphane/hata araştırması, kamuya açık makale özeti | 🟢 | 🟢 | ✅ |
| Sentetik, Göktürkçe olmayan test verisi | 🟢 | 🟢 | ✅ |

- EVREN çağrısı **yalnız** `E:\EVREN Aİ DEVLET\evren_client.py` üzerinden (guard + audit + dry-run). Doğrudan curl/SDK yok.
- 🟡 gönderimde format: `[EVREN'E GİDECEK] dosya: X · boyut: Y · model: Z · onaylıyor musun?` — tek onay tek istek.
- Ücretsiz dış API'ler için de aynı tablo + aynı onay formatı (`[DIŞ API'YE GİDECEK] servis: …`). Dış API çağrılarını
  `scratch/dis_api_audit.jsonl`'a yerel kayıt düş (zaman, servis, ilk 200 karakter, SHA-256). Anahtar loglanmaz.
- Guard bir isteği engellerse: içeriği kırpıp yeniden deneme. Raporla ve bekle.
- Hugging Face: kullanıcı `idikuterke` olarak bağlı. **Hiçbir Göktürkçe veri/model HF'ye yüklenmez** (public de private de).
  HF yalnız açık model/veri **indirmek** ve dokümantasyon okumak için.

- **İstisna (Han, 27.12.2026):** Eğitim verisi ve etiketleri yalnız Google Colab'a, eğitim amacıyla yüklenebilir. Dosya listesi: `DEVIR-ANTIGRAVITY.md`, "Colab".
  Holdout, `siparisler/`, fontlar ve `rules_engine` kapsam dışı. Diğer dış servisler için tablo aynen geçerli.
- **İstisna (Han, 27.12.2026):** Antigravity içindeki Gemini yazıt/harf görsellerini, etiketleri ve eğitim/ölçüm kodunu okuyabilir.
  Fontlar, `rules_engine`, model ağırlıkları ve `siparisler/` kapsam dışı.

## 2. Mevcut durum (17 Ara 2026 itibarıyla tespit)

- `gokturk_public`: FastAPI + MobileNetV2 (224px, 39 sınıf, conf 0.6), Render'da canlı. Veri: clean 702, augmented 3.501,
  negatives 1.610, holdout 386 — **tamamı sentetik font render'ı** (Gokturk-* ve Gokturk-Orkun-*; Noto Sans Old Turkic türevleri, OFL).
- `model/training_history.json`: ep20 val_acc 0.994 → **ep21 loss=NaN, acc %4'e çöküş**.
- `pipeline/04_train_classifier.py`: AdamW lr=3e-4, CosineAnnealing; **gradient clipping yok, NaN koruması yok.**
- `pipeline/`: 01–07 adımları, `model/`, `model_v2_augmented/`, `segmented_test_*`; `tamga-mcp-server/` MCP sunucusu.
- Atlas'ta lisans süzgeci var: `C:\Users\pc\onoz-atlas\kb\commons_suzgec.py` / `commons_aday.py` (Wikimedia Commons).

## 3. İş akışları (paralel alt ajanlar)

Her akış: kendi dalı/klasörü (`scratch/<akis>/`), kendi `RAPOR.md`'si, bitişte orkestratöre özet.
Bağımlılık: A → (C,E) · B → C · D bağımsız · F en son.

**A — Eğitim kararlılığı (yerel, önce bu)**
- 21. epoch çöküşünü yeniden üret (seed sabit). Kök neden hipotezleri: lr/cosine + sınıf dengesizliği, augment'te bozuk görsel (NaN/inf piksel), AMP yoksa sayısal taşma, boş batch.
- Ekle: `clip_grad_norm_(…, 1.0)`, `torch.isfinite(loss)` kontrolü → atla + logla, veri yükleyicide görsel doğrulama, early stopping, en iyi checkpoint'in hangi epoch olduğunu `best.json`'a yaz.
- Mevcut `best_model.pt`'nin NaN öncesi (≤ep20) olduğunu doğrula.

**B — Gerçek dünya veri hattı (yerel)**
- Kaynaklar: (1) Wikimedia Commons'ta Orhun/Yenisey/Talas yazıt fotoğrafları — **yalnız CC0, kamu malı, CC BY 4.0/2.0** (Atlas lisans kuralı; BY-SA/NC/ND/belirsiz YASAK) → `commons_suzgec.py`'yi yeniden kullan, lisans sicili `veri/lisans-sicili.csv`;
  (2) Han'ın kendi çektiği/ürettiği görseller; (3) sipariş görselleri yalnız müşteri izni kayıtlıysa.
- Harf kırpma: `07_segment_word.py` ile aday kutular → **Han etiketler** (etiketleme arayüzü: basit yerel web sayfası; sınıf listesi kilitli şemadan).
- Çıktı: `data/real/` (eğitim) ve `data/real_holdout/` (≥300, eğitimde ASLA kullanılmaz; aynı yazıt/aynı fotoğraf iki tarafa düşmez — kaynak bazlı bölme).

**C — Değerlendirme düzeneği (yerel)**
- Tek komut: `python pipeline/05_evaluate.py --model X --set {synthetic_holdout,real_holdout}` → top-1/top-5, sınıf başı F1, karışıklık matrisi, "harf değil" sınıfının yanlış kabul oranı, kalibrasyon (conf 0.6 eşiği hâlâ doğru mu).
- Rapor: `scratch/C/karsilastirma.md` (mevcut model vs A çıktısı vs E çıktısı).

**D — Segmentasyon (yerel)**
- `07_segment_word.py`'yi gerçek fotoğrafta ölç (kelime → harf kutuları). Başarısızsa: sağdan sola okuma yönü, ayırıcı (:) işaretleri, eğik yüzey. Gerekirse YOLO-det (harf kutusu) için etiket formatı hazırla.

**E — Mimari kıyas (yerel)**
- Aynı veriyle: MobileNetV2 (A'dan) vs `yolo11s-cls`/`yolo11n-cls` (Ultralytics, yerel). Gecikme (CPU, Render koşulu) + doğruluk tablosu.
- Not: Ultralytics ağırlıkları AGPL-3.0 → ticari verify servisinde lisans sonucu raporlanır, karar Han'ın.

**F — Entegrasyon (en son, Han onayıyla)**
- `gokturk_public`'te model yolunu parametrik yap, eski/yeni modeli aynı istekte çalıştıran A/B uç noktası (yalnız yerel/test). Production'a geçiş Han'ın onayı.

## 4. EVREN ve ücretsiz API'lerin rolü (sınır içinde)

Yalnız §1 tablosundaki 🟢/🟡 işler:
- **Kod danışmanı:** Göktürkçe içermeyen genel train loop / augment / metrik kodunu (dosya bazında onayla) EVREN `glm-5.3` veya `deepseek-v4.1-flash`'a gözden geçirt; ikinci görüş olarak kullan, kararı sen ver.
- **Araştırma:** NaN, sınıf dengesizliği, few-shot fine-tune, sentetik→gerçek alan uyarlaması (domain adaptation) üzerine kamuya açık makale ve dokümantasyon özetleri.
- **Hakem (LLM-as-judge) — yalnız metin, veri değil:** C akışının ürettiği *sayısal rapor özetleri* (Göktürkçe görsel/etiket içermeyen) için "bu sonuç gerçekten iyileşme mi" ikinci görüşü.
- **Sentetik, Göktürkçe olmayan testler:** guard testleri, servis yük testi metinleri.
- Kota: günlük 25M token, eşzamanlı ≤8 istek; 429'da Retry-After'a uy. Yoğun saat (hafta içi 09–18) ×2 fiyat → toplu işleri akşama koy.
- Ücretsiz dış API'ler (ör. HF Inference ücretsiz katman, diğer ücretsiz LLM uçları): aynı rol, aynı sınır. Hangi servisi kullanacağını
  ve ücretsiz katman koşullarını (veri saklama/eğitime kullanma maddesi) önce `scratch/dis_api_secimi.md`'ye yaz, Han onaylamadan çağırma.
  Sağlayıcı girdiyi eğitimde kullanıyorsa 🟡 kod bile gönderilmez.

## 5. Orkestrasyon kuralları

- Başlangıçta: A, B, D'yi paralel başlat; C iskeletini kur. E, A bitince; F en son.
- Alt ajanlara verilen her görev: hedef + girdi yolları + çıktı yolu + kabul ölçütü + §1 tablosu (kopyala, kısaltma).
- Hiçbir alt ajan `gokturk_labels_v1_locked.json`'u, `data/holdout`'u, `public` repodaki production dosyalarını değiştiremez.
- Silme yok: eski model/veri `_arsiv/` altına taşınır.
- Uzun eğitim arka planda; ilerleme `scratch/A/egitim.log`.
- Çakışma/şüphe → dur, Han'a sor. "Belirsizlik = HAYIR" ilkesi veri gönderiminde mutlak.

## 6. Oturum sonu

`STATUS.md` (3 satır: Durum / Sıradaki / Engel) güncellenir. Ayrıca `scratch/ORKESTRASYON_RAPORU.md`:
akış başı durum, sayılar (doğruluk, holdout boyutu), EVREN/dış API çağrı sayısı + audit özetinden kontrol (Göktürkçe içerik çıkışı = 0 olmalı).
