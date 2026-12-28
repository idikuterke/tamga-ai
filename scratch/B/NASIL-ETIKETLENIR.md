# Nasıl etiketlenir

**Başlat:** `C:\Python313\python.exe C:\Users\pc\gokturk_studio\scratch\B\etiketleme\sunucu.py`
(ya da `etiketleme\BASLAT.bat` dosyasına çift tıkla). Tarayıcıda `http://127.0.0.1:8765/` açılır. Durdurmak için siyah pencerede Ctrl+C.

1. Soldan fotoğraf seç. **Boşluk**, sıradaki etiketsiz öneriyi açar (sağdan sola, satır satır).
2. Harfin tuşuna bas: küçük harf = ince, **Shift** = kalın (`b` ince b, `Shift+b` kalın b). Etiket verilince sıradaki kutuya geçer.
3. Söz ayracı (`:` ya da Irk Bitig'deki kırmızı halka) **7**. Harf olmayan leke/çatlak **0**. Aşınmış ya da emin değilsen **9**. Tahmin etme: 9 ölçümü bozmaz, yanlış harf bozar.
4. Kutu yoksa ya da kötüyse: **2** ile çizim kipine geç, sürükleyerek çiz, harfin tuşuna bas. **1** seçime döner; kutuyu sürükle, köşesinden boyutlandır, **Delete** ile sil, **Ctrl+Z** ile geri al.

| Tuş | Harf | Tuş | Harf |
|---|---|---|---|
| a, e | a/e | ı, i | ı/i |
| o, u | o/u | ö, ü | ö/ü |
| b g d y k l n r s t | ince (Shift: kalın) | z m p ç ş | tek biçim |
| q | ok/uk | w | ök/ük |
| x | ık/kı | j | iç/çi |
| v | ld/lt | h | nd/nt |
| f | nc/nç | c | ñ/ny |
| ğ | ŋ/ng | | |

Tekerlek: yakınlaştır. Boş yerde sürükle (ya da sağ tuşla sürükle): kaydır. **3** önerileri gizler, **4** görünümü döndürür, **5** sığdırır, **PageDown/PageUp** fotoğraf değiştirir. Tuşlar sağdaki harf düğmelerinde de yazar.

- Mavi kesik kutular yalnız yer önerisidir, harf tahmini yoktur. Dokunmadığın öneri kullanılmaz; silmen gerekmez.
- Taş fotoğraflarında öneriler gürültülüdür. **3** ile gizleyip kendin çizmek çoğu zaman daha hızlıdır.
- Bir fotoğrafı bitirince: **Etiketsizleri sil** (kalan önerileri siler, Ctrl+Z geri alır), sonra **Bu fotoğraf bitti**. Bitmemiş ya da etiketsiz kutusu kalan fotoğraf, harf bulucu eğitiminde kullanılmaz.
- Kayıt otomatiktir (sağ üstte "Kaydedildi"). Kapatıp açınca kaldığın fotoğraftan sürer. Aynı anda tek sekme kullan.
- Önce az görülen sınıflar ve taş yazıtlar: sağda turuncu "0" olan harfler eksiktir.

**Bitince dışa aktar:** önce `python etiketleme\disa_aktar.py --dene` (özet), sonra `python etiketleme\disa_aktar.py`.

## Model önerisi (isteğe bağlı)
- Üst çubuktaki **Model önerisi** kutusunu açtığında seçili kutu için yerel modelin ilk 3 tahmini sağ panelde görünür (`--model yol.pt` ile değiştirilebilir, `--model yok` ile kapatılır).
- **Tab** tuşu ilk öneriyi, tıklamak istediğin öneriyi uygular. Model **asla otomatik etiket yazmaz**; onay tamamen sendedir.
