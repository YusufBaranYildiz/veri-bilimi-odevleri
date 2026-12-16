# Veri Bilimi Bootcamp Ödevleri

Veri Bilimi Bootcamp programındaki sekiz ödevi tek bir katalogda topladım. Depo, Pandas ile veri hazırlama alıştırmalarından veri görselleştirmeye, klasik makine öğrenmesinden derin öğrenmeye ve etkileşimli Streamlit uygulamalarına uzanan çalışmaları içeriyor.

Her ödevin kendi README dosyası, notebookları ve yayımlanabilir kaynak dosyaları bulunuyor. Notebook çıktıları GitHub üzerinde doğrudan incelenebilir.

## Ödev kataloğu

| Ödev | Odak | Öne çıkanlar | Kaynaklar |
| --- | --- | --- | --- |
| [01 · Pandas ile Veri Analizi](Odev1/README.md) | Veri okuma ve manipülasyon | Dilimleme, filtreleme, birleştirme, `groupby` ve dışa aktarma | [Notebook](Odev1/Data%20Analysis%20with%20Pandas/Data%20Analysis%20with%20Pandas.ipynb) |
| [02 · Veri Görselleştirme](Odev2/README.md) | Matplotlib ve keşifsel analiz | Farklı grafik türleri ve Iris verisinde kural tabanlı sınıflandırma | [Notebooklar](Odev2/README.md) |
| [03 · Regresyon ve Kümeleme](Odev3/README.md) | Klasik makine öğrenmesi | Laptop fiyatı, askeri güç kümeleri ve Titanic hayatta kalma tahmini | [Notebooklar](Odev3/README.md) |
| [04 · Derin Öğrenme](Odev4/README.md) | ANN ve karşılaştırmalı modelleme | Beton dayanımı regresyonu, sınıflandırma ve Titanic overfitting analizi | [Notebooklar](Odev4/README.md) |
| [05 · Kredi Riski Tahmini](Odev5/README.md) | İkili sınıflandırma | Eksik değer yönetimi, öznitelik önemi ve model karşılaştırması | [Notebook](Odev5/Loan%20Prediction.ipynb) |
| [06 · Segmentasyon ve Reklam Analizi](Odev6/README.md) | RFM, kümeleme ve regresyon | Müşteri segmentleri, KMeans ve reklam kanalı katkıları | [Notebooklar](Odev6/README.md) |
| [07 · Görüntü ve Yolcu Analizi](Odev7/README.md) | CNN ve kümeleme | CIFAR-10 sınıflandırması ve SFO yolcu trafiği segmentleri | [Notebooklar](Odev7/README.md) |
| [08 · Uygulamalı Derin Öğrenme ve Streamlit](Odev8/README.md) | Modeller ve etkileşimli arayüzler | Moda Butiği, Malaria CNN ve Salgın Erken Uyarı Paneli | [Uygulamalar ve notebooklar](Odev8/README.md) |

## Öne çıkan Streamlit uygulamaları

Üç uygulama da kendi alanına uygun bir arayüz dili kullanıyor. Ayrıntılı kurulum adımları, ortam değişkenleri ve notebook açıklamaları [Odev8 README](Odev8/README.md) dosyasında yer alıyor.

### Moda Butiği

ResNet50 ile çıkarılan görsel özellikler üzerinden benzer ürünleri bulan ve seçilen parçaya uygun kombin önerileri hazırlayan butik temalı öneri uygulaması.

![Moda Butiği arayüzünden bir görünüm](Odev8/screenshots/fashion-home.jpg)

### Sıtma Hücre Sınıflandırma Laboratuvarı

Mikroskop görüntüsünü `Parasitized` ve `Uninfected` sınıfları için değerlendiren, laboratuvar raporu düzeninde tasarlanmış tahmin arayüzü.

![Sıtma hücre sınıflandırma laboratuvarı](Odev8/screenshots/malaria-home.jpg)

### Salgın Erken Uyarı Paneli

Bölgesel vaka serilerinde hareketli ortalamayı, z-skorunu ve haftalık değişimi birlikte izleyen çalışma masası.

![Salgın erken uyarı paneli](Odev8/screenshots/outbreak-dashboard.jpg)

## Veri setleri ve model dosyaları

Depoyu hafif tutmak için veri setleri, eğitilmiş model ağırlıkları, pickle ve `npy` dosyaları, SQLite veritabanları, önbellekler ve sanal ortamlar bu depoya dahil edilmedi. Her ödevin README dosyası notebookun beklediği dosya adlarını ve mümkün olan kaynakları belirtiyor. Streamlit uygulamalarının veri ve model bağlantıları da [Odev8 README](Odev8/README.md) içinde anlatılıyor.

Uygulama sahnelerinde kullanılan fotoğrafların kaynak ve lisans bilgileri [Görsel Kaynakları ve Lisanslar](Odev8/CREDITS.md) sayfasında listeleniyor.
