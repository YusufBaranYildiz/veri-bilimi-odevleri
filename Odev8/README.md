# 08 · Uygulamalı Derin Öğrenme ve Streamlit Uygulamaları

[Ödev kataloğuna dön](../README.md)

Bu klasördeki çalışmalar model geliştirme tarafını etkileşimli arayüzlerle birleştiriyor. Moda önerileri, sıtma hücresi sınıflandırması ve salgın sinyallerinin izlenmesi için üç ayrı Streamlit uygulaması hazırladım. Aynı klasörde bu uygulamalara temel oluşturan notebooklar ve bağımsız veri analizi çalışmaları da bulunuyor.

## Streamlit uygulamaları

| Uygulama | Kaynak dosya | İhtiyaç duyduğu dış dosyalar | Başlatma |
| --- | --- | --- | --- |
| Moda Butiği | [app.py](app.py), [fashion_ui.py](fashion_ui.py) | `styles.csv`, ürün görselleri, görsel özellik dosyaları | `streamlit run app.py` |
| Sıtma Hücre Laboratuvarı | [cell_images/app.py](cell_images/app.py) | `malaria_model_TLv2.h5` | `streamlit run cell_images/app.py` |
| Salgın Erken Uyarı Paneli | [app1.py](app1.py) | Yok. Sentetik demo verisiyle açılır | `streamlit run app1.py` |

### Kurulum

Komutları `Odev8` klasöründen çalıştırın.

```powershell
cd Odev8
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Moda Butiği

[app.py](app.py) ve [fashion_ui.py](fashion_ui.py), bir giyim mağazasında ürün seçiyormuş gibi gezilebilen bir öneri vitrini oluşturuyor. Yüklenen parçanın görsel özellikleri ResNet50 ile çıkarılıyor. `NearestNeighbors` modeli bu vektörü önceden hesaplanmış ürün görsellerine yakınlığına göre arıyor. Arayüz daha sonra benzer parçaları ve ürün kategorisine göre hazırlanan kombin önerilerini gösteriyor.

![Moda Butiği arayüzü](screenshots/fashion-home.jpg)

**Gereken veri**

Kaggle üzerindeki [Fashion Product Images Small](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) veri setini indirip `fashion` klasörüne yerleştirin. Varsayılan yapı şöyle olmalı.

```text
Odev8/fashion/
├── styles.csv
└── images/
    ├── 10000.jpg
    ├── 10001.jpg
    └── ...
```

`Images_features.pkl` ve `filenames.pkl` dosyaları depoya eklenmedi. Uygulama ilk açılışta bu iki dosyayı [YusufBaranYildiz/moda-butigi-model](https://huggingface.co/YusufBaranYildiz/moda-butigi-model) deposundan `huggingface_hub` ile indirir. Kendi dosyalarınızı kullanmak isterseniz aşağıdaki ortam değişkenleriyle yerel yolları gösterebilirsiniz.

| Değişken | Varsayılan değer | Görevi |
| --- | --- | --- |
| `FASHION_DIR` | `fashion` | `styles.csv` ve görsellerin kök klasörü |
| `STYLES_CSV` | `FASHION_DIR/styles.csv` | Ürün meta verisi dosyası |
| `IMG_DIR` | `FASHION_DIR/images` | Ürün fotoğraflarının klasörü |
| `FASHION_MODEL_REPO` | `YusufBaranYildiz/moda-butigi-model` | Özellik dosyalarının indirileceği Hugging Face deposu |
| `FEATURES_PK` | Model deposundaki `Images_features.pkl` | Önceden hesaplanmış görsel özellikler |
| `FILENAMES_PK` | Model deposundaki `filenames.pkl` | Özellik vektörlerine karşılık gelen dosya adları |

```powershell
streamlit run app.py
```

### Sıtma Hücre Sınıflandırma Laboratuvarı

[cell_images/app.py](cell_images/app.py), kan yayması mikroskop görüntülerini `Parasitized` ve `Uninfected` sınıfları için değerlendiren bir laboratuvar raporu sunuyor. Görüntü `128 × 128` boyutuna getirilip normalize ediliyor, ardından model olasılıkları sınıf bazında çubuklarla gösteriliyor.

![Sıtma hücre sınıflandırma laboratuvarı](screenshots/malaria-home.jpg)

**Gereken model**

Eğitilmiş model ağırlıkları depoya eklenmedi. Aşağıdaki yöntemlerden birini seçebilirsiniz.

1. `malaria_model_TLv2.h5` dosyasını `Odev8` veya `Odev8/cell_images` klasörüne koyun.
2. Yerel bir dosya yolu için `MODEL_PATH` ortam değişkenini ayarlayın.
3. Modeli bir Hugging Face deposunda tutuyorsanız `MODEL_REPO` ve gerekirse `MODEL_FILE` değişkenlerini ayarlayın. `MODEL_FILE` varsayılan olarak `malaria_model_TLv2.h5` kullanır.

`MODEL_REPO` boş bırakılırsa uygulama otomatik indirme yapmaz ve uygun model dosyasını yerel klasörlerde arar.

```powershell
$env:MODEL_REPO = "kullanici/malaria-cnn-model"
streamlit run cell_images/app.py
```

Notebookta sıtma veri seti `iarunava/cell-images-for-detecting-malaria` Kaggle kaynağından indiriliyor. VGG16 ve ResNet50 tabanlı transfer öğrenme denemeleri sonrasında tercih edilen model `malaria_model_TLv2.h5` adıyla kaydediliyor. Notebooktaki son eğitim turunda doğruluk eğitim kümesinde yaklaşık `%95`, doğrulama kümesinde `%93` seviyesinde.

### Salgın Erken Uyarı Paneli

[app1.py](app1.py), bölgesel vaka serilerini bir erken uyarı bülteni düzeninde izliyor. Uygulama açıldığında altı bölge ve 365 günlük sentetik demo verisi üretir. Böylece harici veri veya model dosyası olmadan doğrudan çalışabilir.

Panel; hareketli ortalama, baz döneme göre z-skoru, haftalık değişim oranı, bölgesel risk eşikleri, bölge ve tarih filtreleri, kısa vadeli trend tahmini, Plotly grafikleri ve filtrelenmiş veriyi CSV olarak indirme özelliklerini içeriyor.

Kendi verinizi yüklemek için CSV dosyasında şu sütunlar bulunmalı.

| Sütun | Zorunlu mu | Açıklama |
| --- | --- | --- |
| `date` | Evet | ISO tarih biçiminde gözlem tarihi |
| `region` | Evet | Bölge veya il adı |
| `cases` | Evet | Günlük vaka sayısı |
| `population` | Hayır | Nüfus bilgisi |

```powershell
streamlit run app1.py
```

![Salgın erken uyarı paneli](screenshots/outbreak-dashboard.jpg)

## Notebook çalışmaları

| Notebook | Kapsam |
| --- | --- |
| [Fashion_Recommerder_Model (1).ipynb](Fashion_Recommerder_Model%20%281%29.ipynb) | ResNet50 ile ürün görsellerinden özellik çıkarma, dosya adlarını eşleştirme ve benzer ürün komşuluklarını kurma. Notebooktaki yerel Windows veri yolunu kendi Fashion klasörünüze göre değiştirmeniz gerekiyor. |
| [MalariaCNN.ipynb](MalariaCNN.ipynb) | KaggleHub ile sıtma hücresi verisini indirme, VGG16 ve ResNet50 transfer öğrenme denemeleri, sınıflandırma raporu ve model kaydı. |
| [healthcorana.ipynb](healthcorana.ipynb) | `disease.sh` üzerinden ülke ve zaman serisi verisi çekme, Google Trends sinyalleri ve Hugging Face üzerindeki COVID Twitter/Reddit verisiyle hazırlık adımları. |
| [Predict house pricing using advanced regression.ipynb](Predict%20house%20pricing%20using%20advanced%20regression.ipynb) | Konut verisinde özellik mühendisliği ve regresyon modelleri karşılaştırması. Notebookta en iyi Gradient Boosting sonucu `R² ≈ 0,925`, RMSE yaklaşık `20 bin dolar`. |
| [Public_Health_Outbreak_Early_Warning_System.ipynb](Public_Health_Outbreak_Early_Warning_System.ipynb) | JHU CSSE vaka verileri, Google Trends, haber metinleri, gecikmeli korelasyon, sınıflandırma, LSTM tahmini ve metin tabanlı durum özeti bileşenleri. Arama sinyalleri Türkiye için vaka artışından yaklaşık 12 gün önce hareketleniyor. |

## Depo dışında tutulan dosyalar

Veri setleri, `malaria_model*.h5` gibi model ağırlıkları, `.pkl` ve `.npy` özellik dosyaları, eğitim çıktıları, geçici klasörler ve sanal ortamlar bu klasöre dahil edilmedi. Kök klasördeki [.gitignore](../.gitignore) dosyası bu tür büyük dosyaların yanlışlıkla eklenmesini engelliyor. Bununla birlikte notebookların hücre çıktıları ve üç uygulamanın ekran görüntüleri depoda bulunuyor.

Arka plan fotoğraflarının kaynakları ve lisansları için [Görsel Kaynakları ve Lisanslar](CREDITS.md) sayfasına bakabilirsiniz.
