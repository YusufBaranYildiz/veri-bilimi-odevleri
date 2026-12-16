# 06 · Müşteri Segmentasyonu ve Reklam Harcaması Analizi

[Ödev kataloğuna dön](../README.md)

Bu klasörde iki farklı iş sorusu için veri hazırlama ve modelleme akışı bulunuyor. İlk çalışma müşterileri satın alma davranışlarına göre anlamlı gruplara ayırıyor. İkinci çalışma reklam bütçesinin kanallara dağılımı ile satışlar arasındaki ilişkiyi inceliyor.

## Çalışmalar

### RFM ve KMeans ile müşteri segmentasyonu

[Customer Segmentation - Clustering.ipynb](Customer%20Segmentation%20-%20Clustering.ipynb) çalışmasında ham sipariş kayıtları önce müşteri, ürün ve sipariş tablolarına ayrılıyor, SQLite üzerinde ilişkilendiriliyor ve temizleniyor. Ardından her müşterinin son alışveriş zamanı, sıklığı ve toplam harcaması hesaplanarak RFM özeti oluşturuluyor.

KMeans modeli elbow ve silhouette değerlendirmeleri sonrasında üç segmentte toplanıyor. Notebooktaki yorumlamaya göre bu gruplar `VIP`, `At Risk` ve `Low Spenders` olarak adlandırılıyor. Harcama dağılımı oldukça yoğunlaşmış durumda. En yüksek harcamaya sahip müşterilerin oluşturduğu ilk `%20`lik dilim, toplam gelirin yaklaşık `%63,7`sini karşılıyor.

### Reklam harcamalarından satış tahmini

[MultipleLinearRegression.ipynb](MultipleLinearRegression.ipynb) çalışmasında TV, radyo ve gazete reklam harcamaları kullanılarak satış değeri tahmin ediliyor. Doğrusal regresyonun yanında ağaç tabanlı modeller de aynı test düzeniyle karşılaştırılıyor.

- En yüksek test skoru `R² ≈ 0,988` ile CatBoost modeline ait. Gradient Boosting `0,984`, Random Forest `0,983`, XGBoost `0,972` ve doğrusal regresyon `0,899` seviyesinde.
- Reklam kanallarının satış üzerindeki göreli önemi yaklaşık olarak TV için `%54,8`, radyo için `%41,4` ve gazete için `%3,8`. Bütçe planlamasında TV ve radyonun baskın, gazetenin ise sınırlı etkili olduğu görülüyor.

## Dosyalar

| Dosya | Açıklama |
| --- | --- |
| [Customer Segmentation - Clustering.ipynb](Customer%20Segmentation%20-%20Clustering.ipynb) | Tablo ayrıştırma, SQLite, veri temizleme, RFM, KMeans ve segment gelir analizi |
| [MultipleLinearRegression.ipynb](MultipleLinearRegression.ipynb) | Reklam harcaması özellikleriyle satış regresyonu ve model karşılaştırması |

## Veri seti

| Beklenen dosya | Kullanıldığı çalışma |
| --- | --- |
| `PBL5recommendationdata.csv` | Customer Segmentation - Clustering.ipynb |
| `advertising.csv` | MultipleLinearRegression.ipynb |

SQLite çalışma dosyaları notebook çalıştırıldığında yeniden üretiliyor ve depoya eklenmedi. Veri setlerini bu klasöre koyduktan sonra notebookları sırasıyla çalıştırabilirsiniz.

## Çalıştırma

```powershell
python -m pip install pandas numpy scikit-learn matplotlib seaborn catboost xgboost yellowbrick sqlalchemy jupyter
jupyter notebook
```

Notebook içindeki ek kurulum hücreleri, çalışma sırasında ihtiyaç duyulan ek paketleri hatırlatıyor.
