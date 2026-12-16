# 02 · Veri Görselleştirme

[Ödev kataloğuna dön](../README.md)

Bu ödevde Matplotlib temellerini bir problem setiyle pekiştirdim ve Iris veriseti üzerinden görsel keşiften kural tabanlı sınıflandırmaya uzanan küçük bir analiz hazırladım. Çalışma, doğru grafik türünü seçmenin yanında grafikten çıkarılan gözlemleri kurallara dönüştürmeyi de gösteriyor.

## Bu çalışmada uygulananlar

- Çubuk grafik, çizgi grafik, dağılım grafiği, histogram ve alt grafikler
- Kosinüs fonksiyonunun Matplotlib ile çizilmesi ve grafik çıktısının kaydedilmesi
- Iris verisinde türlere göre `groupby` özetleri ve ölçüm dağılımlarının karşılaştırılması
- Taç yaprak uzunluğu ve genişliği üzerinden okunabilir `if/elif` sınıflandırma kuralları yazma
- Manuel kuralların doğruluğunu karışıklık matrisiyle değerlendirme

Iris notebookundaki son kural seti, eğitim verisi üzerinde yaklaşık `%97,3` doğruluğa ulaşıyor. Hataların üçü `versicolor`, biri `virginica` sınıfında görülüyor.

## Dosyalar

| Dosya | Açıklama |
| --- | --- |
| [Day 3 Matplotlib Practice.ipynb](Visualization%20Assignment/Day%203%20Matplotlib%20Practice.ipynb) | Temel grafik türleri ve çok panelli görselleştirme alıştırmaları |
| [Iris Assignment.ipynb](Visualization%20Assignment/Iris%20Assignment.ipynb) | Iris verisiyle keşifsel analiz ve manuel sınıflandırma fonksiyonu |
| [cos.png](Visualization%20Assignment/cos.png) | Notebookta üretilen kosinüs eğrisi grafiği |

![Matplotlib kosinüs grafiği](Visualization%20Assignment/cos.png)

## Veri seti

Iris çalışması `iris.csv` dosyasını bekliyor. Klasik Iris veriseti [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris) üzerinden edinilebilir. Veri dosyası depoya dahil edilmedi. Grafiği yeniden üretmek için veri setine ihtiyaç duyulmuyor.

## Çalıştırma

```powershell
python -m pip install pandas matplotlib jupyter
jupyter notebook
```
