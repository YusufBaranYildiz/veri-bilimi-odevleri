# 07 · Görüntü Sınıflandırma ve Havalimanı Yolcu Kümeleme

[Ödev kataloğuna dön](../README.md)

Bu ödevde iki farklı veri türüyle çalıştım. İlk notebook görüntü verisinde evrişimli sinir ağı kurarken ikinci notebook havalimanı yolcu trafiğini klasik kümeleme yöntemleriyle inceliyor.

## Çalışmalar

### CIFAR-10 görüntü sınıflandırması

[CIFAR_10 Classification.ipynb](CIFAR_10%20Classification.ipynb) içinde görüntüler normalize ediliyor, etiketler one-hot biçimine dönüştürülüyor ve on sınıflı bir CNN eğitiliyor. Modelin test doğruluğu `%77,8`.

Sınıf bazlı sonuçlar nesne grupları arasındaki zorluk farkını açıkça gösteriyor. `automobile` sınıfında F1 skoru `0,89`, `ship` sınıfında `0,86`, `horse` sınıfında `0,83` seviyesinde. Buna karşılık `cat` sınıfı `0,59`, `bird` sınıfı `0,68` ve `dog` sınıfı `0,71` F1 skorlarıyla modelin daha çok zorlandığı gruplar arasında.

### San Francisco Havalimanı yolcu kümeleri

[San Francisco Airport - Clustering.ipynb](San%20Francisco%20Airport%20-%20Clustering.ipynb) çalışmasında yolcu trafiği kayıtları temizlenip ölçeklendiriliyor. KMeans, DBSCAN ve Agglomerative Clustering yöntemleri karşılaştırılıyor. KMeans için yaklaşık `0,670`, Agglomerative için `0,700`, DBSCAN için `0,505` silhouette skoru elde ediliyor.

KMeans çözümünde üç küme oluşuyor. Kayıtların yaklaşık `%87`si tek bir düşük trafikli kümede toplanıyor. Bu kümenin ortalama yolcu sayısı `11.577`, medyanı ise `7.865`. Ortalamanın medyandan belirgin biçimde yüksek olması güçlü sağa çarpık bir dağılımı gösteriyor. Küçük ama çok yüksek yolcu hacimli diğer iki küme, verinin yoğun kuyruk kısmını oluşturuyor.

![SFO yolcu trafiği kümeleme grafiği](clustering.png)

## Dosyalar

| Dosya | Açıklama |
| --- | --- |
| [CIFAR_10 Classification.ipynb](CIFAR_10%20Classification.ipynb) | CNN eğitimi, test değerlendirmesi ve sınıf bazlı karışıklık analizi |
| [San Francisco Airport - Clustering.ipynb](San%20Francisco%20Airport%20-%20Clustering.ipynb) | Veri temizleme, kümeleme karşılaştırması, silhouette ve elbow analizi |
| [clustering.png](clustering.png) | SFO çalışmasında kullanılan kümeleme grafiği |

## Veri seti

CIFAR-10 görüntüleri çalışma sırasında standart Keras veri yükleyicisiyle indirildiği için ayrıca depoya eklenmedi. Havalimanı çalışması ise `air-traffic-passenger-statistics.csv` dosyasını bekliyor. Bu CSV de depoda bulunmuyor. Notebooku yeniden çalıştırmak için dosyayı ödev klasörüne yerleştirmeniz gerekiyor.

## Çalıştırma

```powershell
python -m pip install tensorflow pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook
```
