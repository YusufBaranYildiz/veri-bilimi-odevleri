# 03 · Regresyon ve Kümeleme Uygulamaları

[Ödev kataloğuna dön](../README.md)

Bu klasörde üç farklı problem üzerinden klasik makine öğrenmesi akışları uyguladım. Laptop fiyatları ve Titanic hayatta kalma durumu için denetimli modeller kurulurken ülkelerin askeri güç göstergeleri denetimsiz öğrenmeyle gruplandı.

## Çalışmalar

### Laptop fiyat tahmini

[LaptopDataSet.ipynb](LaptopDataSet.ipynb) içinde sayısal ve kategorik özellikler işlenip birçok regresyon modeli aynı test düzeniyle karşılaştırılıyor. Notebooktaki sonuç tablosuna göre en yüksek test performansını `R² ≈ 0,838` değeriyle XGBoost alıyor. CatBoost `0,836`, Gradient Boosting `0,831` ve Random Forest `0,821` değerleriyle onu izliyor.

### Askeri güç göstergeleriyle ülke kümeleri

[Military Powers of Countries.ipynb](Military%20Powers%20of%20Countries.ipynb) ülkeleri askeri güç göstergelerine göre dört kümeye ayırıyor. Dağılımın sağa çarpıklığı için logaritmik dönüşüm ve ölçekleme kullanılıyor.

[military_kmeans_fixed.ipynb](military_kmeans_fixed.ipynb), aynı veri üzerindeki düzeltilmiş sürüm. Ülke adının kopyaları özellik matrisinden çıkarılıyor, küme etiketi özelliklere karıştırılmıyor ve küme sayısı silhouette ile WCSS ölçütleri üzerinden yeniden değerlendiriliyor.

### Titanic hayatta kalma tahmini

[Titanic.ipynb](Titanic.ipynb) içinde eksik değerler ve kategorik değişkenler işlenerek sınıflandırma modelleri karşılaştırılıyor. Notebook sonuçlarına göre `GradientBoostingClassifier` yaklaşık `%83,8` doğrulukla en iyi sonucu veriyor. Random Forest `%82,1`, AdaBoost `%81,6` ve Logistic Regression `%80,4` seviyesinde kalıyor.

## Dosyalar

| Dosya | Açıklama |
| --- | --- |
| [LaptopDataSet.ipynb](LaptopDataSet.ipynb) | Laptop fiyatı regresyonu ve model karşılaştırması |
| [Military Powers of Countries.ipynb](Military%20Powers%20of%20Countries.ipynb) | Askeri güç göstergeleriyle ilk KMeans uygulaması |
| [military_kmeans_fixed.ipynb](military_kmeans_fixed.ipynb) | Özellik seçimi ve küme sayısı değerlendirmesi düzeltilmiş KMeans sürümü |
| [Titanic.ipynb](Titanic.ipynb) | Titanic hayatta kalma tahmini ve sınıflandırıcı karşılaştırması |

## Veri seti

Aşağıdaki veri dosyaları boyut ve tekrar kullanım nedeniyle depoya eklenmedi. Notebookları yeniden çalıştırmak için aynı adlarla bu klasöre yerleştirilmeleri gerekiyor.

| Beklenen dosya | Kullanıldığı notebooklar |
| --- | --- |
| `laptop_data.csv` | LaptopDataSet.ipynb |
| `World-military-power.xlsx` | Military Powers of Countries.ipynb, military_kmeans_fixed.ipynb |
| `ttrain.csv`, `ttest.csv` | Titanic.ipynb |

## Çalıştırma

```powershell
python -m pip install pandas numpy scikit-learn xgboost catboost openpyxl matplotlib seaborn jupyter
jupyter notebook
```
