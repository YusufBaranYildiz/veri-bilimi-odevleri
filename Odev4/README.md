# 04 · Derin Öğrenme ile Regresyon ve Sınıflandırma

[Ödev kataloğuna dön](../README.md)

Bu ödevde derin öğrenme modellerini tablo verisi üzerinde klasik makine öğrenmesi yöntemleriyle karşılaştırdım. Beton basınç dayanımı çalışması hem regresyon hem çok sınıflı sınıflandırma içeriyor. Titanic çalışması ise küçük veri setlerinde aşırı öğrenmeyi okumaya ve kontrol etmeye odaklanıyor.

## Çalışmalar

### Beton basınç dayanımı

[ANN - DEEP Learning - Concrete Compressive Strength - Regression & Classification.ipynb](ANN%20-%20%20DEEP%20Learning%20-%20Concrete%20Compressive%20Strength%20-%20Regression%20%20%26%20Classification.ipynb) çalışmasında `Cement`, `Slag`, `FlyAsh`, `Water`, `Plasticizer`, `CoarseAgg`, `FineAgg` ve `Age` özellikleri kullanılarak `Strength` değeri tahmin ediliyor.

- Regresyonda CatBoost yaklaşık `R² = 0,937`, XGBoost `R² = 0,923` sonucunu veriyor. Keras tabanlı yapay sinir ağı aynı karşılaştırmada daha güçlü sonuç veren ağaç modellerinin gerisinde kalıyor.
- Sınıflandırma bölümünde en iyi klasik model `GradientBoostingClassifier` ve doğruluk değeri yaklaşık `%88,3`. Bu sonuç, küçük ve dengesiz tablo verilerinde ağaç tabanlı yöntemlerin neden hala güçlü bir başlangıç noktası olduğunu gösteriyor.

### Titanic ile derin öğrenme ve overfitting

[DL-Titanic.ipynb](DL-Titanic.ipynb) çalışmasında yoğun katmanlar, dropout ve erken durdurma içeren bir sinir ağı kuruluyor. Eğitim doğruluğu `%92-93` seviyesine yaklaşırken doğrulama doğruluğu `%84-88` bandında kalıyor. Eğitim ve doğrulama kayıplarının ayrışması aşırı öğrenmeyi görünür kılıyor, `EarlyStopping` ise en iyi doğrulama ağırlıklarını geri yüklüyor.

## Dosyalar

| Dosya | Açıklama |
| --- | --- |
| [Beton dayanımı notebooku](ANN%20-%20%20DEEP%20Learning%20-%20Concrete%20Compressive%20Strength%20-%20Regression%20%20%26%20Classification.ipynb) | Özellik mühendisliği, klasik modeller, Keras ANN, regresyon ve sınıflandırma |
| [DL-Titanic.ipynb](DL-Titanic.ipynb) | Titanic için sinir ağı, dropout, early stopping ve öğrenme eğrileri |

## Veri seti

| Beklenen dosya | Açıklama |
| --- | --- |
| `Concrete_Data.xls` | Beton özellikleri ve basınç dayanımı |
| `ttrain.csv`, `ttest.csv` | Titanic eğitim ve test ayrımı |

Titanic çalışması Kaggle Titanic yarışmasındaki standart `train.csv` ve `test.csv` dosyalarının `ttrain.csv` ve `ttest.csv` adlarıyla kullanıldığı düzene sahip. Tüm veri dosyaları depoya eklenmedi. Notebookları yeniden çalıştırmak için ilgili dosyaları bu klasöre koymak gerekiyor.

## Çalıştırma

```powershell
python -m pip install pandas numpy scikit-learn xgboost catboost tensorflow xlrd matplotlib seaborn jupyter
jupyter notebook
```
