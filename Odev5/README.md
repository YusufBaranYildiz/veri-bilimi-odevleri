# 05 · Kredi Geri Ödeme Riski Tahmini

[Ödev kataloğuna dön](../README.md)

Bu çalışmada müşterilerin kredi geri ödeme riskini tahmin eden bir sınıflandırma modeli geliştirdim. Veri setinin büyüklüğü nedeniyle açıklayıcı analiz, eksik değer işleme, kategorik kodlama ve model karşılaştırması notebookun ana bölümlerini oluşturuyor.

## Öne çıkan sonuçlar

- `RandomForestClassifier` yaklaşık `%84,6` doğrulukla test edilen modeller arasında ilk sırada. Gradient Boosting `%76,3`, Decision Tree `%76,2` ve Logistic Regression `%73,2` seviyesinde kalıyor.
- Modelin en çok kullandığı beş değişken `Credit Score`, `Current Loan Amount`, `Credit Usage`, `Monthly Debt` ve `Maximum Open Credit` olarak öne çıkıyor.
- Notebook, kredi tutarı ve borç göstergelerinin geri ödeme riski üzerindeki etkisini hem sayısal özetlerle hem de model yorumlarıyla birlikte ele alıyor.

## Dosyalar

| Dosya | Açıklama |
| --- | --- |
| [Loan Prediction.ipynb](Loan%20Prediction.ipynb) | Keşifsel analiz, veri ön işleme, model eğitimi ve öznitelik önemi karşılaştırması |

## Veri seti

Notebook `LoansTrainingSet.csv` dosyasını bekliyor. Yaklaşık 46 MB büyüklüğündeki veri seti ve orijinal ödevle gelen veri sözlüğü depoya eklenmedi. Notebooku yeniden çalıştırmak için `LoansTrainingSet.csv` dosyasını bu klasöre yerleştirin. Kayıtlı hücre çıktıları GitHub üzerinden veri indirmeden de incelenebilir.

## Çalıştırma

```powershell
python -m pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook
```
