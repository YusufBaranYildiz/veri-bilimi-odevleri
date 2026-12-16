# 01 · Pandas ile Veri Analizi

[Ödev kataloğuna dön](../README.md)

Bu ödev, farklı biçimlerdeki tablo dosyalarını Pandas ile okuyup birbirine bağlayarak anlamlı bir iş sorusuna yanıt üretmeye odaklanıyor. Amaç, ayrı müşteri ve satın alma kayıtlarını ortak anahtarlar üzerinden birleştirmek ve en yüksek harcamayı yapan müşteriyi bulmak.

## Bu çalışmada uygulananlar

- CSV, `.table` ve sabit genişlikli metin dosyalarını veri çerçevesine dönüştürme
- Satır ve sütun seçimi, dilimleme, koşullu filtreleme ve yeni sütun üretme
- `client_list`, `customer_id_list` ve `purchase_log` tablolarını birleştirme
- `groupby` ile müşteri bazında toplam harcamayı hesaplama
- En yüksek harcamaya sahip müşteriyi bulup sonucu CSV ve pickle olarak dışa aktarma

## Dosyalar

| Dosya | Açıklama |
| --- | --- |
| [Data Analysis with Pandas.ipynb](Data%20Analysis%20with%20Pandas/Data%20Analysis%20with%20Pandas.ipynb) | Veri okuma, dilimleme, filtreleme, birleştirme ve gruplama alıştırmalarının tamamı |

## Veri seti

Notebook içinde `client_list.csv`, `client_list.table`, `client_list.txt`, `client_list_practice.csv`, `customer_id_list.csv` ve `purchase_log.csv` dosyaları kullanılıyor. Küçük alıştırma verileri de dahil olmak üzere veri setleri depoya eklenmedi. Notebooku yeniden çalıştırmak için bu dosyaları aynı adlarla ödev klasörüne koymak yeterli.

## Çalıştırma

```powershell
python -m pip install pandas jupyter
jupyter notebook
```

Ardından notebooku açıp hücreleri sırasıyla çalıştırabilir veya GitHub üzerindeki kayıtlı çıktıları inceleyebilirsiniz.
