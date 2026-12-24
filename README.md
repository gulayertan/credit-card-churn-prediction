# credit-card-churn-prediction

Data Mining semester project - classification + Apriori

**Soru:** Bir kredi kartı müşterisinin bankayı bırakıp bırakmayacağını (churn) tahmin edebilir miyiz, ve bırakan müşterilerde hangi özellikler birlikte görülüyor?

- **Veri seti:** [Credit Card Customers (Kaggle)](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers) → `data/BankChurners.csv`
- **Hedef:** `Attrition_Flag` → `churn` (1 = Attrited Customer, 0 = Existing Customer)

## Klasör yapısı

```
data/                       BankChurners.csv (Kaggle'dan indirilir)
src/prep.py                 Ortak kod: veri yükleme, temizlik, train/test ayrımı, ön işleme
notebooks/
  01_veri_hazirlik.ipynb    Bölüm 1-6  (Gülay)
  02_siniflandirma.ipynb    Bölüm 7-8  (Arkadaş)
  03_apriori.ipynb          Bölüm 9    (Gülay)
project.ipynb               Final: hepsi birleştirilmiş tek notebook (en sonda)
```

## İş bölümü

| Kim | Bölümler |
|---|---|
| Gülay | Repo kurulumu, 1 Problem tanımı, 2 Veri anlama, 3 Temizlik, 4 Leakage, 5 Özellik hazırlama, `src/prep.py`, 9 Apriori (bonus) |
| Arkadaş | 7 Değerlendirme kurulumu (CV, metrikler), 8 Sınıflandırma (Dummy, kNN/Naive Bayes, Karar Ağacı, Random Forest) |
| Birlikte | 6 Hipotezler (modellemeden ÖNCE), 10 Karşılaştırma, birleştirme + slayt |

## Kurulum

```powershell
git clone https://github.com/gulayertan/credit-card-churn-prediction.git
cd credit-card-churn-prediction
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Sonra Kaggle'dan `BankChurners.csv` dosyasını indirip `data/` klasörüne koy (repoda zaten varsa gerek yok).

## Çalışma kuralları

1. Her gün başlamadan: `git checkout main` → `git pull`
2. Kendi dalında çalış: `git checkout -b isim/konu`
3. **Sadece kendi notebook'unu düzenle.** `src/prep.py` değişecekse önce haber ver.
4. Commit → push → GitHub'da Pull Request → diğer kişi bakar → Merge.
5. Test setine (`X_test`, `y_test`) sadece en sonda, final modelde bir kez bakılır.
