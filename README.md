# Credit Card Customer Churn Prediction

Semester project for the Data Mining course: predicting which credit card customers will leave the bank, using classification models and association rule mining (Apriori).

## Team

- **Gülay Ertan**
- **Pelin Su Üstün**

## Research Question

Can we predict whether a credit card customer will leave the bank (churn) from their demographic profile and account activity, and which combinations of attributes occur together among customers who leave?

## Dataset

- **Source:** [Credit Card Customers — Kaggle](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers)
- **File:** `data/BankChurners.csv` (10,127 customers, 23 columns)
- **Target:** `Attrition_Flag`, encoded as `churn` (1 = Attrited Customer, 0 = Existing Customer)

## Methodology

1. Problem definition
2. Data understanding
3. Data cleaning
4. Leakage check
5. Feature preparation
6. Hypotheses
7. Evaluation setup (stratified train/test split, cross-validation; accuracy, F1, ROC AUC)
8. Classification: Baseline (`DummyClassifier`), kNN / Naive Bayes, Decision Tree, Ensemble (Random Forest)
9. Association rules: Apriori
10. Comparison of methods and evaluation of hypotheses

## Repository Structure

```
credit-card-churn-prediction/
├── data/
│   └── BankChurners.csv
├── src/
│   └── prep.py                    # Shared loading, cleaning, train/test split and preprocessing
├── notebooks/
│   ├── 01_data_preparation.ipynb  # Sections 1–6
│   ├── 02_classification.ipynb    # Sections 7–8
│   └── 03_apriori.ipynb           # Section 9
├── project.ipynb                  # Final merged notebook (submission)
└── requirements.txt
```

## Contributions

| Member | Responsibilities |
|---|---|
| Gülay Ertan | Repository setup, shared preprocessing module (`src/prep.py`), problem definition, data understanding, data cleaning, leakage check, feature preparation, Apriori analysis |
| Pelin Su Üstün | Evaluation setup, classification models, model comparison, error analysis |
| Joint | Hypotheses, comparison of methods, final notebook and presentation |

## Getting Started

```powershell
git clone https://github.com/gulayertan/credit-card-churn-prediction.git
cd credit-card-churn-prediction
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook
```

## Contribution Workflow

1. Update `main` before starting: `git checkout main` and `git pull`
2. Create a feature branch: `git checkout -b <name>/<topic>`
3. Edit only the notebook you are responsible for; discuss changes to `src/prep.py` beforehand.
4. Commit, push, and open a Pull Request; the other member reviews before merging.
5. The test set is evaluated only once, with the final model.
