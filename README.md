# credit-card-churn-prediction

Data Mining semester project - classification + Apriori

**Question:** Can we predict whether a credit card customer will leave the bank (churn), and which attributes occur together among customers who leave?

- **Dataset:** [Credit Card Customers (Kaggle)](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers) → `data/BankChurners.csv`
- **Target:** `Attrition_Flag` → `churn` (1 = Attrited Customer, 0 = Existing Customer)

## Project structure

```
data/                         BankChurners.csv
src/prep.py                   Shared code: loading, cleaning, train/test split, preprocessing
notebooks/
  01_data_preparation.ipynb   Sections 1-6  (Gülay)
  02_classification.ipynb     Sections 7-8  (Teammate)
  03_apriori.ipynb            Section 9     (Gülay)
project.ipynb                 Final: all parts merged into one notebook (at the end)
```

## Task split

| Who | Sections |
|---|---|
| Gülay | Repo setup, 1 Problem definition, 2 Data understanding, 3 Data cleaning, 4 Leakage check, 5 Feature preparation, `src/prep.py`, 9 Apriori (bonus) |
| Teammate | 7 Evaluation setup (CV, metrics), 8 Classification (Dummy, kNN/Naive Bayes, Decision Tree, Random Forest) |
| Together | 6 Hypotheses (BEFORE modelling), 10 Comparison, merging + slides |

## Setup

```powershell
git clone https://github.com/gulayertan/credit-card-churn-prediction.git
cd credit-card-churn-prediction
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Working rules

1. Before you start each day: `git checkout main` → `git pull`
2. Work on your own branch: `git checkout -b name/topic`
3. **Only edit your own notebook.** If `src/prep.py` needs a change, tell the other person first.
4. Commit → push → open a Pull Request on GitHub → the other person reviews → Merge.
5. The test set (`X_test`, `y_test`) is used only once, at the very end, for the final model.
6. Commit messages, code and notebook text are written in English.
