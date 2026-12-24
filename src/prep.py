"""Shared data preparation for the credit card churn project.

Every notebook imports from here, so all of us use exactly the same
cleaning steps and the same train/test split.
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "BankChurners.csv"

TARGET = "churn"
RANDOM_STATE = 42  # fixed so every run (and every group member) gets the same split
TEST_SIZE = 0.2

# Columns that must not be used as features (details in Section 4 of 01_data_preparation):
# - CLIENTNUM: a customer ID, carries no information about behaviour
# - Naive_Bayes_Classifier_*: outputs of someone else's model that was trained
#   on the target itself -> pure leakage
ID_COLUMNS = ["CLIENTNUM"]
LEAKAGE_PREFIX = "Naive_Bayes_Classifier"


def load_raw(path=DATA_PATH):
    """Read the CSV exactly as downloaded from Kaggle."""
    return pd.read_csv(path)


def clean(df):
    """Section 3 + 4: create the target, drop ID / leakage columns and duplicates."""
    df = df.copy()

    leakage_cols = [c for c in df.columns if c.startswith(LEAKAGE_PREFIX)]
    df = df.drop(columns=ID_COLUMNS + leakage_cols)

    # Target: 1 = customer left the bank, 0 = customer stayed
    df[TARGET] = (df["Attrition_Flag"] == "Attrited Customer").astype(int)
    df = df.drop(columns=["Attrition_Flag"])

    # The original row index is kept, so X_train.index still points to the
    # matching rows of the raw file (used in the leakage check).
    df = df.drop_duplicates()
    return df


def add_features(df):
    """Section 5: derived features. We will fill this in together."""
    df = df.copy()
    return df


def load_and_split():
    """Load, clean and split. The test set is split off here, at the very start,
    and must only be used once, at the very end (final model).

    Returns X_train, X_test, y_train, y_test.
    """
    df = add_features(clean(load_raw()))
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,  # keep the same churn ratio in train and test
        random_state=RANDOM_STATE,
    )


def make_preprocessor(X):
    """Encoding + scaling. Put this inside a Pipeline so it is fitted on the
    training folds only (never on validation or test data)."""
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
