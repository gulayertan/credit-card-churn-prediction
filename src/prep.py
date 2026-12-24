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
    """Section 5: derived features.

    Every new column is computed from the same row only (no statistics from
    other rows), so it is safe to do this before the train/test split.
    """
    df = df.copy()

    # 1 if the customer carries a revolving balance (uses the card for credit)
    df["Has_Revolving_Bal"] = (df["Total_Revolving_Bal"] > 0).astype(int)

    # 1 if the customer holds at most 2 products at the bank
    df["Few_Products"] = (df["Total_Relationship_Count"] <= 2).astype(int)

    # Inactive AND frequently contacting the bank -> combined warning signal
    df["Inactive_x_Contacts"] = df["Months_Inactive_12_mon"] * df["Contacts_Count_12_mon"]

    # Avg_Open_To_Buy is exactly Credit_Limit - Total_Revolving_Bal (Section 3.4)
    df = df.drop(columns=["Avg_Open_To_Buy"])
    return df


def load_and_split(with_features=True):
    """Load, clean and split. The test set is split off here, at the very start,
    and must only be used once, at the very end (final model).

    with_features=False returns the columns before Section 5 (used in Sections 2-4).
    The split is the same either way.

    Returns X_train, X_test, y_train, y_test.
    """
    df = clean(load_raw())
    if with_features:
        df = add_features(df)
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
        # drop="if_binary": Gender becomes one 0/1 column instead of two
        # sparse_output=False: dense output, needed e.g. by GaussianNB
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), categorical),
    ])
