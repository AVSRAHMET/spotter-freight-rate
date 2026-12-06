import pandas as pd
import numpy as np

train = pd.read_csv("data/train_test.csv")
val = pd.read_csv("data/validation.csv")

print("=== SHAPE ===")
print("Train:", train.shape, "| Val:", val.shape)

print("\n=== COLUMNS & DTYPES ===")
print(train.dtypes)

print("\n=== MISSING VALUES (Train) ===")
print(train.isna().sum())
print("\n=== MISSING VALUES (Val) ===")
print(val.isna().sum())

print("\n=== DUPLICATES ===")
print("Train exact duplicates:", train.duplicated().sum())

print("\n=== HEAD (Train) ===")
print(train.head(5))

print("\n=== NUMERIC SUMMARY (Train) ===")
print(train.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).T)

print("\n=== NUMERIC SUMMARY (Val) ===")
print(val.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).T)

for col in train.columns:
    if "date" in col.lower():
        t_dates = pd.to_datetime(train[col], errors="coerce")
        v_dates = pd.to_datetime(val[col], errors="coerce")
        print(f"\n=== DATE RANGE ({col}) ===")
        print(f"Train: {t_dates.min()} -> {t_dates.max()} (invalid: {t_dates.isna().sum()})")
        print(f"Val:   {v_dates.min()} -> {v_dates.max()} (invalid: {v_dates.isna().sum()})")

print("\n=== CATEGORICAL CARDINALITY & OVERLAP ===")
cat_cols = train.select_dtypes(include=["object", "category"]).columns
for c in cat_cols:
    if c in val.columns and "id" not in c.lower() and "date" not in c.lower():
        t_set = set(train[c].dropna().unique())
        v_set = set(val[c].dropna().unique())
        unseen = len(v_set - t_set)
        print(f"{c}: train={len(t_set)}, val={len(v_set)}, unseen_in_val={unseen}")