import pandas as pd
import numpy as np

pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 140)

train = pd.read_csv("data/train_test.csv")
val = pd.read_csv("data/validation.csv")
dec = pd.read_csv("data/december_chart_inputs.csv")

train["date"] = pd.to_datetime(train["date"])
val["date"] = pd.to_datetime(val["date"])

print("=== 1. MIN / MAX / QUANTILES (TRAIN) ===")
num_cols = ["distance", "weight", "market_index", "quote_signal", "posted_rate"]
print(train[num_cols].describe(percentiles=[0.001, 0.01, 0.5, 0.99, 0.999]).T[["min", "0.1%", "1%", "50%", "99%", "99.9%", "max"]])

print("\n=== 2. RATE PER MILE (posted_rate / distance) ===")
rpm = train["posted_rate"] / train["distance"]
print(rpm.describe(percentiles=[0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]))
print("Rate <= 0:", (train["posted_rate"] <= 0).sum(), "| Distance <= 0:", (train["distance"] <= 0).sum())
print("RPM > 10 count:", (rpm > 10).sum(), "| RPM < 0.5 count:", (rpm < 0.5).sum())

print("\n=== 3. UNSEEN CITIES IN VAL ===")
unseen_p = sorted(set(val["pickup"]) - set(train["pickup"]))
unseen_d = sorted(set(val["delivery"]) - set(train["delivery"]))
print("Unseen pickups:", unseen_p)
print("Unseen deliveries:", unseen_d)

print("\n=== 4. EQUIPMENT VALUES ===")
print("Train:", train["equipment"].value_counts(dropna=False).to_dict())
print("Val:  ", val["equipment"].value_counts(dropna=False).to_dict())

print("\n=== 5. CORRELATIONS WITH posted_rate & rpm ===")
train["rpm"] = rpm
print(train[["distance", "weight", "market_index", "quote_signal", "posted_rate", "rpm"]].corr()[["posted_rate", "rpm"]])

print("\n=== 6. MONTHLY TREND (TRAIN) ===")
train["month"] = train["date"].dt.to_period("M")
print(train.groupby("month")[["posted_rate", "rpm", "market_index", "quote_signal"]].mean().round(3))

print("\n=== 7. MONTHLY TREND (VAL) ===")
val["month"] = val["date"].dt.to_period("M")
print(val.groupby("month")[["distance", "weight", "market_index", "quote_signal"]].mean().round(3))

print("\n=== 8. IS market_index CONSTANT PER DAY? ===")
daily_mi_std = train.groupby("date")["market_index"].std().mean()
print(f"Mean within-day std of market_index: {daily_mi_std:.6f}")

print("\n=== 9. DECEMBER INPUTS HEAD ===")
print(dec.head(3))