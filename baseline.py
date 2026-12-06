import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, mean_absolute_percentage_error

train = pd.read_csv("data/train_test.csv")
val = pd.read_csv("data/validation.csv")

print("Val negative weight count:", (val["weight"] < 0).sum())
print("Train negative weight count:", (train["weight"] < 0).sum())

# 1. Temizlik
def clean_features(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    # Negatif ağırlıkları pozitife çevir (işaret hatası varsayımı)
    df["weight"] = df["weight"].abs()
    # Tarih özellikleri
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek
    df["dayofyear"] = df["date"].dt.dayofyear
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    # Ekipman kategorik
    df["equipment"] = df["equipment"].astype("category")
    # Basit coğrafi farklar
    df["dlat"] = df["delivery_lat"] - df["pickup_lat"]
    df["dlon"] = df["delivery_lon"] - df["pickup_lon"]
    return df

train = clean_features(train)
train["rpm"] = train["posted_rate"] / train["distance"]

# Eğitimdeki aşırı uç RPM değerlerini (muhtemel bozuk kayıtlar) temizle
clean_mask = (train["rpm"] >= 0.8) & (train["rpm"] <= 6.0)
print(f"Outlier rows removed from train: {(~clean_mask).sum()} / {len(train)}")

# 2. Zamana Dayalı Bölme (Jan-Aug Train, Sep-Oct Validation)
tr_df = train[(train["date"] < "2025-09-01") & clean_mask].copy()
va_df = train[train["date"] >= "2025-09-01"].copy()
va_clean = va_df[(va_df["rpm"] >= 0.8) & (va_df["rpm"] <= 6.0)].copy()

features = [
    "distance", "weight", "equipment", "market_index", "quote_signal",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dlat", "dlon",
    "month", "day", "dayofweek", "dayofyear", "is_weekend"
]

# Hedef değişken: posted_rate (direkt) vs rpm * distance
model = lgb.LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.03,
    num_leaves=31,
    random_state=42,
    verbose=-1
)

model.fit(
    tr_df[features], tr_df["rpm"],
    eval_set=[(va_clean[features], va_clean["rpm"])],
    callbacks=[lgb.early_stopping(50, verbose=False)]
)

va_pred_rate = model.predict(va_clean[features]) * va_clean["distance"]
mae = mean_absolute_error(va_clean["posted_rate"], va_pred_rate)
rmse = root_mean_squared_error(va_clean["posted_rate"], va_pred_rate)
mape = mean_absolute_percentage_error(va_clean["posted_rate"], va_pred_rate) * 100

print(f"\n=== BASELINE (Sep-Oct Clean Val) ===")
print(f"Best iteration: {model.best_iteration_}")
print(f"MAE:  ${mae:.2f}")
print(f"RMSE: ${rmse:.2f}")
print(f"MAPE: {mape:.2f}%")

print("\n=== FEATURE IMPORTANCE (Top 10) ===")
imp = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
print(imp.head(10))