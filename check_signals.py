import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

train = pd.read_csv("data/train_test.csv")
train["date"] = pd.to_datetime(train["date"])
train["weight"] = train["weight"].abs()
train["rpm"] = train["posted_rate"] / train["distance"]
train["equipment"] = train["equipment"].astype("category")
train["dlat"] = train["delivery_lat"] - train["pickup_lat"]
train["dlon"] = train["delivery_lon"] - train["pickup_lon"]
train["month"] = train["date"].dt.month
train["day"] = train["date"].dt.day
train["dayofweek"] = train["date"].dt.dayofweek
train["dayofyear"] = train["date"].dt.dayofyear

clean_mask = (train["rpm"] >= 0.8) & (train["rpm"] <= 6.0)
tr_df = train[(train["date"] < "2025-09-01") & clean_mask].copy()
va_df = train[(train["date"] >= "2025-09-01") & clean_mask].copy()

base_feats = [
    "distance", "weight", "equipment", "market_index", "quote_signal",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dlat", "dlon",
    "month", "day", "dayofweek", "dayofyear"
]

def eval_feats(feats, name):
    m = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.03, num_leaves=31, random_state=42, verbose=-1)
    m.fit(tr_df[feats], tr_df["rpm"], eval_set=[(va_df[feats], va_df["rpm"])], callbacks=[lgb.early_stopping(50, verbose=False)])
    pred = m.predict(va_df[feats]) * va_df["distance"]
    mae = mean_absolute_error(va_df["posted_rate"], pred)
    rmse = root_mean_squared_error(va_df["posted_rate"], pred)
    print(f"{name:30s} -> MAE: ${mae:6.2f} | RMSE: ${rmse:6.2f}")
    return pred

pred_all = eval_feats(base_feats, "All features")
eval_feats([f for f in base_feats if f != "quote_signal"], "Without quote_signal")
eval_feats([f for f in base_feats if f != "market_index"], "Without market_index")
eval_feats([f for f in base_feats if f not in ["quote_signal", "market_index"]], "Without both signals")

print("\n=== TOP 8 WORST ERRORS (All features) ===")
va_df["pred"] = pred_all
va_df["err"] = (va_df["posted_rate"] - va_df["pred"]).abs()
cols = ["date", "pickup", "delivery", "distance", "equipment", "rpm", "posted_rate", "pred", "err"]
print(va_df.sort_values("err", ascending=False)[cols].head(8).to_string(index=False))

print("\n=== LEXINGTON & FORT WAYNE IN TRAIN? ===")
print("Lexington:", train[train["pickup"] == "Lexington"][["pickup_lat", "pickup_lon"]].head(1).to_dict("records"))
print("Fort Wayne:", train[train["delivery"] == "Fort Wayne"][["delivery_lat", "delivery_lon"]].head(1).to_dict("records"))