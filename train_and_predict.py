from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    mean_absolute_percentage_error,
)

DATA_DIR = Path("data")


def haversine_miles(lat1, lon1, lat2, lon2):
    r = 3958.8  # Dünya yarıçapı (mil)
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def engineer_features(
    df: pd.DataFrame,
    weight_medians: dict[str, float],
    mi_fallback: float,
    qs_fallback: float,
) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    # 1. Veri kalitesi temizliği
    out["weight"] = out["weight"].abs()
    out["weight"] = out["weight"].fillna(out["equipment"].map(weight_medians))
    out["market_index"] = out["market_index"].fillna(mi_fallback)
    out["quote_signal"] = out["quote_signal"].fillna(qs_fallback)

    # 2. Coğrafi özellikler (testteki 8 yeni şehir için genelleme sağlar)
    out["dlat"] = out["delivery_lat"] - out["pickup_lat"]
    out["dlon"] = out["delivery_lon"] - out["pickup_lon"]
    out["haversine_dist"] = haversine_miles(
        out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"]
    )
    out["circuity"] = out["distance"] / np.maximum(out["haversine_dist"], 1.0)
    out["log_distance"] = np.log1p(out["distance"])
    out["weight_per_mile"] = out["weight"] / np.maximum(out["distance"], 1.0)

    # 3. Döngüsel ve takvimsel tarih özellikleri (Aralık ekstrapolasyonu için)
    doy = out["date"].dt.dayofyear
    dow = out["date"].dt.dayofweek
    out["dayofweek"] = dow
    out["day"] = out["date"].dt.day
    out["is_weekend"] = (dow >= 5).astype(int)
    out["is_month_end"] = out["date"].dt.is_month_end.astype(int)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    out["equipment"] = out["equipment"].astype("category")
    return out


FEATURES = [
    "distance",
    "log_distance",
    "weight",
    "weight_per_mile",
    "equipment",
    "market_index",
    "quote_signal",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "dlat",
    "dlon",
    "haversine_dist",
    "circuity",
    "dayofweek",
    "day",
    "is_weekend",
    "is_month_end",
    "doy_sin",
    "doy_cos",
    "dow_sin",
    "dow_cos",
]


def fit_blend(X_tr, y_tr, X_va=None, y_va=None, n_est_l1=600, n_est_huber=600):
    params_common = dict(
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        subsample_freq=1,
        min_child_samples=30,
        random_state=42,
        verbose=-1,
    )
    m_l1 = lgb.LGBMRegressor(objective="regression_l1", n_estimators=n_est_l1, **params_common)
    m_huber = lgb.LGBMRegressor(objective="huber", n_estimators=n_est_huber, **params_common)

    if X_va is not None and y_va is not None:
        m_l1.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(60, verbose=False)])
        m_huber.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(60, verbose=False)])
    else:
        m_l1.fit(X_tr, y_tr)
        m_huber.fit(X_tr, y_tr)

    return m_l1, m_huber


def predict_blend(models, X):
    m_l1, m_huber = models
    return 0.5 * m_l1.predict(X) + 0.5 * m_huber.predict(X)


def main():
    train_raw = pd.read_csv(DATA_DIR / "train_test.csv")
    val_raw = pd.read_csv(DATA_DIR / "validation.csv")
    template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
    dec_raw = pd.read_csv(DATA_DIR / "december_chart_inputs.csv")

    # Eğitim verisinden medyan istatistikler
    weight_medians = train_raw.assign(w=train_raw["weight"].abs()).groupby("equipment")["w"].median().to_dict()
    mi_fallback = float(train_raw["market_index"].median())
    qs_fallback = float(train_raw["quote_signal"].median())

    train = engineer_features(train_raw, weight_medians, mi_fallback, qs_fallback)
    val = engineer_features(val_raw, weight_medians, mi_fallback, qs_fallback)

    train["rpm"] = train["posted_rate"] / train["distance"]

    # Eğitimdeki aşırı uç (bozuk) RPM kayıtlarını filtrele (%0.5 - %99.5 arası makul aralık)
    clean_mask = (train["rpm"] >= 1.2) & (train["rpm"] <= 3.8)
    print(f"Filtered outlier rows in train: {(~clean_mask).sum()} / {len(train)}")

    # === 1. ZAMANA DAYALI DOĞRULAMA (Jan-Aug Train -> Sep-Oct Val) ===
    tr_df = train[(train["date"] < "2025-09-01") & clean_mask].copy()
    va_raw_df = train[train["date"] >= "2025-09-01"].copy()
    va_clean_df = va_raw_df[(va_raw_df["rpm"] >= 1.2) & (va_raw_df["rpm"] <= 3.8)].copy()

    val_models = fit_blend(
        tr_df[FEATURES], tr_df["rpm"],
        va_clean_df[FEATURES], va_clean_df["rpm"],
        n_est_l1=1500, n_est_huber=1500,
    )

    best_l1 = val_models[0].best_iteration_
    best_huber = val_models[1].best_iteration_

    for label, subset in [("Sep-Oct Clean Val", va_clean_df), ("Sep-Oct Raw Val (with outliers)", va_raw_df)]:
        preds = np.clip(predict_blend(val_models, subset[FEATURES]) * subset["distance"], 1.0, None)
        mae = mean_absolute_error(subset["posted_rate"], preds)
        rmse = root_mean_squared_error(subset["posted_rate"], preds)
        mape = mean_absolute_percentage_error(subset["posted_rate"], preds) * 100
        print(f"[{label}] MAE: ${mae:.2f} | RMSE: ${rmse:.2f} | MAPE: {mape:.2f}%")

    # === 2. TÜM TEMİZ VERİYLE NİHAİ MODEL EĞİTİMİ (Jan-Oct) ===
    full_train = train[clean_mask].copy()
    final_models = fit_blend(
        full_train[FEATURES],
        full_train["rpm"],
        n_est_l1=int(best_l1 * 1.15),
        n_est_huber=int(best_huber * 1.15),
    )

    # === 3. VALIDATION TAHMİNLERİ (12,000 satır) ===
    val_pred_rate = np.clip(predict_blend(final_models, val[FEATURES]) * val["distance"], 1.0, None)
    val_pred_map = dict(zip(val["load_id"], np.round(val_pred_rate, 2)))

    out_val = template[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].map(val_pred_map)
    out_val.to_csv("validation_predictions.csv", index=False)
    print(f"\nSaved validation_predictions.csv ({len(out_val)} rows, mean=${out_val['predicted_rate'].mean():.2f})")

    # === 4. ARALIK GRAFİĞİ TAHMİNLERİ (31 satır) ===
    dec_df = dec_raw.copy()
    dec_df["date_dt"] = pd.to_datetime(dec_df["date"])

    # Lexington & Fort Wayne koordinatlarını eğitim verisinden çek
    lex = train_raw[train_raw["pickup"] == "Lexington"][["pickup_lat", "pickup_lon"]].iloc[0]
    fw = train_raw[train_raw["delivery"] == "Fort Wayne"][["delivery_lat", "delivery_lon"]].iloc[0]
    dec_df["pickup_lat"] = float(lex["pickup_lat"])
    dec_df["pickup_lon"] = float(lex["pickup_lon"])
    dec_df["delivery_lat"] = float(fw["delivery_lat"])
    dec_df["delivery_lon"] = float(fw["delivery_lon"])

    # Aralık günlerinin piyasa sinyallerini validation.csv günlük medyanlarından eşleştir
    daily_signals = (
        val.groupby("date")[["market_index", "quote_signal"]]
        .median()
        .reset_index()
        .rename(columns={"date": "date_dt"})
    )
    dec_df = dec_df.merge(daily_signals, on="date_dt", how="left")
    dec_feat = engineer_features(dec_df, weight_medians, mi_fallback, qs_fallback)

    dec_pred_rate = np.clip(predict_blend(final_models, dec_feat[FEATURES]) * dec_feat["distance"], 1.0, None)
    dec_out = dec_raw.copy()
    dec_out["predicted_rate"] = np.round(dec_pred_rate, 2)
    dec_out.to_csv(DATA_DIR / "december_chart_inputs.csv", index=False)
    print(
        f"Updated data/december_chart_inputs.csv "
        f"(min=${dec_out['predicted_rate'].min():.2f}, max=${dec_out['predicted_rate'].max():.2f})"
    )


if __name__ == "__main__":
    main()