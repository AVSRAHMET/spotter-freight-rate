# Freight Rate Prediction Challenge (Spotter ML Assessment)

End-to-end machine learning pipeline for predicting US freight load rates (`posted_rate`) on `data/validation.csv` (12,000 loads) and generating the fixed December 2025 forecast curve.

## Approach Summary

- **Data Quality Cleaning:**
  - Corrected negative `weight` values (292 in train, 145 in validation) using absolute values and equipment-level median imputation.
  - Filtered extreme `rate-per-mile (RPM)` outliers (`RPM < 1.2` or `RPM > 3.8`) from training (675 / 48,000 rows).
  - Engineered geographic features (`haversine_dist`, `dlat`, `dlon`, `circuity`) to generalize to the 8 unseen cities in the validation set.
- **Validation Strategy:**
  - Strict **temporal split** matching the test horizon: Train on Jan–Aug 2025, validate on Sep–Oct 2025 (2-month out-of-time window).
  - Clean Sep–Oct Validation Metrics: **MAE: $62.27 | RMSE: $90.16 | MAPE: 2.64%**.
- **Model:**
  - Target modeled as `RPM = posted_rate / distance`, reconstructed as `predicted_rpm * distance`.
  - Equal-weighted ensemble (50/50 blend) of LightGBM regressors trained with `regression_l1` (MAE) and `huber` objectives, using cyclical calendar features (`sin`/`cos` of day-of-year and day-of-week).

## Setup & Run Instructions

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # macOS / Linux:
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   python -m pip install -r requirements.txt
   ```

3. **Train the model and generate predictions:**
   ```bash
   python train_and_predict.py
   ```
   This produces `validation_predictions.csv` and populates `data/december_chart_inputs.csv`.

4. **Validate outputs and generate the December chart:**
   ```bash
   python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
   ```
   Output chart is saved to `scorer_results/candidate_december.png`.