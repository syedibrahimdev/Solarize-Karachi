# ☀️ Solarize Karachi — Solar Energy Intelligence Platform

An end-to-end data science project estimating daily solar energy across 14 towns in Karachi, Pakistan, using 11 years of historical weather data (2011–2021). Includes an interactive Streamlit dashboard for predictions, seasonal analysis, and panel cleaning schedule optimization.

---

## 📌 Project Overview

Karachi receives abundant solar radiation year-round, but solar panel output depends heavily on weather conditions, seasonality, and local microclimate factors. This project builds a machine learning pipeline to:

- Estimate daily solar energy (`solarenergy`, MJ/m²) from that day's observed weather (an estimation model, not a forecast: inputs are same-day observations, not weather forecasts)
- Compare solar potential across 14 Karachi towns
- Identify seasonal patterns to guide installation and maintenance planning
- Suggest panel cleaning timing from a rule-based dust/soiling risk score (vs. the common monthly default)

---

## 🗂️ Project Structure
Solarize-Karachi/

├── data/

│   ├── raw/

│   └── processed/

│       ├── train_cleaned.csv

│       ├── val_cleaned.csv

│       ├── test_cleaned.csv

│       ├── X_train.csv

│       ├── X_val.csv

│       ├── X_test.csv

│       ├── y_train.csv

│       ├── y_val.csv

│       └── y_test.csv

│

├── notebooks/

│   ├── 01_data_preprocessing_and_split.ipynb

│   ├── 02_exploratory_data_analysis.ipynb

│   ├── 03_feature_engineering_and_scaling.ipynb

│   ├── 04_model_training_and_evaluation.ipynb

│   ├── 05_final_insights_and_visualizations.ipynb

│   └── 06_soiling_and_cleaning_schedule.ipynb

│

├── src/

│   ├── __init__.py

│   ├── preprocessing.py

│   ├── features.py

│   └── model_utils.py

│

├── models/

│   ├── final_model.pkl

│   ├── final_metrics.csv

│   ├── scaler.pkl

│   ├── town_map.pkl

│   ├── town_month_median.pkl

│   └── visibility_max.pkl

│

├── reports/

│   ├── figures/

│   ├── town_solar_ranking.csv

│   ├── seasonal_summary.csv

│   ├── cleaning_schedule_recommendation.csv

│   └── soiling_monthly_calendar.csv

│

├── app.py

├── requirements.txt

└── README.md

---

**File descriptions:**

- `data/raw/` — original dataset (not tracked in git)
- `data/processed/` — cleaned train/val/test splits and feature matrices (X/y)
- `notebooks/` — pipeline steps 1–6, run in order
- `src/preprocessing.py` — temporal split and null handling
- `src/features.py` — feature engineering, encoding, soiling pipeline
- `src/model_utils.py` — training and evaluation helpers
- `models/final_model.pkl` — best model selected via comparison (RF/XGBoost/LightGBM)
- `models/final_metrics.csv` — performance summary
- `reports/figures/` — all generated charts
- `app.py` — Streamlit dashboard

---

## 🔄 Pipeline Walkthrough

### Step 1 — Data Preprocessing & Split (`01_data_preprocessing_and_split.ipynb`)
- Strict **temporal split** to prevent data leakage:
  - Train: 2011–2018 (40,908 rows)
  - Validation: 2019–2020 (10,234 rows)
  - Test: 2021 (5,110 rows)
- Town-wise interpolation for missing `sealevelpressure` values (imputation statistics fit on train only)
- Null and duplicate checks, target integrity assertions

### Step 2 — Exploratory Data Analysis (`02_exploratory_data_analysis.ipynb`)
- Performed on **training data only** (no test/val leakage into analysis)
- Town-wise solar energy comparison
- Monthly and seasonal trend analysis
- Correlation analysis — identified `solarradiation` and `uvindex` as leakage features (r ≈ 1.0 and 0.93 with target)
- Cloud cover threshold effects on solar output

### Step 3 — Feature Engineering & Scaling (`03_feature_engineering_and_scaling.ipynb`)
- Dropped leakage/redundant columns (`solarradiation`, `uvindex`, `feelslike*`, redundant wind columns, `stations`, `Year`)
- Datetime features: `month`, `day_of_year`, `season`, `is_monsoon` (Karachi-specific 4-season mapping)
- Custom domain features: `dust_haze_index`, `efficiency_factor`, `temp_range`, `is_rain`
- Categorical encoding: town (ordinal), weather conditions (severity-ordered)
- Zero-`solarenergy` outlier correction using town-month medians (train-derived)
- `dust_haze_index` normalises visibility by the **train** maximum (10.2 km), saved to `models/visibility_max.pkl`
- StandardScaler fit on train only

### Step 4 — Model Training & Comparison (`04_model_training_and_evaluation.ipynb`)
- Baselines first: train mean, month climatology, day-of-year climatology (all fit on train)
- Random Forest and LightGBM tuned with `RandomizedSearchCV` on **year-based expanding folds** (validate on 2016, 2017, 2018; train on all earlier years)
- XGBoost tuned with a small config grid using early stopping on the 2019–2020 validation set
- Selected best model by validation RMSE
- Final evaluation on held-out test set (touched only once)
- Residual analysis, feature importance, and SHAP explanations

### Step 5 — Final Insights & Visualizations (`05_final_insights_and_visualizations.ipynb`)
- Top towns by solar potential
- Monthly/seasonal patterns and year-over-year trend (stability check)
- SHAP-based feature importance for business interpretation
- Business recommendations for installation and maintenance timing

### Step 6 — Soiling & Cleaning Schedule Optimization (`06_soiling_and_cleaning_schedule.ipynb`)
- Computes a **soiling risk score** from `humidity`, `windspeedmean`, and `days_since_rain`
- Flags high-risk periods where dust/moisture accumulation reduces panel efficiency
- Compares data-driven cleaning schedule vs. industry default (monthly)
- Per-town cleaning frequency recommendations with seasonal calendar

---

## 🤖 Model Performance

Test set = 2021 (5,110 rows), never used for training or model selection.

**Baselines (test 2021)**

| Baseline                 | RMSE  | MAE   | R²     |
|--------------------------|-------|-------|--------|
| Train mean               | 4.117 | 3.344 | −0.003 |
| Month climatology        | 2.438 | 1.583 | 0.648  |
| Day-of-year climatology  | 2.369 | 1.538 | 0.668  |

**Models**

| Model        | Val RMSE | Val R² | Test RMSE | Test MAE | Test R² |
|--------------|----------|--------|-----------|----------|---------|
| RandomForest | 1.782    | 0.834  | 1.570     | 1.039    | 0.854   |
| XGBoost      | **1.706**| **0.848** | 1.593  | 1.043    | 0.850   |
| LightGBM     | 1.727    | 0.844  | 1.560     | 1.029    | 0.856   |

**Selected model: XGBoost** (lowest validation RMSE). Its test RMSE of 1.593 MJ/m² is **32.8% lower than the day-of-year climatology baseline** (2.369); MAE 1.04 MJ/m² against a 2021 mean of ~20.3 MJ/m².

On the test year all three models are within 0.03 RMSE of each other, so the ranking between them is noise. The model was chosen on validation and is kept, rather than swapping to whichever scores best on test.

> **Changelog:** earlier versions reported test R² 0.856 / RMSE 1.560. Two fixes changed this: (1) `TimeSeriesSplit` on town-sorted rows was splitting by **town**, not by time, so CV folds shared dates; folds are now by year. (2) `dust_haze_index` normalised each split by its own visibility max (train 10.2 km, val 6.6, test 6.1), so the same visibility mapped to different values in train vs. test; it now uses the train max.

---

## ⚠️ Data Limitations

- **All 14 towns draw on the same weather sources** (`stations` is always some combination of `41780099999`, `OPKC` (Karachi airport) and `remote`). On a given date the 14 towns have on average only ~2.7 distinct `solarenergy` values, and ~31% of rows are exact copies (apart from the town name) of another town's row for the same date. Town-level differences in this data therefore are **not** measured microclimate differences.
- **Estimation, not forecasting.** Inputs are the same day's observed weather (cloud cover, precipitation, conditions). Using this for future planning requires weather forecasts as input, and accuracy will be lower.
- **The cleaning schedule is a heuristic**, a rule-based 0–3 soiling risk score. It has not been validated against measured panel output or soiling-loss data.
- `data/raw/` is not tracked, so notebook 01 cannot be re-run from a fresh clone; notebooks 03–06 run from `data/processed/`.

---

## 🖥️ Streamlit Dashboard

The app provides 5 interactive pages:

1. **🏠 Overview** — project summary and model performance
2. **🔮 Solar Energy Predictor** — input weather conditions to get a solar energy prediction for any town/date
3. **🏙️ Town Comparison** — solar potential ranking across all 14 towns
4. **📅 Seasonal Trends** — monthly, seasonal, and yearly patterns
5. **🧹 Cleaning Schedule** — soiling risk and data-driven cleaning recommendations

Includes a light/dark mode toggle.

---

## 🚀 Setup & Usage

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the pipeline (if data/models not present)
Run notebooks in order:
01 → 02 → 03 → 04 → 05 → 06

Each notebook saves its outputs to `data/processed/`, `models/`, and `reports/`.

### 3. Launch the dashboard
```bash
streamlit run app.py
```
Opens at `http://localhost:8501`.

---

## ☁️ Deployment

Live on **Streamlit Cloud**: [🚀 Live Demo](https://solarize-karachi-nvsconzuup6xodxsergiyf.streamlit.app)

### Deploy your own copy

1. Push this repo to GitHub — confirm `models/*.pkl` files are committed (check `.gitignore` doesn't exclude them)
2. Go to [share.streamlit.io](https://share.streamlit.io) → sign in with GitHub
3. **New app** → select this repo, branch `main`, main file `app.py`
4. No secrets/API keys required — deploy directly
5. First build takes a few minutes while dependencies install

> ⚠️ **Note on dependency versions**: this app loads a pickled scikit-learn/XGBoost model (`models/final_model.pkl`). Training and deployment environments must use matching library versions, or the model may fail to unpickle. `requirements.txt` is pinned to the exact versions used during training to prevent this.

---

## 📊 Dataset

- **Source**: Regional weather and solar data for 14 towns in Karachi (2011–2021)
- **Size**: 56,252 rows × 28 columns (daily granularity)
- **Target variable**: `solarenergy` (MJ/m²)
- **Towns covered**: Baldia Town, Bin Qasim Town, Clifton Cantonment, Defence Housing Authority (DHA), Gadap Town, Gulshan-e-Iqbal Town, Korangi Town, Landhi Town, Malir Cantonment, Malir Town, North Karachi, Orangi Town, Saddar Town, Surjani Town

---

## 🔑 Key Findings

- **No town-level signal in this data**: all 14 towns are within ~0.3 MJ/m² of each other, but that is expected because they share one weather station (see Data Limitations). This dataset cannot say whether location matters within Karachi.
- **Seasonality dominates**: Peak output in May (~26 MJ/m²), lowest in December (~15.6 MJ/m²)
- **No long-term degradation**: Year-over-year trend is flat (2011–2021), indicating a stable solar resource
- **Rule-based soiling risk peaks pre-monsoon** (April–June), suggesting cleaning be concentrated in that window; not validated against measured output

---

## 🛠️ Tech Stack

- **Data processing**: pandas, numpy
- **Modeling**: scikit-learn, XGBoost, LightGBM
- **Explainability**: SHAP
- **Visualization**: matplotlib, seaborn, plotly
- **Dashboard**: Streamlit


---

## 🧪 Tests

```bash
pip install -r requirements-dev.txt
pytest
```
