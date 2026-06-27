# ☀️ Solarize Karachi — Solar Energy Intelligence Platform

An end-to-end data science project predicting daily solar energy potential across 14 towns in Karachi, Pakistan, using 11 years of historical weather data (2011–2021). Includes an interactive Streamlit dashboard for predictions, seasonal analysis, and panel cleaning schedule optimization.

---

## 📌 Project Overview

Karachi receives abundant solar radiation year-round, but solar panel output depends heavily on weather conditions, seasonality, and local microclimate factors. This project builds a machine learning pipeline to:

- Predict daily solar energy output (`solarenergy`, MJ/m²) for any town and weather condition
- Compare solar potential across 14 Karachi towns
- Identify seasonal patterns to guide installation and maintenance planning
- Optimize panel cleaning schedules based on dust/soiling risk (vs. industry default of monthly cleaning)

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

│   ├── init.py

│   ├── preprocessing.py

│   ├── features.py

│   └── model_utils.py

│

├── models/

│   ├── final_model.pkl

│   ├── final_metrics.csv

│   ├── scaler.pkl

│   ├── town_map.pkl

│   └── town_month_median.pkl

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
- StandardScaler fit on train only

### Step 4 — Model Training & Comparison (`04_model_training_and_evaluation.ipynb`)
- Trained and tuned **Random Forest**, **XGBoost**, and **LightGBM** using `RandomizedSearchCV` with `TimeSeriesSplit`
- Selected best model based on validation RMSE and overfitting gap (val RMSE − train RMSE)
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

| Model        | Val RMSE | Val R² | Test RMSE | Test R² | Overfit Gap |
|--------------|----------|--------|-----------|---------|-------------|
| RandomForest | 1.826    | 0.826  | 1.735     | 0.822   | 1.391       |
| XGBoost      | **1.697**| **0.850** | **1.560** | **0.856** | **0.484** |
| LightGBM     | 1.706    | 0.848  | 1.575     | 0.853   | 0.482       |

**Selected model: XGBoost** — best test set performance with a healthy generalization gap.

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

Live on **Streamlit Cloud**: [🚀 Live Demo](solarize-karachi-nvsconzuup6xodxsergiyf.streamlit.app)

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

- **Town location has minimal impact** on solar potential — all 14 towns are within ~0.3 MJ/m² of each other. Site selection should prioritize rooftop access and grid connectivity over location.
- **Seasonality dominates**: Peak output in May (~26 MJ/m²), lowest in December (~15.6 MJ/m²)
- **No long-term degradation**: Year-over-year trend is flat (2011–2021), indicating a stable solar resource
- **Soiling risk peaks pre-monsoon** (April–June) — cleaning schedules should be front-loaded into this window rather than spread evenly across the year

---

## 🛠️ Tech Stack

- **Data processing**: pandas, numpy
- **Modeling**: scikit-learn, XGBoost, LightGBM
- **Explainability**: SHAP
- **Visualization**: matplotlib, seaborn, plotly
- **Dashboard**: Streamlit

