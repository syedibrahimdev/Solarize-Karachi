import streamlit as st
import pandas as pd
import numpy as np
import joblib
import calendar
import sys
import os
from datetime import date

sys.path.append(os.path.dirname(__file__))
from src.features import soiling_pipeline

st.set_page_config(page_title="Solarize Karachi", page_icon="☀️", layout="wide")

# ---------------- Theme Toggle ----------------
if "theme" not in st.session_state:
    st.session_state.theme = "light"

with st.sidebar:
    theme_choice = st.toggle("🌙 Dark Mode", value=(st.session_state.theme == "dark"))
    st.session_state.theme = "dark" if theme_choice else "light"

if st.session_state.theme == "dark":
    st.markdown("""
        <style>
        .stApp { background-color: #0e1117; color: #fafafa; }
        section[data-testid="stSidebar"] { background-color: #161a23; }
        .stMetric { background-color: #1c2128; border-radius: 8px; padding: 10px; }
        div[data-testid="stMetricValue"] { color: #fafafa; }
        div[data-testid="stMetricLabel"] { color: #fafafa; }
        .stDataFrame { background-color: #1c2128; }
        h1, h2, h3, h4, p, label, span { color: #fafafa !important; }
        </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
        <style>
        /* Main app background */
        .stApp { background-color: #ffffff; color: #111111; }

        /* Sidebar */
        section[data-testid="stSidebar"] { background-color: #f5f7fa; }
        section[data-testid="stSidebar"] * { color: #111111 !important; }

        /* Headings, text, labels */
        h1, h2, h3, h4, h5, h6, p, span, label, div, li {
            color: #111111 !important;
        }

        /* Metric boxes */
        .stMetric {
            background-color: #f5f7fa;
            border-radius: 8px;
            padding: 10px;
            border: 1px solid #e0e0e0;
        }
        div[data-testid="stMetricValue"] { color: #111111 !important; }
        div[data-testid="stMetricLabel"] { color: #444444 !important; }
        div[data-testid="stMetricDelta"] { color: #111111 !important; }

        /* Input widgets: selectbox, text input, number input */
        .stSelectbox div[data-baseweb="select"] > div,
        .stNumberInput input,
        .stTextInput input {
            background-color: #ffffff !important;
            color: #111111 !important;
            border: 1px solid #cccccc !important;
        }

        /* Dropdown menu items (when opened) */
        ul[data-testid="stSelectboxVirtualDropdown"] li,
        div[data-baseweb="popover"] {
            background-color: #ffffff !important;
            color: #111111 !important;
        }

        /* Sliders */
        .stSlider label { color: #111111 !important; }
        div[data-baseweb="slider"] { color: #111111 !important; }

        /* Radio buttons (sidebar nav) */
        .stRadio label, .stRadio div { color: #111111 !important; }

        /* Toggle */
        .stToggle label { color: #111111 !important; }

        /* DataFrames / Tables */
        .stDataFrame, .stTable {
            background-color: #ffffff !important;
            color: #111111 !important;
        }
        div[data-testid="stDataFrameResizable"] {
            background-color: #ffffff !important;
        }

        /* Success / Info / Error / Warning boxes - keep their colored bg but fix text */
        div[data-testid="stAlert"] p,
        div[data-testid="stAlert"] div {
            color: #111111 !important;
        }

        /* Buttons */
        .stButton button {
            background-color: #f0f2f6 !important;
            color: #111111 !important;
            border: 1px solid #cccccc !important;
        }
        .stButton button[kind="primary"] {
            background-color: #ff8c00 !important;
            color: #ffffff !important;
        }

        /* Charts (line_chart/bar_chart use Vega-Lite, background usually transparent already) */
        .stPlotlyChart, .stVegaLiteChart { background-color: #ffffff !important; }
        </style>
    """, unsafe_allow_html=True)

# ---------------- Load artifacts ----------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("models/final_model.pkl")
    town_map = joblib.load("models/town_map.pkl")
    town_month_median = joblib.load("models/town_month_median.pkl")
    return model, town_map, town_month_median

@st.cache_data
def load_data():
    train = pd.read_csv("data/processed/train_cleaned.csv")
    val   = pd.read_csv("data/processed/val_cleaned.csv")
    test  = pd.read_csv("data/processed/test_cleaned.csv")
    all_data = pd.concat([train, val, test], ignore_index=True)
    all_data['datetime'] = pd.to_datetime(all_data['datetime'])
    all_data['month'] = all_data['datetime'].dt.month
    all_data['year']  = all_data['datetime'].dt.year
    return all_data

model, town_map, town_month_median = load_artifacts()
all_data = load_data()

CONDITIONS_MAP = {
    'Clear': 0,
    'Partially cloudy': 1,
    'Rain, Partially cloudy': 2,
    'Rain, Overcast': 2,
    'Rain': 2,
    'Overcast': 3,
}
SEASON_MAP = {12:0,1:0,2:0, 3:1,4:1,5:1, 6:2,7:2,8:2,9:2, 10:3,11:3}
SEASON_NAMES = {0:"Winter", 1:"Spring", 2:"Monsoon", 3:"Post-Monsoon"}
MONTH_NAMES = list(calendar.month_name)[1:]  # ['January', ..., 'December']

FEATURE_COLS = [
    'tempmax','tempmin','temp','dew','humidity','precip','precipprob',
    'precipcover','windspeedmean','winddir','sealevelpressure','cloudcover',
    'visibility','month','day_of_year','season','is_monsoon',
    'dust_haze_index','efficiency_factor','temp_range','is_rain',
    'town_encoded','conditions_encoded'
]

# ---------------- Sidebar Navigation ----------------
st.sidebar.title("☀️ Solarize Karachi")
page = st.sidebar.radio("Navigate", [
    "🏠 Overview",
    "🔮 Solar Energy Predictor",
    "🏙️ Town Comparison",
    "📅 Seasonal Trends",
    "🧹 Cleaning Schedule"
])

# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================
if page == "🏠 Overview":
    st.title("☀️ Solarize Karachi — Solar Energy Intelligence")
    st.markdown("AI-powered solar energy prediction and operational insights for 14 Karachi towns (2011-2021 data).")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Towns Covered", all_data['name'].nunique())
    col2.metric("Years of Data", f"{all_data['year'].min()}–{all_data['year'].max()}")
    col3.metric("Avg Solar Energy", f"{all_data['solarenergy'].mean():.1f} MJ/m²")
    col4.metric("Total Records", f"{len(all_data):,}")

    st.subheader("What this app does")
    st.markdown("""
    - **Predict** daily solar energy output for any town, date, and weather condition
    - **Compare** solar potential across all 14 Karachi towns
    - **Explore** seasonal patterns to plan installation and maintenance timing
    - **Optimize** panel cleaning schedules based on dust/soiling risk
    """)

    st.subheader("Model Performance")
    metrics = pd.read_csv("models/final_metrics.csv")
    st.dataframe(metrics, use_container_width=True)

# ============================================================
# PAGE 2 — SOLAR ENERGY PREDICTOR
# ============================================================
elif page == "🔮 Solar Energy Predictor":
    st.title("🔮 Solar Energy Predictor")
    st.markdown("Enter weather conditions to predict daily solar energy output (MJ/m²).")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Location & Date**")
        town = st.selectbox("Town", sorted(town_map.keys()))

        month_name = st.selectbox("Month", MONTH_NAMES, index=5)  # default June
        month = MONTH_NAMES.index(month_name) + 1

        days_in_month = calendar.monthrange(2021, month)[1]
        day = st.slider("Day of Month", 1, days_in_month, 15)

        # Compute day_of_year from month + day
        day_of_year = date(2021, month, day).timetuple().tm_yday

    with col2:
        st.markdown("**Temperature**")
        tempmax = st.slider("Max Temp (°C)", 10.0, 50.0, 32.0)
        tempmin = st.slider("Min Temp (°C)", 5.0, 35.0, 22.0)
        temp = st.slider("Avg Temp (°C)", 5.0, 45.0, 27.0)
        dew = st.slider("Dew Point (°C)", -15.0, 30.0, 18.0)

    with col3:
        st.markdown("**Atmosphere**")
        humidity = st.slider("Humidity (%)", 0, 100, 60)
        cloudcover = st.slider("Cloud Cover (%)", 0, 100, 30)
        visibility = st.slider("Visibility (km)", 0.0, 10.2, 8.0)
        winddir = st.slider("Wind Direction (°)", 0, 360, 180)
        windspeedmean = st.slider("Wind Speed Mean (km/h)", 0.0, 40.0, 14.0)
        sealevelpressure = st.slider("Sea Level Pressure (hPa)", 990.0, 1030.0, 1012.0)

    st.markdown("**Precipitation & Conditions**")
    col4, col5, col6, col7 = st.columns(4)
    with col4:
        precip = st.number_input("Precipitation (mm)", 0.0, 150.0, 0.0)
    with col5:
        precipprob = st.slider("Precip Probability (%)", 0, 100, 0)
    with col6:
        precipcover = st.slider("Precip Cover (%)", 0, 100, 0)
    with col7:
        conditions = st.selectbox("Conditions", list(CONDITIONS_MAP.keys()))

    if st.button("🔮 Predict Solar Energy", type="primary", use_container_width=True):
        season = SEASON_MAP[month]
        is_monsoon = 1 if season == 2 else 0
        temp_range = tempmax - tempmin
        is_rain = 1 if "Rain" in conditions else 0
        # Train-split visibility max (models/visibility_max.pkl). Must match the
        # constant used in notebook 03, or dust_haze_index drifts from training.
        VISIBILITY_MAX = 10.2
        dust_haze_index = (visibility / VISIBILITY_MAX) * (1 - humidity / 100)
        efficiency_factor = (1 - cloudcover / 100) * (1 - humidity / 100)
        town_encoded = town_map[town]
        conditions_encoded = CONDITIONS_MAP[conditions]

        input_dict = {
            'tempmax': tempmax, 'tempmin': tempmin, 'temp': temp, 'dew': dew,
            'humidity': humidity, 'precip': precip, 'precipprob': precipprob,
            'precipcover': precipcover, 'windspeedmean': windspeedmean,
            'winddir': winddir, 'sealevelpressure': sealevelpressure,
            'cloudcover': cloudcover, 'visibility': visibility,
            'month': month, 'day_of_year': day_of_year, 'season': season,
            'is_monsoon': is_monsoon, 'dust_haze_index': dust_haze_index,
            'efficiency_factor': efficiency_factor, 'temp_range': temp_range,
            'is_rain': is_rain, 'town_encoded': town_encoded,
            'conditions_encoded': conditions_encoded
        }

        X_input = pd.DataFrame([input_dict])[FEATURE_COLS]
        prediction = model.predict(X_input)[0]

        st.success(f"### Predicted Solar Energy: **{prediction:.2f} MJ/m²**")

        # Context: compare to town's historical average for that month
        town_month_avg = all_data[(all_data['name']==town) & (all_data['month']==month)]['solarenergy'].mean()
        delta = prediction - town_month_avg
        st.metric(
            f"vs {town}'s historical avg for {month_name}",
            f"{town_month_avg:.2f} MJ/m²",
            delta=f"{delta:+.2f} MJ/m²"
        )

# ============================================================
# PAGE 3 — TOWN COMPARISON
# ============================================================
elif page == "🏙️ Town Comparison":
    st.title("🏙️ Town-wise Solar Potential")

    town_stats = all_data.groupby('name')['solarenergy'].agg(['mean','std','min','max']).round(2)
    town_stats = town_stats.sort_values('mean', ascending=False)
    town_stats.columns = ['Mean (MJ/m²)', 'Std Dev', 'Min', 'Max']

    st.dataframe(town_stats, use_container_width=True)
    st.bar_chart(town_stats['Mean (MJ/m²)'])

    st.info("""
    **Insight**: All 14 towns show similar solar potential (within ~0.3 MJ/m² of each other).
    Site selection should prioritize rooftop availability and grid access over location-based 
    solar differences.
    """)

# ============================================================
# PAGE 4 — SEASONAL TRENDS
# ============================================================
elif page == "📅 Seasonal Trends":
    st.title("📅 Seasonal Solar Energy Trends")

    month_labels = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    monthly = all_data.groupby('month')['solarenergy'].mean()
    monthly.index = month_labels

    st.subheader("Monthly Average Solar Energy")
    st.line_chart(monthly)

    col1, col2 = st.columns(2)
    with col1:
        peak_month = monthly.idxmax()
        st.metric("Peak Month", peak_month, f"{monthly.max():.1f} MJ/m²")
    with col2:
        low_month = monthly.idxmin()
        st.metric("Lowest Month", low_month, f"{monthly.min():.1f} MJ/m²")

    st.subheader("Seasonal Summary")
    all_data['season'] = all_data['month'].map(SEASON_MAP)
    seasonal = all_data.groupby('season')['solarenergy'].agg(['mean','std']).round(2)
    seasonal.index = seasonal.index.map(SEASON_NAMES)
    seasonal.columns = ['Mean (MJ/m²)', 'Std Dev']
    st.dataframe(seasonal, use_container_width=True)

    st.subheader("Year-over-Year Trend")
    yearly = all_data.groupby('year')['solarenergy'].mean()
    st.line_chart(yearly)
    st.caption("Flat trend = solar resource is stable, no long-term degradation in availability.")

# ============================================================
# PAGE 5 — CLEANING SCHEDULE
# ============================================================
elif page == "🧹 Cleaning Schedule":
    st.title("🧹 Soiling & Cleaning Schedule Optimization")
    st.markdown("Data-driven panel cleaning recommendations based on dust/moisture accumulation risk.")

    with st.spinner("Computing soiling risk..."):
        soiled = soiling_pipeline(all_data.copy())

    month_labels = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    monthly_risk = soiled.groupby('month')['soiling_risk_score'].mean()
    monthly_risk.index = month_labels

    st.subheader("Monthly Soiling Risk Score (0-3)")
    st.bar_chart(monthly_risk)

    high_risk_months = monthly_risk.nlargest(3).index.tolist()
    low_risk_months = monthly_risk.nsmallest(3).index.tolist()

    col1, col2 = st.columns(2)
    with col1:
        st.error(f"**High Risk Months**: {', '.join(high_risk_months)}\n\nIncrease cleaning frequency.")
    with col2:
        st.success(f"**Low Risk Months**: {', '.join(low_risk_months)}\n\nNatural rain-cleaning, reduce frequency.")

    st.subheader("Recommended Cleaning Frequency per Town")
    town_events = soiled.groupby('name').apply(
        lambda g: (g.sort_values('datetime')['needs_cleaning']
                   .ne(g.sort_values('datetime')['needs_cleaning'].shift())
                   .cumsum()[g.sort_values('datetime')['needs_cleaning']]
                   .nunique())
    )
    years = (soiled['datetime'].max() - soiled['datetime'].min()).days / 365.25
    events_per_year = (town_events / years).round(1).sort_values(ascending=False)

    schedule_df = pd.DataFrame({
        'Recommended Cleanings/Year': events_per_year,
        'Industry Default': 12
    })
    st.dataframe(schedule_df, use_container_width=True)
    st.bar_chart(schedule_df)

    st.info(f"""
    **Overall**: ~{events_per_year.mean():.0f} cleanings/year recommended vs industry default of 12/year.
    This isn't "clean more" — it's "clean more during pre-monsoon dry/windy months ({', '.join(high_risk_months)}), 
    less during monsoon/winter when rain naturally cleans panels."
    """)