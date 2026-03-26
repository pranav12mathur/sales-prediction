"""
app.py — Streamlit dashboard for Sales Prediction.

Run locally:
    streamlit run app.py
"""

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.preprocess import load_data, clean_data, feature_engineering, get_features

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sales Forecast Dashboard",
    page_icon="",
    layout="wide",
)

# ── White & Gold CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: #ffffff;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #fafafa;
        border-right: 2px solid #c9a84c;
    }
    [data-testid="stSidebar"] * {
        color: #1a1a1a !important;
    }
    [data-testid="stSidebar"] .stRadio label {
        font-size: 0.88rem;
        font-weight: 500;
        padding: 4px 0;
        color: #1a1a1a !important;
    }

    .sidebar-brand {
        text-align: center;
        padding: 1.2rem 0 1.5rem 0;
        border-bottom: 1px solid #e8d99a;
        margin-bottom: 1.2rem;
    }
    .sidebar-brand h2 {
        color: #c9a84c !important;
        font-size: 1.1rem !important;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin: 0;
    }
    .sidebar-brand p {
        color: #666666 !important;
        font-size: 0.75rem;
        margin: 4px 0 0 0;
    }

    /* Header */
    .header-bar {
        background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
        padding: 2rem 2.5rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        border-bottom: 3px solid #c9a84c;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    }
    .header-bar h1 {
        color: #ffffff;
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
        letter-spacing: 0.5px;
    }
    .header-bar p {
        color: #c9a84c;
        font-size: 0.9rem;
        margin: 0;
        font-weight: 400;
        letter-spacing: 0.3px;
    }

    /* Section title */
    .section-title {
        color: #1a1a1a;
        font-size: 0.78rem;
        font-weight: 700;
        border-left: 3px solid #c9a84c;
        padding-left: 0.75rem;
        margin: 1.8rem 0 1rem 0;
        letter-spacing: 1.5px;
        text-transform: uppercase;
    }

    /* Metric cards — fix light text */
    [data-testid="metric-container"] {
        background-color: #ffffff;
        border: 1px solid #eeeeee;
        border-top: 3px solid #c9a84c;
        border-radius: 8px;
        padding: 1.2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    [data-testid="metric-container"] label,
    [data-testid="metric-container"] p,
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] {
        color: #444444 !important;
        font-size: 0.72rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        opacity: 1 !important;
    }
    [data-testid="stMetricValue"],
    [data-testid="metric-container"] [data-testid="stMetricValue"] div {
        color: #1a1a1a !important;
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        opacity: 1 !important;
    }

    /* Button */
    .stButton > button {
        background-color: #c9a84c;
        color: #1a1a1a;
        border: none;
        border-radius: 6px;
        padding: 0.65rem 2.5rem;
        font-weight: 700;
        font-size: 0.82rem;
        letter-spacing: 1px;
        text-transform: uppercase;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        background-color: #b8943d;
        color: #ffffff;
    }

    /* Prediction result box */
    .prediction-box {
        background: linear-gradient(135deg, #1a1a1a, #2d2d2d);
        border: 1px solid #c9a84c;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        margin: 1.5rem 0;
    }
    .prediction-box .label {
        color: #c9a84c;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 2.5px;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }
    .prediction-box .value {
        color: #ffffff;
        font-size: 3rem;
        font-weight: 700;
        letter-spacing: 1px;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #888888;
        font-size: 0.76rem;
        padding: 1.8rem 0 0.5rem 0;
        border-top: 1px solid #f0e6c8;
        letter-spacing: 0.5px;
    }

    /* Hide streamlit default UI */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Color palette ─────────────────────────────────────────────────────────────
GOLD       = "#c9a84c"
DARK       = "#1a1a1a"
LIGHT_GOLD = "#e8d99a"

plotly_layout = dict(
    font=dict(family="Inter", color="#1a1a1a", size=12),
    paper_bgcolor="white",
    plot_bgcolor="white",
    title_font=dict(size=13, color="#1a1a1a", family="Inter"),
    xaxis=dict(showgrid=True, gridcolor="#f5f5f5", linecolor="#e8e8e8", zeroline=False),
    yaxis=dict(showgrid=True, gridcolor="#f5f5f5", linecolor="#e8e8e8", zeroline=False),
    margin=dict(t=40, b=40, l=40, r=20),
)

# ── Load model & data ─────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        return joblib.load("model/xgb_model.pkl")
    except FileNotFoundError:
        return None

@st.cache_data
def load_sample_data():
    try:
        df = load_data("data/train.csv", "data/store.csv")
        df = clean_data(df)
        df = feature_engineering(df)
        return df
    except FileNotFoundError:
        return None

model = load_model()
df    = load_sample_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
        <div class="sidebar-brand">
            <h2>Sales Forecast</h2>
            <p>Rossmann Store Analytics</p>
        </div>
    """, unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Overview", "Predict Sales", "Feature Importance", "Model Performance"],
        label_visibility="collapsed",
    )

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
    <div class="header-bar">
        <h1>Sales Forecast Dashboard</h1>
        <p>Retail sales prediction powered by XGBoost &nbsp;&nbsp;|&nbsp;&nbsp; Rossmann Store Dataset</p>
    </div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Overview
# ─────────────────────────────────────────────────────────────────────────────
if page == "Overview":
    st.markdown('<div class="section-title">Dataset Summary</div>', unsafe_allow_html=True)

    if df is not None:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records",   f"{len(df):,}")
        col2.metric("Unique Stores",   f"{df['Store'].nunique():,}")
        col3.metric("Avg Daily Sales", f"₹{df['Sales'].mean():,.0f}")
        col4.metric("Date Range",      f"{df['Date'].min().strftime('%b %Y')} – {df['Date'].max().strftime('%b %Y')}")

        st.markdown('<div class="section-title">Sales Trend Over Time</div>', unsafe_allow_html=True)
        sales_by_date = df.groupby("Date")["Sales"].mean().reset_index()
        fig = px.line(sales_by_date, x="Date", y="Sales",
                      labels={"Sales": "Avg Daily Sales (₹)", "Date": ""})
        fig.update_traces(line_color=GOLD, line_width=2)
        fig.update_layout(**plotly_layout, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-title">Sales by Day of Week</div>', unsafe_allow_html=True)
            dow_map   = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
            sales_dow = df.groupby("DayOfWeek")["Sales"].mean().reset_index()
            sales_dow["DayOfWeek"] = sales_dow["DayOfWeek"].map(dow_map)
            fig2 = px.bar(sales_dow, x="DayOfWeek", y="Sales",
                          labels={"Sales": "Avg Sales (₹)", "DayOfWeek": ""},
                          color_discrete_sequence=[GOLD])
            fig2.update_layout(**plotly_layout)
            st.plotly_chart(fig2, use_container_width=True)

        with col2:
            st.markdown('<div class="section-title">Sales Distribution</div>', unsafe_allow_html=True)
            fig3 = px.histogram(df, x="Sales", nbins=50,
                                labels={"Sales": "Daily Sales (₹)", "count": "Frequency"},
                                color_discrete_sequence=[GOLD])
            fig3.update_layout(**plotly_layout)
            st.plotly_chart(fig3, use_container_width=True)
    else:
        st.warning("No data found. Please place train.csv and store.csv in the data/ folder.")
        st.info("Download from: https://www.kaggle.com/c/rossmann-store-sales/data")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Predict Sales
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Predict Sales":
    st.markdown('<div class="section-title">Store Parameters</div>', unsafe_allow_html=True)

    if model is None:
        st.error("No trained model found. Please run python train.py first.")
    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            store_id             = st.number_input("Store ID", min_value=1, max_value=1115, value=1)
            store_type           = st.selectbox("Store Type", ["a", "b", "c", "d"])
            assortment           = st.selectbox("Assortment", ["a (Basic)", "b (Extra)", "c (Extended)"])
            competition_distance = st.number_input("Competition Distance (m)", min_value=0, value=1000)

        with col2:
            date           = st.date_input("Date")
            promo          = st.selectbox("Promotion Active", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
            promo2         = st.selectbox("Promo2 Active",    [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            school_holiday = st.selectbox("School Holiday",   [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

        with col3:
            state_holiday           = st.selectbox("State Holiday", ["No Holiday", "Public Holiday", "Easter", "Christmas"])
            competition_open_months = st.number_input("Competitor Open (months)", min_value=0, value=12)

        store_type_map = {"a": 0, "b": 1, "c": 2, "d": 3}
        assortment_map = {"a (Basic)": 0, "b (Extra)": 1, "c (Extended)": 2}
        holiday_map    = {"No Holiday": 0, "Public Holiday": 1, "Easter": 2, "Christmas": 3}

        input_data = pd.DataFrame([{
            "Store":                 store_id,
            "DayOfWeek":             pd.Timestamp(date).dayofweek,
            "Promo":                 promo,
            "StateHoliday":          holiday_map[state_holiday],
            "SchoolHoliday":         school_holiday,
            "StoreType":             store_type_map[store_type],
            "Assortment":            assortment_map[assortment],
            "CompetitionDistance":   competition_distance,
            "CompetitionOpenMonths": competition_open_months,
            "Promo2":                promo2,
            "Year":                  pd.Timestamp(date).year,
            "Month":                 pd.Timestamp(date).month,
            "Day":                   pd.Timestamp(date).day,
            "WeekOfYear":            pd.Timestamp(date).isocalendar()[1],
            "IsWeekend":             1 if pd.Timestamp(date).dayofweek >= 5 else 0,
            "IsMonthStart":          1 if pd.Timestamp(date).is_month_start else 0,
            "IsMonthEnd":            1 if pd.Timestamp(date).is_month_end else 0,
        }])

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Run Prediction"):
            prediction = model.predict(input_data[get_features()])[0]

            st.markdown(f"""
                <div class="prediction-box">
                    <div class="label">Predicted Daily Sales</div>
                    <div class="value">&#8377;{prediction:,.0f}</div>
                </div>
            """, unsafe_allow_html=True)

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prediction,
                number={"prefix": "₹", "font": {"size": 34, "color": DARK, "family": "Inter"}},
                title={"text": "Sales Range Indicator", "font": {"size": 12, "color": "#999999", "family": "Inter"}},
                gauge={
                    "axis":        {"range": [0, 20000], "tickcolor": "#cccccc", "tickfont": {"size": 11}},
                    "bar":         {"color": GOLD},
                    "bgcolor":     "white",
                    "bordercolor": "#eeeeee",
                    "steps": [
                        {"range": [0, 5000],     "color": "#fafafa"},
                        {"range": [5000, 12000],  "color": "#fdf6e3"},
                        {"range": [12000, 20000], "color": "#f5e9c0"},
                    ],
                    "threshold": {
                        "line":      {"color": DARK, "width": 2},
                        "thickness": 0.75,
                        "value":     prediction,
                    },
                }
            ))
            fig.update_layout(
                paper_bgcolor="white",
                font=dict(family="Inter"),
                height=300,
                margin=dict(t=60, b=20, l=60, r=60),
            )
            st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Feature Importance
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Feature Importance":
    st.markdown('<div class="section-title">XGBoost Feature Importance</div>', unsafe_allow_html=True)

    try:
        importance_df = pd.read_csv("model/feature_importance.csv")
        fig = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            labels={"Importance": "Importance Score", "Feature": ""},
            color="Importance",
            color_continuous_scale=[[0, "#f5e9c0"], [0.5, LIGHT_GOLD], [1, GOLD]],
        )
        # Build layout separately to avoid duplicate yaxis conflict
        fi_layout = dict(
            font=dict(family="Inter", color="#1a1a1a", size=12),
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(t=40, b=40, l=40, r=20),
            xaxis=dict(showgrid=True, gridcolor="#f5f5f5", linecolor="#e8e8e8", zeroline=False),
            yaxis=dict(showgrid=False, linecolor="#e8e8e8", zeroline=False, categoryorder="total ascending"),
            coloraxis_showscale=False,
        )
        fig.update_layout(**fi_layout)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-title">Top 5 Drivers</div>', unsafe_allow_html=True)
        cols = st.columns(5)
        for i, (_, row) in enumerate(importance_df.head(5).iterrows()):
            with cols[i]:
                st.metric(row["Feature"], f"{row['Importance']:.4f}")

    except FileNotFoundError:
        st.error("Feature importance file not found. Please run python train.py first.")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Model Performance
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Model Performance":
    st.markdown('<div class="section-title">Validation Metrics</div>', unsafe_allow_html=True)
    st.caption("Evaluated on the last 6 weeks of data, held out from training.")

    if model is None or df is None:
        st.error("Model or data not found. Please run python train.py first.")
    else:
        from sklearn.metrics import mean_squared_error

        split_date          = df["Date"].max() - pd.Timedelta(weeks=6)
        val_df              = df[df["Date"] > split_date].copy()
        preds               = model.predict(val_df[get_features()])
        val_df["Predicted"] = preds

        rmse  = np.sqrt(mean_squared_error(val_df["Sales"], preds))
        mask  = val_df["Sales"] != 0
        rmspe = np.sqrt(np.mean(((val_df["Sales"][mask] - preds[mask]) / val_df["Sales"][mask]) ** 2))
        mae   = np.mean(np.abs(val_df["Sales"] - preds))

        col1, col2, col3 = st.columns(3)
        col1.metric("RMSE",  f"₹{rmse:,.0f}", help="Root Mean Squared Error — lower is better")
        col2.metric("RMSPE", f"{rmspe:.4f}",  help="Root Mean Squared Percentage Error — official Rossmann metric")
        col3.metric("MAE",   f"₹{mae:,.0f}",  help="Mean Absolute Error — average prediction error")

        st.markdown('<div class="section-title">Actual vs Predicted</div>', unsafe_allow_html=True)
        sample = val_df.groupby("Date").agg({"Sales": "mean", "Predicted": "mean"}).reset_index()

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sample["Date"], y=sample["Sales"],
            name="Actual",
            line=dict(color=DARK, width=2)
        ))
        fig.add_trace(go.Scatter(
            x=sample["Date"], y=sample["Predicted"],
            name="Predicted",
            line=dict(color=GOLD, width=2, dash="dash")
        ))
        fig.update_layout(
            **plotly_layout,
            xaxis_title="Date",
            yaxis_title="Sales (₹)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
    <div class="footer">
        Built with Python, XGBoost &amp; Streamlit &nbsp;|&nbsp; Rossmann Store Sales Dataset (Kaggle)
    </div>
""", unsafe_allow_html=True)
