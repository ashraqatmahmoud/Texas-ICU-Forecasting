
import streamlit as st
import pandas as pd
from datetime import datetime

from config import (
    MODEL_PATH,
    SHAP_IMPORTANCE_PATH,
    METRICS_PATH,
    LOW_THRESHOLD,
    HIGH_THRESHOLD
)

from utils import (
    load_csv,
    utilization_status
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Texas ICU Forecasting Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# SESSION STATE
# ==========================================

if "forecast_history" not in st.session_state:
    st.session_state.forecast_history = []

if "latest_prediction" not in st.session_state:
    st.session_state.latest_prediction = None


# ==========================================
# CUSTOM DESIGN AND COLORS
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7FB;
}

/* Main headings */
.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #15304B;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748B;
    font-size: 16px;
    margin-bottom: 25px;
}

.section-title {
    color: #15304B;
    font-size: 23px;
    font-weight: 700;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #DCE6F1;
    box-shadow: 0 2px 8px rgba(21, 48, 75, 0.04);
}

/* Metric labels */
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #52657A !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}

/* Metric values */
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #15304B !important;
    font-weight: 750 !important;
}

/* Sidebar - preserve original navy design */
section[data-testid="stSidebar"] {
    background-color: #15304B !important;
}

/* Sidebar readable text */
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] a,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

/* Sidebar navigation */
section[data-testid="stSidebar"] [data-testid="stPageLink"] p {
    color: #FFFFFF !important;
}

/* Sidebar selected page */
section[data-testid="stSidebar"] [aria-current="page"] {
    background-color: #385675 !important;
    border-radius: 10px;
}

/* Sidebar dividers */
section[data-testid="stSidebar"] hr {
    border-color: #647C92 !important;
}

/* Sidebar input */
section[data-testid="stSidebar"] input {
    color: #FFFFFF !important;
    background-color: #304B66 !important;
}

/* Main text */
[data-testid="stMarkdownContainer"] p {
    color: #334155;
}

/* Captions */
.stCaption,
small {
    color: #52657A !important;
}

/* Input fields */
input,
textarea {
    color: #263449 !important;
}

/* Tables */
[data-testid="stDataFrame"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR BRANDING
# ==========================================

st.sidebar.markdown(
    """
    <div style="padding: 12px 0 18px 0;">
        <h2 style="color:#FFFFFF; margin-bottom:5px;">
            🏥 Texas ICU
        </h2>
        <p style="color:#DCEBFA !important; font-size:14px;">
            📊 Forecasting & Analytics Platform
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

st.sidebar.markdown(
    "### 🧭 Dashboard Navigation"
)

st.sidebar.caption(
    "Choose a page from the navigation above."
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    <p style="color:#DCEBFA !important;">
        🤖 Model: Ridge Regression
    </p>
    <p style="color:#DCEBFA !important;">
        📅 Forecast Horizon: 7 Days
    </p>
    <p style="color:#DCEBFA !important;">
        📍 Texas, USA
    </p>
    """,
    unsafe_allow_html=True
)


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">'
    '🏥 Texas Adult ICU Forecasting Dashboard'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    '✨ AI-powered ICU utilization forecasting and '
    'healthcare capacity planning'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "🔬 Research prototype | Texas, USA | "
    "Adult ICU utilization | 7-day forecasting horizon"
)


# ==========================================
# MODEL STATUS
# ==========================================

st.markdown(
    '<div class="section-title">⚙️ System Status</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "🤖 Ridge Model",
        "Available" if MODEL_PATH.exists() else "Not Found"
    )

with col2:
    st.metric(
        "🧠 Global SHAP",
        "Available" if SHAP_IMPORTANCE_PATH.exists()
        else "Not Found"
    )

with col3:
    st.metric(
        "📊 Test Metrics",
        "Available" if METRICS_PATH.exists()
        else "Not Found"
    )


# ==========================================
# FORECAST OVERVIEW
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">'
    '📈 Executive Forecast Overview'
    '</div>',
    unsafe_allow_html=True
)

prediction = st.session_state.latest_prediction

if prediction is not None:

    status, _ = utilization_status(
        prediction,
        LOW_THRESHOLD,
        HIGH_THRESHOLD
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Latest Predicted ICU Utilization",
        f"{prediction:.2%}"
        if 0 <= prediction <= 1
        else f"{prediction:.4f}"
    )

    col2.metric(
        "Forecast Status",
        status
    )

    col3.metric(
        "Forecast Horizon",
        "7 Days"
    )

    if not 0 <= prediction <= 1:

        st.warning(
            "⚠️ The prediction is outside the expected "
            "0–1 utilization range. Validate the input."
        )

    elif prediction >= HIGH_THRESHOLD:

        st.error(
            "🚨 High utilization alert. Review capacity "
            "and staffing plans."
        )

    elif prediction >= LOW_THRESHOLD:

        st.warning(
            "⚠️ Moderate utilization. Continue monitoring."
        )

    else:

        st.success(
            "✅ Utilization is below the configured "
            "demonstration thresholds."
        )

else:

    st.warning(
        "📌 No forecast has been generated in this session. "
        "Open Forecast & Scenarios to enter hospital data "
        "and generate a prediction."
    )


# ==========================================
# RIDGE MODEL PERFORMANCE
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">'
    '📊 Ridge Regression Performance'
    '</div>',
    unsafe_allow_html=True
)

metrics_df = load_csv(METRICS_PATH)

if not metrics_df.empty and "Model" in metrics_df.columns:

    ridge_row = metrics_df[
        metrics_df["Model"].astype(str).str.strip().str.lower()
        == "ridge"
    ]

    if not ridge_row.empty:

        row = ridge_row.iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Test MAE",
            f"{float(row['MAE']):.5f}"
        )

        col2.metric(
            "Test RMSE",
            f"{float(row['RMSE']):.5f}"
        )

        col3.metric(
            "Test R²",
            f"{float(row['R2']):.4f}"
        )

        st.success(
            "✅ Active forecasting model: "
            "Ridge Regression | Alpha = 10"
        )

    else:

        st.error(
            "Ridge results were not found in the metrics file."
        )

else:

    st.warning(
        "Ridge test metrics are unavailable."
    )


# ==========================================
# GLOBAL SHAP OVERVIEW
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">'
    '🧠 Top Global SHAP Features'
    '</div>',
    unsafe_allow_html=True
)

shap_df = load_csv(SHAP_IMPORTANCE_PATH)

if not shap_df.empty:

    if (
        "Feature" in shap_df.columns
        and "Mean_Absolute_SHAP" in shap_df.columns
    ):

        shap_df["Mean_Absolute_SHAP"] = pd.to_numeric(
            shap_df["Mean_Absolute_SHAP"],
            errors="coerce"
        )

        shap_df = shap_df.dropna(
            subset=["Mean_Absolute_SHAP"]
        )

        shap_df = shap_df.sort_values(
            "Mean_Absolute_SHAP",
            ascending=False
        )

        top_features = shap_df.head(5).copy()

        top_features["Feature"] = (
            top_features["Feature"]
            .astype(str)
            .str.replace("numeric__", "", regex=False)
            .str.replace("_", " ")
            .str.title()
        )

        st.bar_chart(
            top_features.set_index("Feature")[
                "Mean_Absolute_SHAP"
            ],
            horizontal=True
        )

        st.caption(
            "Global SHAP importance measures the average "
            "magnitude of feature contributions. It does "
            "not indicate impact direction."
        )

    else:

        st.warning(
            "SHAP file has an unexpected structure."
        )

else:

    st.warning(
        "Global SHAP results are unavailable."
    )


# ==========================================
# FORECAST HISTORY
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">'
    '📋 Recent Forecast Activity'
    '</div>',
    unsafe_allow_html=True
)

history = st.session_state.forecast_history

if history:

    history_df = pd.DataFrame(history)

    st.dataframe(
        history_df.tail(10),
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "📌 Forecast activity will appear here after "
        "generating predictions."
    )


# ==========================================
# RESPONSIBLE USE
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">'
    'ℹ️ About This Dashboard'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    This platform uses a saved Ridge Regression pipeline
    to forecast Texas adult ICU utilization seven days ahead.

    Global SHAP results provide insight into the factors
    influencing model predictions across the explained data.

    **⚠️ Important limitations:**

    - The application is not connected to a live hospital feed.
    - Forecasts depend on the accuracy of user-provided inputs.
    - Demonstration thresholds are not universal clinical standards.
    - The system is intended for research and operational planning,
      not as a replacement for clinical judgment.
    """
)

st.caption(
    f"📅 Dashboard session date: "
    f"{datetime.now().strftime('%Y-%m-%d')}"
)
