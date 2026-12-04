
import streamlit as st
import pandas as pd

from config import (
    OUTPUT_DIR,
    FEATURES
)

from utils import load_csv





st.set_page_config(
    page_title="Reports & Data",
    page_icon="📁",
    layout="wide"
)

st.title("📁 Reports & Data Information")

st.markdown(
    "Download forecast records and review model-related "
    "research files and data information."
)


# --------------------------------------------------
# 1. FORECAST REPORTS
# --------------------------------------------------

st.header("1. Forecast Reports")

if "forecast_history" not in st.session_state:
    st.session_state.forecast_history = []

history_df = pd.DataFrame(
    st.session_state.forecast_history
)

if not history_df.empty:

    st.dataframe(
        history_df,
        use_container_width=True
    )

    history_csv = history_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Download Forecast History CSV",
        data=history_csv,
        file_name="icu_forecast_history.csv",
        mime="text/csv",
        use_container_width=True
    )

else:

    st.info(
        "No forecast history is available in this session. "
        "Generate a forecast from the Forecast page first."
    )


# --------------------------------------------------
# 2. LATEST MODEL INPUT
# --------------------------------------------------

st.divider()

st.header("2. Latest Prediction Input")

if "latest_input" in st.session_state:

    latest_input = st.session_state.latest_input

    input_df = pd.DataFrame(
        [latest_input]
    )

    st.dataframe(
        input_df,
        use_container_width=True
    )

    input_csv = input_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Download Latest Model Input",
        data=input_csv,
        file_name="latest_icu_model_input.csv",
        mime="text/csv"
    )

else:

    st.info(
        "No prediction input is available yet."
    )


# --------------------------------------------------
# 3. AVAILABLE PROJECT FILES
# --------------------------------------------------

st.divider()

st.header("3. Available Research Files")

research_files = {
    "Final Test Metrics": "final_test_metrics.csv",
    "Final Test Predictions": "final_test_predictions.csv",
    "Ridge Test Predictions": "ridge_test_predictions.csv",
    "Ridge SHAP Importance": "ridge_shap_feature_importance.csv",
    "Ridge SHAP Direction": "ridge_shap_direction_analysis.csv",
    "Research Summary": "research_summary.csv",
    "Final Model Comparison": "final_model_comparison.csv"
}

for label, filename in research_files.items():

    file_path = OUTPUT_DIR / filename

    if file_path.exists():

        with st.expander(label):

            df = load_csv(file_path)

            st.dataframe(
                df.head(100),
                use_container_width=True,
                hide_index=True
            )

            csv_data = df.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                label=f"Download {filename}",
                data=csv_data,
                file_name=filename,
                mime="text/csv",
                key=f"download_{filename}"
            )

    else:

        st.caption(
            f"{filename} is not available."
        )


# --------------------------------------------------
# 4. MODEL INFORMATION
# --------------------------------------------------

st.divider()

st.header("4. Model & Data Information")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Model Information")

    st.write("**Algorithm:** Ridge Regression")

    st.write("**Forecast Horizon:** 7 days ahead")

    st.write("**Geographic Scope:** Texas, USA")

    st.write("**Population:** Adult ICU utilization")


with col2:

    st.subheader("Input Features")

    st.write(
        f"Number of expected features: **{len(FEATURES)}**"
    )

    for feature in FEATURES:

        st.write(f"- {feature}")


# --------------------------------------------------
# 5. RESPONSIBLE USE
# --------------------------------------------------

st.divider()

st.header("5. Limitations & Responsible Use")

st.warning(
    """
    This dashboard is a research and operational-planning
    prototype.

    - It is not connected to a live hospital data feed.
    - Forecast accuracy depends on input data quality.
    - The model predicts utilization 7 days ahead.
    - Demonstration thresholds are not universal clinical standards.
    - Predictions must not replace professional judgment.
    - Local validation is required before operational deployment.
    """
)
