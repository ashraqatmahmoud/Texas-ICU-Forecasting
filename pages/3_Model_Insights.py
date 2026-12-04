
import streamlit as st
import pandas as pd
import plotly.express as px

from config import (
    SHAP_IMPORTANCE_PATH,
    SHAP_DIRECTION_PATH,
    METRICS_PATH
)

from utils import load_csv



st.set_page_config(
    page_title="Model Insights & XAI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Model Insights & Explainable AI")

st.markdown(
    "Understand Ridge Regression performance and "
    "the global factors influencing ICU utilization predictions."
)

st.info(
    "SHAP results on this page describe global feature importance. "
    "They do not explain an individual prediction."
)



# ==========================================
# RIDGE MODEL PERFORMANCE
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">Ridge Regression Performance</div>',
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
            "Active forecasting model: Ridge Regression | Alpha = 10"
        )

    else:

        st.error("Ridge results were not found in the metrics file.")

else:

    st.warning("Ridge test metrics are unavailable.")


# --------------------------------------------------
# 2. GLOBAL SHAP FEATURE IMPORTANCE
# --------------------------------------------------

st.divider()

st.header("2. Global SHAP Feature Importance")

shap_df = load_csv(SHAP_IMPORTANCE_PATH)

if not shap_df.empty:

    required_columns = [
        "Feature",
        "Mean_Absolute_SHAP"
    ]

    if all(col in shap_df.columns for col in required_columns):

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

        # Clean feature names for display
        shap_df["Display Feature"] = (
            shap_df["Feature"]
            .str.replace("numeric__", "", regex=False)
            .str.replace("_", " ")
            .str.title()
        )

        fig = px.bar(
            shap_df,
            x="Mean_Absolute_SHAP",
            y="Display Feature",
            orientation="h",
            title="Global SHAP Feature Importance",
            labels={
                "Mean_Absolute_SHAP": "Mean Absolute SHAP Value",
                "Display Feature": "Feature"
            }
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            height=650,
            template="plotly_white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Feature Importance Table")

        st.dataframe(
            shap_df[
                [
                    "Display Feature",
                    "Mean_Absolute_SHAP"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        top_feature = shap_df.iloc[0]

        st.success(
            f"The most influential feature globally is "
            f"{top_feature['Display Feature']}."
        )

    else:

        st.error(
            "The SHAP CSV does not contain the expected columns: "
            "Feature and Mean_Absolute_SHAP."
        )

else:

    st.warning(
        "Global SHAP importance file was not found."
    )


# --------------------------------------------------
# 3. SHAP DIRECTION ANALYSIS
# --------------------------------------------------

st.divider()

st.header("3. SHAP Direction Analysis")

direction_df = load_csv(SHAP_DIRECTION_PATH)

if not direction_df.empty:

    st.markdown(
        "This table contains the saved direction analysis "
        "generated during the original SHAP analysis."
    )

    st.dataframe(
        direction_df,
        use_container_width=True,
        hide_index=True
    )

else:

    st.warning(
        "SHAP direction analysis file was not found."
    )


# --------------------------------------------------
# 4. HOW TO INTERPRET SHAP
# --------------------------------------------------

st.divider()

st.header("4. Understanding SHAP")

st.markdown(
    """
    **SHAP (SHapley Additive exPlanations)** is an
    explainability method used to understand how model
    features contribute to predictions.

    - **Mean Absolute SHAP:** Measures the average magnitude
      of a feature's contribution across explained observations.
    - **Higher value:** Indicates greater global influence.
    - **Positive SHAP value:** Pushes a prediction above
      the model's baseline.
    - **Negative SHAP value:** Pushes a prediction below
      the model's baseline.

    Important: Mean Absolute SHAP shows importance magnitude,
    not whether a feature always increases or decreases ICU utilization.
    """
)

st.warning(
    "Local SHAP explanations for individual forecasts are not "
    "available in this version because the original training "
    "background data or a compatible saved explainer has not "
    "been provided."
)
