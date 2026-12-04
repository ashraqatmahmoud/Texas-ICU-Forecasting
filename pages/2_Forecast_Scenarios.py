
import streamlit as st
import pandas as pd
from datetime import date

from config import (
    FEATURES,
    LOW_THRESHOLD,
    HIGH_THRESHOLD
)

from utils import (
    predict_icu_utilization,
    utilization_status
)






st.set_page_config(
    page_title="ICU Forecast",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Forecast & Scenario Analysis")

st.markdown(
    "Predict Texas adult ICU utilization 7 days ahead "
    "using the trained Ridge Regression model."
)

st.info(
    "This is a research forecasting prototype. "
    "It is not connected to live hospital data."
)

# Initialize forecast history
if "forecast_history" not in st.session_state:
    st.session_state.forecast_history = []

st.subheader("Hospital Data Input")

with st.form("forecast_form"):

    col1, col2 = st.columns(2)

    with col1:
        observation_date = st.date_input(
            "Observation Date",
            value=date.today()
        )

        staffing_shortage = st.selectbox(
            "Critical Staffing Shortage Today?",
            ["No", "Yes"]
        )

        previous_admissions = st.number_input(
            "Previous Day Adult COVID Admissions",
            min_value=0,
            value=0
        )

        covid_icu_patients = st.number_input(
            "Staffed ICU Adult COVID Patients",
            min_value=0,
            value=0
        )

        staffed_icu_beds = st.number_input(
            "Total Staffed Adult ICU Beds",
            min_value=1,
            value=100
        )

    with col2:
        covid_beds_used = st.number_input(
            "Inpatient Beds Used by COVID Patients",
            min_value=0,
            value=0
        )

        inpatient_beds_used = st.number_input(
            "Total Inpatient Beds Used",
            min_value=0,
            value=0
        )

        inpatient_beds = st.number_input(
            "Total Inpatient Beds",
            min_value=1,
            value=200
        )

        lag_1 = st.number_input(
            "ICU Utilization 1 Day Ago",
            min_value=0.0,
            max_value=1.0,
            value=0.70,
            step=0.01
        )

        lag_7 = st.number_input(
            "ICU Utilization 7 Days Ago",
            min_value=0.0,
            max_value=1.0,
            value=0.68,
            step=0.01
        )

        lag_14 = st.number_input(
            "ICU Utilization 14 Days Ago",
            min_value=0.0,
            max_value=1.0,
            value=0.65,
            step=0.01
        )

    submitted = st.form_submit_button(
        "Generate 7-Day Forecast",
        use_container_width=True
    )


if submitted:

    # Validate input consistency
    if covid_icu_patients > staffed_icu_beds:
        st.error(
            "COVID ICU patients cannot exceed staffed ICU beds."
        )

    elif inpatient_beds_used > inpatient_beds:
        st.error(
            "Beds used cannot exceed total inpatient beds."
        )

    elif covid_beds_used > inpatient_beds_used:
        st.error(
            "COVID inpatient beds used cannot exceed total beds used."
        )

    else:

        # Generate calendar features
        month = observation_date.month
        day_of_week = observation_date.weekday()
        day_of_year = observation_date.timetuple().tm_yday
        is_weekend = int(day_of_week >= 5)

        # Generate ratio features
        covid_icu_ratio = (
            covid_icu_patients / staffed_icu_beds
        )

        inpatient_occupancy = (
            inpatient_beds_used / inpatient_beds
        )

        # Prepare all 16 model features
        input_data = {
            "critical_staffing_shortage_today_yes":
                int(staffing_shortage == "Yes"),

            "previous_day_admission_adult_covid_confirmed":
                previous_admissions,

            "staffed_icu_adult_patients_confirmed_covid":
                covid_icu_patients,

            "total_staffed_adult_icu_beds":
                staffed_icu_beds,

            "inpatient_beds_used_covid":
                covid_beds_used,

            "inpatient_beds_used":
                inpatient_beds_used,

            "inpatient_beds":
                inpatient_beds,

            "month": month,

            "day_of_week": day_of_week,

            "day_of_year": day_of_year,

            "is_weekend": is_weekend,

            "adult_covid_icu_patients_per_staffed_bed":
                covid_icu_ratio,

            "overall_inpatient_bed_occupancy_ratio":
                inpatient_occupancy,

            "icu_utilization_lag_1d": lag_1,

            "icu_utilization_lag_7d": lag_7,

            "icu_utilization_lag_14d": lag_14
        }

        try:

            prediction = predict_icu_utilization(input_data)

            st.session_state.latest_prediction = prediction
            st.session_state.latest_input = input_data

            # Save prediction history
            history_record = {
                "Observation Date": str(observation_date),
                "Forecast Horizon": "7 days",
                "Predicted Utilization": prediction
            }

            st.session_state.forecast_history.append(
                history_record
            )

            st.divider()

            st.subheader("Forecast Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Predicted ICU Utilization",
                f"{prediction:.2%}"
                if 0 <= prediction <= 1
                else f"{prediction:.4f}"
            )

            status, status_type = utilization_status(
                prediction,
                LOW_THRESHOLD,
                HIGH_THRESHOLD
            )

            col2.metric(
                "Utilization Status",
                status
            )

            col3.metric(
                "Forecast Horizon",
                "7 Days"
            )

            if not 0 <= prediction <= 1:

                st.warning(
                    "The model prediction is outside the "
                    "0–1 utilization range. Check the input "
                    "data and model output before operational use."
                )

            else:

                # Estimated bed equivalents
                occupied_beds = prediction * staffed_icu_beds

                available_beds = (
                    staffed_icu_beds - occupied_beds
                )

                col4, col5 = st.columns(2)

                col4.metric(
                    "Estimated Occupied Bed Equivalent",
                    f"{occupied_beds:.1f}"
                )

                col5.metric(
                    "Estimated Available Bed Equivalent",
                    f"{available_beds:.1f}"
                )

                if prediction >= HIGH_THRESHOLD:

                    st.error(
                        "High utilization alert: "
                        "review staffing and capacity plans."
                    )

                elif prediction >= LOW_THRESHOLD:

                    st.warning(
                        "Moderate utilization: "
                        "continue monitoring ICU capacity."
                    )

                else:

                    st.success(
                        "Utilization is below the configured "
                        "demonstration thresholds."
                    )

            st.subheader("Model Input Features")

            st.dataframe(
                pd.DataFrame([input_data]),
                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# Previous predictions
st.divider()

st.subheader("Forecast History")

if st.session_state.forecast_history:

    history_df = pd.DataFrame(
        st.session_state.forecast_history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

else:

    st.info(
        "No forecasts generated in this session yet."
    )
