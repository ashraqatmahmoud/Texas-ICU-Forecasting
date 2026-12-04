
from pathlib import Path

# Main project directory
BASE_DIR = Path(__file__).resolve().parent

# Model directory
MODEL_DIR = BASE_DIR / "task3_output" / "ridge_deployment"

MODEL_PATH = MODEL_DIR / "ridge_pipeline.joblib"
FEATURE_INFO_PATH = MODEL_DIR / "ridge_feature_information.json"

# SHAP files
OUTPUT_DIR = BASE_DIR / "task3_output"

SHAP_IMPORTANCE_PATH = (
    OUTPUT_DIR / "ridge_shap_feature_importance.csv"
)

SHAP_DIRECTION_PATH = (
    OUTPUT_DIR / "ridge_shap_direction_analysis.csv"
)

METRICS_PATH = OUTPUT_DIR / "final_test_comparison.csv"

# Model features: keep the exact training order
FEATURES = [
    "critical_staffing_shortage_today_yes",
    "previous_day_admission_adult_covid_confirmed",
    "staffed_icu_adult_patients_confirmed_covid",
    "total_staffed_adult_icu_beds",
    "inpatient_beds_used_covid",
    "inpatient_beds_used",
    "inpatient_beds",
    "month",
    "day_of_week",
    "day_of_year",
    "is_weekend",
    "adult_covid_icu_patients_per_staffed_bed",
    "overall_inpatient_bed_occupancy_ratio",
    "icu_utilization_lag_1d",
    "icu_utilization_lag_7d",
    "icu_utilization_lag_14d"
]

# Demonstration thresholds only; not clinical standards
LOW_THRESHOLD = 0.70
HIGH_THRESHOLD = 0.85
