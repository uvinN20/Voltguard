import pandas as pd
import numpy as np
import joblib

from pathlib import Path

# =====================================
# STEP 1: PATHS
# =====================================

BASE = Path(__file__).resolve().parent

PRED_PATH = BASE / "outputs" / "binary" / "final_test_predictions.csv"

LABELER_PATH = BASE / "pseudo_labels" / "isolation_forest_labeler.joblib"

OUTPUT = BASE / "outputs" / "error_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

# =====================================
# STEP 2: LOAD DATA
# =====================================

print("Loading test predictions...")

df = pd.read_csv(PRED_PATH)

labeler = joblib.load(LABELER_PATH)
threshold = labeler["threshold"]

print("Isolation Forest threshold:", threshold)

# =====================================
# STEP 3: IDENTIFY ERROR TYPES
# =====================================

actual = df["pseudo_anomaly"]
predicted = df["xgboost_prediction"]

conditions = [
    (actual == 0) & (predicted == 0),
    (actual == 0) & (predicted == 1),
    (actual == 1) & (predicted == 0),
    (actual == 1) & (predicted == 1),
]

choices = ["TN", "FP", "FN", "TP"]

df["error_type"] = np.select(conditions, choices, default="Unknown")

print("\n===== ERROR DISTRIBUTION =====")

print(df["error_type"].value_counts())

# =====================================
# STEP 4: DISTANCE FROM TEACHER THRESHOLD
# =====================================

df["distance_from_threshold"] = abs(df["anomaly_score"] - threshold)

summary = df.groupby("error_type").agg(
    Count=("row_id", "count"),
    Median_Anomaly_Score=("anomaly_score", "median"),
    Median_XGB_Probability=("xgboost_probability", "median"),
    Median_Threshold_Distance=("distance_from_threshold", "median"),
)

print("\n===== ERROR ANALYSIS SUMMARY =====")

print(summary.to_string())

# =====================================
# STEP 5: SAVE ERROR RECORDS
# =====================================

false_positives = df[df["error_type"] == "FP"].copy()

false_negatives = df[df["error_type"] == "FN"].copy()

false_positives.to_csv(OUTPUT / "false_positives.csv", index=False)

false_negatives.to_csv(OUTPUT / "false_negatives.csv", index=False)

summary.to_csv(OUTPUT / "error_summary.csv")

# =====================================
# STEP 6: INSPECT BORDERLINE ERRORS
# =====================================

print("\n===== CLOSEST FP TO THRESHOLD =====")

print(
    false_positives.nsmallest(5, "distance_from_threshold")[
        ["row_id", "anomaly_score", "xgboost_probability"]
    ].to_string(index=False)
)

print("\n===== CLOSEST FN TO THRESHOLD =====")

print(
    false_negatives.nsmallest(5, "distance_from_threshold")[
        ["row_id", "anomaly_score", "xgboost_probability"]
    ].to_string(index=False)
)

print("\nERROR ANALYSIS COMPLETED!")
