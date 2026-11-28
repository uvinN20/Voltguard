import numpy as np
import pandas as pd
import joblib
import xgboost as xgb

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

# ======================================
# STEP 1: FILE PATHS
# ======================================

BASE = Path(__file__).resolve().parent

TEST_PATH = BASE / "Solar_PV_test" / "test.csv"

LABELER_PATH = BASE / "pseudo_labels" / "isolation_forest_labeler.joblib"

MODEL_PATH = BASE / "outputs" / "binary" / "xgboost_binary_800.json"

OUTPUT = BASE / "outputs" / "binary"
OUTPUT.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.40

# ======================================
# STEP 2: LOAD ISOLATION FOREST
# ======================================

print("Loading Isolation Forest labeler...")

labeler = joblib.load(LABELER_PATH)

iso_model = labeler["model"]
iso_threshold = labeler["threshold"]
features = labeler["features"]

# ======================================
# STEP 3: LOAD TEST DATA
# ======================================

print("\nLoading test dataset...")

test_columns = pd.read_csv(TEST_PATH, nrows=0).columns.tolist()

missing = [c for c in features if c not in test_columns]

if missing:
    raise ValueError(f"Missing test features: {missing}")

dtypes = {c: "float32" for c in features}

X_test = pd.read_csv(TEST_PATH, usecols=features, dtype=dtypes)

# Ensure correct feature order
X_test = X_test[features]

if not np.isfinite(X_test.to_numpy()).all():
    raise ValueError("Test dataset contains NaN or infinity")

print("Test shape:", X_test.shape)

# ======================================
# STEP 4: GENERATE TEST PSEUDO LABELS
# ======================================

print("\nGenerating test pseudo labels...")

test_scores = iso_model.score_samples(X_test)

# Use training threshold, not a new one
y_test = (test_scores <= iso_threshold).astype(int)

print("\nTest pseudo label distribution:")

print(pd.Series(y_test).value_counts().sort_index())

# ======================================
# STEP 5: LOAD TRAINED XGBOOST MODEL
# ======================================

print("\nLoading final XGBoost model...")

model = xgb.XGBClassifier()

model.load_model(str(MODEL_PATH))

saved_features = model.get_booster().feature_names

if saved_features is not None:
    if list(saved_features) != list(features):
        raise ValueError("XGBoost feature order does not match!")

# ======================================
# STEP 6: MAKE TEST PREDICTIONS
# ======================================

print("\nPredicting test dataset...")

y_prob = model.predict_proba(X_test)[:, 1]

y_pred = (y_prob >= THRESHOLD).astype(int)

# ======================================
# STEP 7: EVALUATE MODEL
# ======================================

accuracy = accuracy_score(y_test, y_pred)

balanced_acc = balanced_accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred, zero_division=0)

recall = recall_score(y_test, y_pred, zero_division=0)

f1 = f1_score(y_test, y_pred, zero_division=0)

macro_f1 = f1_score(y_test, y_pred, average="macro")

ap = average_precision_score(y_test, y_prob)

print("\n===== FINAL TEST RESULTS =====")

print(f"Accuracy:          {accuracy:.4f}")
print(f"Balanced Accuracy: {balanced_acc:.4f}")
print(f"Precision:         {precision:.4f}")
print(f"Recall:            {recall:.4f}")
print(f"F1-Score:          {f1:.4f}")
print(f"Macro F1-Score:    {macro_f1:.4f}")
print(f"Average Precision: {ap:.4f}")

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Normal-like", "Anomaly-like"],
        zero_division=0,
    )
)

print("\n===== CONFUSION MATRIX =====")

print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

# ======================================
# STEP 8: SAVE RESULTS
# ======================================

metrics = pd.DataFrame(
    [
        {
            "Threshold": THRESHOLD,
            "Accuracy": accuracy,
            "Balanced_Accuracy": balanced_acc,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Macro_F1": macro_f1,
            "Average_Precision": ap,
        }
    ]
)

metrics.to_csv(OUTPUT / "final_test_metrics.csv", index=False)

predictions = pd.DataFrame(
    {
        "row_id": np.arange(len(y_test)),
        "pseudo_anomaly": y_test,
        "anomaly_score": test_scores,
        "xgboost_probability": y_prob,
        "xgboost_prediction": y_pred,
    }
)

predictions.to_csv(OUTPUT / "final_test_predictions.csv", index=False)

print("\nFinal test results saved!")
print("TEST EVALUATION COMPLETED!")
