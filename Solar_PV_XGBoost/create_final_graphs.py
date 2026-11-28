from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    average_precision_score,
)

# ==========================================
# STEP 1: FILE PATHS
# ==========================================

BASE = Path(__file__).resolve().parent

OUTPUT = BASE / "outputs" / "binary"

PREDICTIONS = OUTPUT / "final_test_predictions.csv"
MODEL_PATH = OUTPUT / "xgboost_binary_800.json"
FEATURE_PATH = OUTPUT / "feature_names.txt"

# ==========================================
# STEP 2: LOAD SAVED TEST RESULTS
# ==========================================

print("Loading final test predictions...")

df = pd.read_csv(PREDICTIONS)

y_true = df["pseudo_anomaly"].to_numpy()
y_pred = df["xgboost_prediction"].to_numpy()
y_prob = df["xgboost_probability"].to_numpy()

# ==========================================
# STEP 3: CONFUSION MATRIX
# ==========================================

print("Creating confusion matrix...")

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

fig, ax = plt.subplots(figsize=(7, 6))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm, display_labels=["Normal-like", "Anomaly-like"]
)

disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)

ax.set_title("XGBoost - Final Test Confusion Matrix")

fig.tight_layout()

fig.savefig(OUTPUT / "final_confusion_matrix.png", dpi=300)

plt.close(fig)

# ==========================================
# STEP 4: PRECISION-RECALL CURVE
# ==========================================

print("Creating Precision-Recall curve...")

precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

ap = average_precision_score(y_true, y_prob)

fig, ax = plt.subplots(figsize=(7, 5))

ax.plot(recall, precision, linewidth=2, label=f"Average Precision = {ap:.4f}")

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("XGBoost - Precision-Recall Curve")

ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(OUTPUT / "precision_recall_curve.png", dpi=300)

plt.close(fig)

# ==========================================
# STEP 5: FEATURE IMPORTANCE
# ==========================================

print("Creating Feature Importance graph...")

model = xgb.XGBClassifier()
model.load_model(str(MODEL_PATH))

feature_names = FEATURE_PATH.read_text(encoding="utf-8").splitlines()

booster = model.get_booster()

importance = booster.get_score(importance_type="gain")

# Include features that were never used in splits.
importance_series = pd.Series(
    {
        name: importance.get(name, importance.get(f"f{i}", 0.0))
        for i, name in enumerate(feature_names)
    }
)

importance_series = importance_series.sort_values(ascending=False)

importance_series.to_csv(OUTPUT / "feature_importance.csv", header=["Gain"])

top_features = importance_series.head(15)

fig, ax = plt.subplots(figsize=(10, 7))

top_features.sort_values().plot.barh(ax=ax)

ax.set_title("XGBoost - Top 15 Feature Importance")
ax.set_xlabel("Average Gain")

fig.tight_layout()

fig.savefig(OUTPUT / "feature_importance.png", dpi=300)

plt.close(fig)

# ==========================================
# STEP 6: DISPLAY TOP FEATURES
# ==========================================

print("\n===== TOP 15 FEATURES =====")

print(top_features.to_string())

print("\nALL FINAL GRAPHS GENERATED!")
