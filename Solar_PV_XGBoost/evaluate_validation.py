import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ==========================================
# STEP 5: VALIDATION EVALUATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

VAL_PATH = BASE_DIR / "Solar_PV_validation" / "validation.csv"

MODEL_PATH = BASE_DIR / "outputs" / "xgboost_initial.json"

OUTPUT_DIR = BASE_DIR / "outputs"
TARGET = "inverter_fault"

# ==========================================
# 1. LOAD VALIDATION DATA
# ==========================================

print("Loading validation dataset...")

columns = pd.read_csv(VAL_PATH, nrows=0).columns.tolist()

feature_cols = [col for col in columns if col != TARGET]

dtypes = {col: "float32" for col in feature_cols}
dtypes[TARGET] = "int32"

val_df = pd.read_csv(VAL_PATH, dtype=dtypes)

X_val = val_df[feature_cols]
y_val = val_df[TARGET]

# ==========================================
# 2. LOAD TRAINED XGBOOST MODEL
# ==========================================

print("Loading trained XGBoost model...")

model = xgb.XGBClassifier()
model.load_model(str(MODEL_PATH))

# ==========================================
# 3. MAKE PREDICTIONS
# ==========================================

print("Predicting validation data...")

y_pred = model.predict(X_val)

# ==========================================
# 4. CALCULATE EVALUATION METRICS
# ==========================================

accuracy = accuracy_score(y_val, y_pred)

balanced_acc = balanced_accuracy_score(y_val, y_pred)

precision = precision_score(y_val, y_pred, average="macro", zero_division=0)

recall = recall_score(y_val, y_pred, average="macro", zero_division=0)

f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)

print("\n===== VALIDATION RESULTS =====")

print(f"Accuracy:          {accuracy:.4f}")
print(f"Balanced Accuracy: {balanced_acc:.4f}")
print(f"Macro Precision:   {precision:.4f}")
print(f"Macro Recall:      {recall:.4f}")
print(f"Macro F1-Score:    {f1:.4f}")

# ==========================================
# 5. CLASSIFICATION REPORT
# ==========================================

print("\n===== CLASSIFICATION REPORT =====")

report = classification_report(
    y_val,
    y_pred,
    labels=[0, 1, 2, 3],
    target_names=["Class 0", "Class 1", "Class 2", "Class 3"],
    zero_division=0,
)

print(report)

# ==========================================
# 6. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_val, y_pred, labels=[0, 1, 2, 3])

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[0, 1, 2, 3],
    yticklabels=[0, 1, 2, 3],
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("XGBoost Validation Confusion Matrix")

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "confusion_matrix_validation.png", dpi=300)

plt.close()

# ==========================================
# 7. SAVE EVALUATION METRICS
# ==========================================

metrics = pd.DataFrame(
    [
        {
            "Accuracy": accuracy,
            "Balanced Accuracy": balanced_acc,
            "Macro Precision": precision,
            "Macro Recall": recall,
            "Macro F1": f1,
        }
    ]
)

metrics.to_csv(OUTPUT_DIR / "validation_metrics.csv", index=False)

print("\nResults saved successfully!")
print("STEP 5 COMPLETED!")
