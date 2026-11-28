import gc
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
)

# ==========================================
# STEP 1: FILE PATHS
# ==========================================

BASE = Path(__file__).resolve().parent

TRAIN_PATH = BASE / "pseudo_labels" / "train_pseudo.csv"
VAL_PATH = BASE / "pseudo_labels" / "validation_pseudo.csv"
TEST_PATH = BASE / "Solar_PV_test" / "test.csv"

PREVIOUS_TEST_RESULTS = BASE / "outputs" / "binary" / "final_test_predictions.csv"

XGB_MODEL_PATH = BASE / "outputs" / "binary" / "xgboost_binary_800.json"

FEATURE_FILE = BASE / "outputs" / "binary" / "feature_names.txt"

OUTPUT = BASE / "outputs" / "comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)

TARGET = "pseudo_anomaly"

# Validation recall target for LR and RF
MIN_RECALL = 0.92

# Previously finalized XGBoost threshold
XGB_THRESHOLD = 0.40

# ==========================================
# STEP 2: LOAD FEATURES
# ==========================================

features = FEATURE_FILE.read_text(encoding="utf-8").splitlines()

print("Total features:", len(features))

dtypes = {f: "float32" for f in features}
dtypes[TARGET] = "int8"

print("\nLoading training data...")

train_df = pd.read_csv(TRAIN_PATH, usecols=features + [TARGET], dtype=dtypes)

print("Loading validation data...")

val_df = pd.read_csv(VAL_PATH, usecols=features + [TARGET], dtype=dtypes)

X_train = train_df[features]
y_train = train_df[TARGET]

X_val = val_df[features]
y_val = val_df[TARGET]

print("Loading test features...")

X_test = pd.read_csv(
    TEST_PATH, usecols=features, dtype={f: "float32" for f in features}
)[features]

# ==========================================
# STEP 3: LOAD SAVED TEST PSEUDO LABELS
# ==========================================

saved_test = pd.read_csv(PREVIOUS_TEST_RESULTS)

if len(saved_test) != len(X_test):
    raise ValueError("Test row count mismatch!")

if not np.array_equal(saved_test["row_id"].to_numpy(), np.arange(len(X_test))):
    raise ValueError("Test row order mismatch!")

y_test = saved_test[TARGET].to_numpy()

if not set(np.unique(y_test)).issubset({0, 1}):
    raise ValueError("Unexpected test labels!")

print("\nDataset shapes:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

# ==========================================
# STEP 4: METRICS FUNCTION
# ==========================================


def evaluate(name, split, y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()

    return {
        "Model": name,
        "Split": split,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, predictions),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "Macro_F1": f1_score(y_true, predictions, average="macro"),
        "Average_Precision": average_precision_score(y_true, probabilities),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


# ==========================================
# STEP 5: VALIDATION THRESHOLD SELECTION
# ==========================================


def select_threshold(y_true, probabilities):

    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)

    # Last PR point has no corresponding threshold
    precision = precision[:-1]
    recall = recall[:-1]

    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)

    eligible = np.where(recall >= MIN_RECALL)[0]

    if len(eligible) == 0:
        raise ValueError("No threshold satisfies recall target")

    best_index = eligible[np.argmax(f1[eligible])]

    return float(thresholds[best_index])


# ==========================================
# STEP 6: TRAIN + EVALUATE FUNCTION
# ==========================================

results = []


def train_and_evaluate(name, model, filename):

    print("\n================================")
    print("Training:", name)
    print("================================")

    model.fit(X_train, y_train)

    print("Training completed!")

    # Validation predictions
    val_prob = model.predict_proba(X_val)[:, 1]

    threshold = select_threshold(y_val, val_prob)

    print("Selected threshold:", round(threshold, 4))

    val_metrics = evaluate(name, "Validation", y_val, val_prob, threshold)

    results.append(val_metrics)

    # Threshold is fixed before test evaluation
    test_prob = model.predict_proba(X_test)[:, 1]

    test_metrics = evaluate(name, "Test", y_test, test_prob, threshold)

    results.append(test_metrics)

    joblib.dump(
        {"model": model, "threshold": threshold, "features": features},
        OUTPUT / filename,
    )

    print("\nTest F1:", round(test_metrics["F1"], 4))
    print("Test Recall:", round(test_metrics["Recall"], 4))
    print("Test Macro F1:", round(test_metrics["Macro_F1"], 4))


# ==========================================
# STEP 7: LOGISTIC REGRESSION
# ==========================================

lr_model = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=42
            ),
        ),
    ]
)

train_and_evaluate("Logistic Regression", lr_model, "logistic_regression.joblib")

del lr_model
gc.collect()

# ==========================================
# STEP 8: RANDOM FOREST
# ==========================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=14,
    min_samples_leaf=10,
    max_features="sqrt",
    max_samples=0.5,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=4,
)

train_and_evaluate("Random Forest", rf_model, "random_forest.joblib")

del rf_model
gc.collect()

# ==========================================
# STEP 9: EXISTING XGBOOST
# ==========================================

print("\nLoading existing XGBoost model...")

xgb_model = xgb.XGBClassifier()

xgb_model.load_model(str(XGB_MODEL_PATH))

model_features = xgb_model.get_booster().feature_names

if model_features is not None:
    if list(model_features) != features:
        raise ValueError("XGBoost feature mismatch!")

xgb_val_prob = xgb_model.predict_proba(X_val)[:, 1]

results.append(evaluate("XGBoost", "Validation", y_val, xgb_val_prob, XGB_THRESHOLD))

# Reuse previously saved test predictions
xgb_test_prob = saved_test["xgboost_probability"].to_numpy()

results.append(evaluate("XGBoost", "Test", y_test, xgb_test_prob, XGB_THRESHOLD))

# ==========================================
# STEP 10: COMPARISON TABLES
# ==========================================

comparison = pd.DataFrame(results)

validation_results = comparison[comparison["Split"] == "Validation"].copy()

test_results = comparison[comparison["Split"] == "Test"].copy()

print("\n================================")
print("VALIDATION MODEL COMPARISON")
print("================================")

print(validation_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n================================")
print("FINAL TEST MODEL COMPARISON")
print("================================")

print(test_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

validation_results.to_csv(OUTPUT / "validation_comparison.csv", index=False)

test_results.to_csv(OUTPUT / "final_model_comparison.csv", index=False)

# ==========================================
# STEP 11: MODEL COMPARISON GRAPH
# ==========================================

print("\nCreating model comparison graph...")

plot_df = test_results.set_index("Model")[["Precision", "Recall", "F1", "Macro_F1"]]

ax = plot_df.plot(kind="bar", figsize=(11, 6), width=0.75)

ax.set_title("Solar PV - Binary Pseudo-Anomaly Model Comparison")

ax.set_xlabel("ML Model")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.legend(title="Metrics")

plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT / "model_comparison.png", dpi=300)

plt.close()

print("\n================================")
print("ALL THREE MODELS COMPARED!")
print("================================")

print("\nSaved outputs in:", OUTPUT)
