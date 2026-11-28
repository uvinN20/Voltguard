import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest

# ============================================
# STEP 1: PATH CONFIGURATION
# ============================================

BASE_DIR = Path(__file__).resolve().parent

TRAIN_PATH = BASE_DIR / "Solar_PV_train" / "train.csv"

VAL_PATH = BASE_DIR / "Solar_PV_validation" / "validation.csv"

OUTPUT_DIR = BASE_DIR / "pseudo_labels"
OUTPUT_DIR.mkdir(exist_ok=True)

OLD_TARGET = "inverter_fault"
NEW_TARGET = "pseudo_anomaly"

# Exploratory assumption:
# Flag the most anomalous 5% of training rows.
ANOMALY_FRACTION = 0.05

# ============================================
# STEP 2: IDENTIFY INPUT FEATURES
# ============================================

columns = pd.read_csv(TRAIN_PATH, nrows=0).columns.tolist()

feature_cols = [col for col in columns if col != OLD_TARGET]

dtypes = {col: "float32" for col in feature_cols}

print("Total features:", len(feature_cols))

# ============================================
# STEP 3: LOAD DATA FUNCTION
# ============================================


def load_features(path):

    df = pd.read_csv(path, usecols=feature_cols, dtype=dtypes)

    df = df[feature_cols]

    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"Missing or infinite feature values: {path}")

    return df


# ============================================
# STEP 4: LOAD TRAINING DATA
# ============================================

print("\nLoading training features...")

X_train = load_features(TRAIN_PATH)

print("Training shape:", X_train.shape)

# ============================================
# STEP 5: SAMPLE FOR ISOLATION FOREST
# ============================================

sample_size = min(100000, len(X_train))

X_sample = X_train.sample(n=sample_size, random_state=42)

print("Isolation Forest sample:", X_sample.shape)

# ============================================
# STEP 6: TRAIN ISOLATION FOREST
# ============================================

print("\nTraining Isolation Forest...")

iso_model = IsolationForest(
    n_estimators=150, max_samples=256, contamination="auto", random_state=42, n_jobs=-1
)

iso_model.fit(X_sample)

print("Isolation Forest training completed!")

# ============================================
# STEP 7: TRAINING ANOMALY SCORES
# ============================================

print("\nCalculating training anomaly scores...")

train_scores = iso_model.score_samples(X_train)

# Lower score means more anomalous.
# Threshold is determined using TRAINING data only.

threshold = np.quantile(train_scores, ANOMALY_FRACTION)

print("Anomaly threshold:", threshold)

# ============================================
# STEP 8: GENERATE TRAINING PSEUDO LABELS
# ============================================

X_train[NEW_TARGET] = (train_scores <= threshold).astype("int8")

print("\n===== TRAINING PSEUDO LABELS =====")

print(X_train[NEW_TARGET].value_counts().sort_index())

print("\nTraining class percentages:")

print(X_train[NEW_TARGET].value_counts(normalize=True).sort_index().mul(100).round(2))

# ============================================
# STEP 9: SAVE TRAINING DATASET
# ============================================

train_output = OUTPUT_DIR / "train_pseudo.csv"

X_train.to_csv(train_output, index=False)

print("\nSaved:", train_output)

# ============================================
# STEP 10: VALIDATION PSEUDO LABELS
# ============================================

print("\nLoading validation features...")

X_val = load_features(VAL_PATH)

print("Calculating validation anomaly scores...")

val_scores = iso_model.score_samples(X_val)

# Apply SAME training threshold.
# Do not calculate a new validation threshold.

X_val[NEW_TARGET] = (val_scores <= threshold).astype("int8")

print("\n===== VALIDATION PSEUDO LABELS =====")

print(X_val[NEW_TARGET].value_counts().sort_index())

val_output = OUTPUT_DIR / "validation_pseudo.csv"

X_val.to_csv(val_output, index=False)

print("\nSaved:", val_output)

# ============================================
# STEP 11: SAVE PSEUDO LABELING MODEL
# ============================================

joblib.dump(
    {
        "model": iso_model,
        "threshold": float(threshold),
        "features": feature_cols,
        "anomaly_fraction": ANOMALY_FRACTION,
    },
    OUTPUT_DIR / "isolation_forest_labeler.joblib",
)

print("\n================================")
print("PSEUDO LABEL GENERATION COMPLETED")
print("================================")
