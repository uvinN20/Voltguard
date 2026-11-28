import pandas as pd
import xgboost as xgb
from pathlib import Path

BASE = Path(__file__).resolve().parent

TRAIN = BASE / "Solar_PV_train" / "train.csv"
VAL = BASE / "Solar_PV_validation" / "validation.csv"
MODEL = BASE / "outputs" / "xgboost_initial.json"

TARGET = "inverter_fault"

# Get feature names
columns = pd.read_csv(TRAIN, nrows=0).columns
features = [c for c in columns if c != TARGET]

print("Loading feature data...")

X_train = pd.read_csv(TRAIN, usecols=features, dtype="float32")

X_val = pd.read_csv(VAL, usecols=features, dtype="float32")

# =====================================
# 1. CHECK EXACT DUPLICATE FEATURES
# =====================================

print("\n===== DUPLICATE CHECK =====")

train_hash = pd.util.hash_pandas_object(X_train, index=False)

val_hash = pd.util.hash_pandas_object(X_val, index=False)

overlap = val_hash.isin(train_hash).sum()

print("Validation records:", len(X_val))
print("Exact feature matches with training:", overlap)

print("Overlap percentage:", round(overlap / len(X_val) * 100, 4), "%")

# =====================================
# 2. FEATURE IMPORTANCE
# =====================================

print("\n===== FEATURE IMPORTANCE =====")

model = xgb.XGBClassifier()
model.load_model(str(MODEL))

importance = pd.Series(model.feature_importances_, index=features).sort_values(
    ascending=False
)

print("\nTop 10 Important Features:")
print(importance.head(10))

importance.to_csv(BASE / "outputs" / "feature_importance.csv", header=["importance"])

print("\nCHECK COMPLETED!")
