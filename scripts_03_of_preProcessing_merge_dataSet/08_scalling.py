
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler


# ============================================================
# STEP 1: LOAD TRAINING DATASET
# ============================================================

file_path = (
    "data/processed/merged_data_set/"
    "inverter_1_train.csv"
)

df = pd.read_csv(file_path)

print("Training dataset loaded successfully!")
print("Initial dataset shape:", df.shape)


# ============================================================
# STEP 2: DEFINE FEATURES AND TARGETS
# ============================================================

sensor_columns = [

    # Electrical measurements
    "Ia", "Ig", "Fg", "Pg", "Va", "Vg",

    # Electrical calculated features
    "P_DC",
    "Conversion_Ratio",
    "DC_AC_Difference",
    "AC_Apparent_Power_Ratio",

    # Time-based features
    "Power_Step",
    "Power_Step_Abs",
    "PV_Voltage_Step",
    "PV_Voltage_Step_Abs",
    "PV_Current_Step",
    "PV_Current_Step_Abs",
    "Trailing_Mean_AC_Power",
    "Trailing_AC_Variability",
    "DC_Current_Variation",

    # Environmental features
    "GTI",
    "DTI",
    "TA",
    "TPV",
    "Diffuse_Sunlight_Ratio",
    "Direct_Sunlight_Component",

    # Performance features
    "Power_per_Irradiance",
    "DC_Power_per_Irradiance",

    # Thermal features
    "Temperature_Difference",
    "Temperature_per_Irradiance"
]

feature_columns = sensor_columns

target_columns = [
    "Fault",
    "inverter_fault",
    "pv_fault",
    "shading_fault"
]


# ============================================================
# STEP 3: VERIFY REQUIRED COLUMNS
# ============================================================

required_columns = feature_columns + target_columns

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# STEP 4: CONVERT FEATURES TO NUMERIC
# ============================================================

for col in feature_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


# ============================================================
# STEP 5: CHECK MISSING AND INFINITE VALUES
# ============================================================

df[feature_columns] = df[feature_columns].replace(
    [np.inf, -np.inf],
    np.nan
)

if df[feature_columns].isna().any().any():

    missing_values = (
        df[feature_columns]
        .isna()
        .sum()
    )

    raise ValueError(
        "Missing or infinite feature values detected:\n"
        f"{missing_values[missing_values > 0]}"
    )


# ============================================================
# STEP 6: APPLY STANDARD SCALING
# ============================================================

print("\nApplying StandardScaler...")

scaler = StandardScaler()

df[feature_columns] = scaler.fit_transform(
    df[feature_columns]
)

print("Standard scaling completed successfully!")


# ============================================================
# STEP 7: VERIFY SCALING
# ============================================================

print("\n========== SCALED FEATURE EXAMPLES ==========")

print(df[feature_columns].head(3))

print("\nFeature means (approximately 0):")

print(
    df[feature_columns]
    .mean()
    .round(4)
)

print("\nFeature standard deviations:")

print(
    df[feature_columns]
    .std(ddof=0)
    .round(4)
)


# ============================================================
# STEP 8: FINAL VERIFICATION
# ============================================================

print("\n========== SCALING SUMMARY ==========")

print("Original training file:", file_path)

print("Dataset shape:", df.shape)

print("\nTarget columns remain unchanged:")

print(df[target_columns].head(3))

print("\nMissing values after scaling:")

print(df[feature_columns].isnull().sum().sum())

print("\nScaling process completed successfully!")

# No CSV saving in this script.
# The next cleaning script will save the final dataset.
