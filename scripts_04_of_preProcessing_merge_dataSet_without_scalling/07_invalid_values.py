import numpy as np
import pandas as pd

# STEP 1: Load the feature-engineered dataset into memory
file_path = "data/processed/merged_data_set/inverter_1_train.csv"

df = pd.read_csv(file_path)

print("Dataset loaded successfully into memory!")
print("Initial dataset shape:", df.shape)

# STEP 2: Clean column names
df.columns = df.columns.str.strip()

# STEP 3: Define all 16 input features and 4 target/fault categories
sensor_columns = [
    # Electrical measurements
        "Ia",
        "Ig",
        "Fg",
        "Pg",
        "Va",
        "Vg",
    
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
target_columns = ["Fault", "inverter_fault", "pv_fault", "shading_fault"]

# Verify all columns exist
required_columns = feature_columns + target_columns
missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
  raise ValueError(f"Missing required columns in dataset: {missing_columns}")

# STEP 4: Handle Invalid Values (Non-Numeric, Missing, & Infinite) across Features
print("\n========== HANDLING INVALID FEATURE VALUES ==========")

total_invalid_handled = 0

for column in feature_columns:
  # Convert values into numeric format, turning non-numeric strings into NaN
  numeric_series = pd.to_numeric(df[column], errors="coerce")

  # Replace infinite values with NaN
  numeric_series = numeric_series.replace(
      [float("inf"), float("-inf")], float("nan")
  )

  # Count invalid values (NaNs and infinities)
  invalid_count = numeric_series.isna().sum()
  total_invalid_handled += invalid_count

  # Update the column in the dataframe in-memory
  df[column] = numeric_series

  print(
      f"Feature: {column:<26} | Cleaned Invalid/Missing Values:"
      f" {invalid_count:,}"
  )

# STEP 5: Handle Invalid/Missing Target & Fault Categories
print("\n========== HANDLING INVALID TARGET & FAULT CATEGORIES ==========")

# 5.1 Drop rows where the primary classification target 'Fault' is missing or invalid
initial_rows = len(df)
df = df.dropna(subset=["Fault"])
print(
    f"Dropped {initial_rows - len(df):,} rows with missing/invalid primary 'Fault'"
    " targets."
)

# 5.2 Fill any missing values in secondary fault columns with healthy defaults
default_faults = {
    "inverter_fault": 1.0,
    "pv_fault": 2.0,
    "shading_fault": 3.0,
}

for col, default_val in default_faults.items():
  if col in df.columns:
    missing_faults = df[col].isna().sum()
    df[col] = df[col].fillna(default_val)
    print(
        f"Secondary fault column '{col}': Filled {missing_faults:,} missing"
        f" values with healthy default ({default_val})"
    )

print(
    "\nTotal invalid/missing feature values cleaned:"
    f" {total_invalid_handled:,}"
)
print("\nInvalid value handling completed successfully in-memory!")
print("Current working dataset shape:", df.shape)
print("Data is fully prepared for the next preprocessing step without saving intermediate files.")


# run this command in the terminal: python scripts_01_of_preProcessing_dataSet_01/07_invalid_values.py