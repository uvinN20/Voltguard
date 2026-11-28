import os
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# STEP 1: Define input and output files
input_file = "data/processed/merged_data_set/inverter_1_train.csv"

output_file = (
    "data/processed/merged_data_set/final_training_data_set/scalling_data_set/"
    "inverter_1_with_faults_training_cleaned_scalling_final.csv"
)

# STEP 2: Define required sensor and target columns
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

target_columns = ["Fault", "inverter_fault", "pv_fault", "shading_fault"]

required_columns = target_columns + sensor_columns

# STEP 3: Create output directory
os.makedirs(os.path.dirname(output_file), exist_ok=True)

# STEP 4: Load the training dataset
df = pd.read_csv(input_file)

print("Dataset loaded successfully!")
print("Original dataset shape:", df.shape)

# STEP 5: Clean column names
df.columns = df.columns.str.strip()

# STEP 6: Verify required columns
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
  raise ValueError(
      f"Missing required columns: {missing_columns}. "
      f"Actual columns: {df.columns.tolist()}"
  )

# STEP 7: Convert sensor columns into numeric values
for column in sensor_columns:
  df[column] = pd.to_numeric(df[column], errors="coerce")

# STEP 8: Replace infinite values with NaN
df[sensor_columns] = df[sensor_columns].replace([np.inf, -np.inf], np.nan)

# Fill any missing secondary fault categories with healthy defaults
default_faults = {
    "inverter_fault": 1.0,
    "pv_fault": 2.0,
    "shading_fault": 3.0,
}
for col, default_val in default_faults.items():
  if col in df.columns:
    df[col] = df[col].fillna(default_val)

# STEP 10: Outlier handling via IQR Capping (Clipping)
for col in sensor_columns:
  q1 = df[col].quantile(0.25)
  q3 = df[col].quantile(0.75)
  iqr = q3 - q1
  lower = q1 - 1.5 * iqr
  upper = q3 + 1.5 * iqr
  df[col] = df[col].clip(lower=lower, upper=upper)

# STEP 11: Missing value imputation (Median strategy)
imputer = SimpleImputer(strategy="median")
df[sensor_columns] = imputer.fit_transform(df[sensor_columns])

# STEP 12: Feature Scaling / Standardization (StandardScaler)
scaler = StandardScaler()
df[sensor_columns] = scaler.fit_transform(df[sensor_columns])

# STEP 13: Keep useful columns (Optional Time + Sensors + All Target Categories)
optional_time = ["time"] if "time" in df.columns else []
keep_columns = optional_time + sensor_columns + target_columns

df = df[keep_columns]

# STEP 14: Remove duplicate records
duplicates = df.duplicated().sum()
df = df.drop_duplicates()

# STEP 15: Save finalized cleaned training dataset
try:
  df.to_csv(output_file, index=False)
except PermissionError as exc:
  raise PermissionError(
      f"Cannot write to '{output_file}'. Close the file if it is open in "
      "Excel or another program, then rerun the script."
  ) from exc

# STEP 16: Display final results
print("\n========== CLEANING COMPLETED ==========")
print("Duplicate records removed:", duplicates)
print("Cleaned training dataset shape:", df.shape)

print("\nMissing sensor values after cleaning:")
print(df[sensor_columns].isnull().sum().sum())

print("\nOutput file saved to:", output_file)
print("\nAll training dataset records processed and saved successfully!")

# Run this command in the terminal:
# python scripts_01_of_preProcessing_dataSet_01/09_clean_dataset.py