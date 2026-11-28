import numpy as np
import pandas as pd

# STEP 1: Load dataset into memory (or receive from previous pipeline step)
file_path = "data/processed/merged_data_set/inverter_1_train.csv"

data = pd.read_csv(file_path)

print("Dataset loaded successfully into memory!")
print("Dataset shape:", data.shape)

# STEP 2: Clean column names
data.columns = data.columns.str.strip()

# STEP 3: Define all 16 input features (Base sensors + 9 Engineered features)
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

# Check for missing required columns
missing_columns = [col for col in feature_columns if col not in data.columns]
if missing_columns:
  raise ValueError(f"Missing required columns: {missing_columns}")

# STEP 4: Perform Outlier Handling (IQR Capping / Clipping)
print("\n========== OUTLIER HANDLING (IQR CAPPING) ==========")

for column in feature_columns:
  # Convert column into numeric values safely
  values = pd.to_numeric(data[column], errors="coerce")

  # Calculate quartiles (ignoring NaNs)
  q1 = values.quantile(0.25)
  q3 = values.quantile(0.75)
  iqr = q3 - q1

  # Calculate outlier limits using 1.5 * IQR rule
  lower_limit = q1 - 1.5 * iqr
  upper_limit = q3 + 1.5 * iqr

  # Count outliers before clipping for reporting
  outliers_count = ((values < lower_limit) | (values > upper_limit)).sum()
  percentage = (
      (outliers_count / len(values)) * 100 if len(values) > 0 else 0
  )

  # ACTUALLY HANDLE OUTLIERS: Clip values to lower and upper bounds in-memory
  data[column] = values.clip(lower=lower_limit, upper=upper_limit)

  print(
      f"Feature: {column:<26} | Clipped Outliers: {outliers_count:,}"
      f" ({percentage:.2f}%)"
  )

print("\nOutlier handling (IQR capping) completed successfully in-memory!")
print("Current working dataset shape:", data.shape)
print("Data is ready for the next pipeline step without saving intermediate files.")

# run this command in the terminal: python scripts_01_of_preProcessing_dataSet_01/06_outlier_analysis.py