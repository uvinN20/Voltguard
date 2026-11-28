import pandas as pd
from sklearn.impute import SimpleImputer

# STEP 1: Load training dataset into memory (or receive from split step)
file_path = "data/processed/merged_data_set/inverter_1_train.csv"

df = pd.read_csv(file_path)
df.columns = df.columns.str.strip()

print("Training dataset loaded into memory successfully!")
print("Initial training dataset shape:", df.shape)

# STEP 2: Define all expected features and target columns explicitly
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

# STEP 3: Report missing values across all features and target columns BEFORE handling
print(
    "\n========== MISSING VALUE REPORT (BEFORE HANDLING) =========="
)
all_columns_to_check = sensor_columns + target_columns
missing_report = df[all_columns_to_check].isnull().sum()

for col in all_columns_to_check:
  count = missing_report[col]
  if count > 0:
    pct = (count / len(df)) * 100
    print(f"Column '{col}': {count:,} missing ({pct:.2f}%)")

if missing_report.sum() == 0:
  print("No missing values found across any feature or target column.")

# STEP 4: Handle Missing Values In-Memory
# 4.1 Drop rows where the primary classification target 'Fault' has missing values
initial_rows = len(df)
df = df.dropna(subset=["Fault"])
print(
    f"\nDropped {initial_rows - len(df):,} rows with missing primary 'Fault'"
    " targets."
)

# 4.2 Fill any remaining missing values in the secondary fault categories with healthy defaults if needed
# (e.g., 1.0 for inverter_fault, 2.0 for pv_fault, 3.0 for shading_fault)
default_fault_values = {
    "inverter_fault": 1.0,
    "pv_fault": 2.0,
    "shading_fault": 3.0,
}
for col, default_val in default_fault_values.items():
  if col in df.columns:
    df[col] = df[col].fillna(default_val)

# 4.3 Apply Median Imputation strictly on the 16 input features
imputer = SimpleImputer(strategy="median")
df[sensor_columns] = imputer.fit_transform(df[sensor_columns])

# STEP 5: Verify missing values AFTER handling
print("\n========== MISSING VALUE VERIFICATION (AFTER HANDLING) ==========")
total_remaining_missing = df[all_columns_to_check].isnull().sum().sum()
print(f"Total remaining missing values across all columns: {total_remaining_missing}")

print(
    "\nMissing value handling completed successfully in-memory!"
)
print("Current working dataset shape:", df.shape)
print("Data is ready for the next preprocessing phase without saving intermediate files.")

# run this command in the terminal: python scripts_01_of_preProcessing_dataSet_01/05_missing_value.py