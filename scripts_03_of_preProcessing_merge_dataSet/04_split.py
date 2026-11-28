import os
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

# STEP 1: Load the feature-engineered and fault-diagnosed dataset
file_path = (
    "data/processed/merged_data_set/new_features/"
    "inverter_1_fault_new_features.csv"
)

df = pd.read_csv(file_path)
df.columns = df.columns.str.strip()

print("Feature-engineered dataset loaded successfully!")
print("Dataset shape before cleaning:", df.shape)

# Remove rows with missing target values
initial_len = len(df)
df = df.dropna(subset=["Fault", "inverter_fault", "pv_fault", "shading_fault"])
print(f"Dropped {initial_len - len(df)} rows with missing target values.")
print("Dataset shape after cleaning:", df.shape)


# STEP 2: Define input features and multiple target columns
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

required_columns = sensor_columns + target_columns
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
  raise ValueError(f"Missing columns: {missing_columns}")

X = df[sensor_columns]
y = df[target_columns]

print("\nInput features count:", len(sensor_columns))
print("Target variables:", target_columns)

stratify_labels = pd.Series(
    pd.factorize(pd.MultiIndex.from_frame(y))[0],
    index=y.index,
)
# Pool rare target combinations so each group can appear in all three splits.
minimum_joint_class_count = 7
joint_class_counts = stratify_labels.value_counts()
rare_joint_classes = joint_class_counts[
    joint_class_counts < minimum_joint_class_count
].index
stratify_labels = stratify_labels.mask(
    stratify_labels.isin(rare_joint_classes), -1
)

# STEP 3: Split dataset into training (70%) and temporary (30%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=stratify_labels
)


# STEP 4: Split temporary dataset into validation (15%) and testing (15%)
temp_stratify_labels = stratify_labels.loc[y_temp.index]

X_validation, X_test, y_validation, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=temp_stratify_labels,
)


# STEP 5: Display dataset split information
total_records = len(df)

print("\n========== DATASET SPLIT ==========")
print(
    "Training records:",
    len(X_train),
    f"({len(X_train) / total_records * 100:.2f}%)",
)
print(
    "Validation records:",
    len(X_validation),
    f"({len(X_validation) / total_records * 100:.2f}%)",
)
print(
    "Testing records:",
    len(X_test),
    f"({len(X_test) / total_records * 100:.2f}%)",
)


# STEP 6: Handle missing values using median imputation (Fit on Train only)
imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train)
X_validation_imputed = imputer.transform(X_validation)
X_test_imputed = imputer.transform(X_test)

print("\nMissing values handled successfully!")


# STEP 7: Create training dataset
train_data = pd.DataFrame(X_train_imputed, columns=sensor_columns)
train_data = pd.concat(
    [train_data, y_train.reset_index(drop=True)], axis=1
)


# STEP 8: Create validation dataset
validation_data = pd.DataFrame(X_validation_imputed, columns=sensor_columns)
validation_data = pd.concat(
    [validation_data, y_validation.reset_index(drop=True)], axis=1
)


# STEP 9: Create testing dataset
test_data = pd.DataFrame(X_test_imputed, columns=sensor_columns)
test_data = pd.concat([test_data, y_test.reset_index(drop=True)], axis=1)


# STEP 10: Save datasets separately
os.makedirs("data/processed/merged_data_set", exist_ok=True)

train_file = "data/processed/merged_data_set/inverter_1_train.csv"
validation_file = "data/processed/merged_data_set/inverter_1_validation.csv"
test_file = "data/processed/merged_data_set/inverter_1_test.csv"

train_data.to_csv(train_file, index=False)
validation_data.to_csv(validation_file, index=False)
test_data.to_csv(test_file, index=False)


# STEP 11: Display final dataset information
print("\n========== PREPROCESSING COMPLETED ==========")
print("Training dataset shape:", train_data.shape)
print("Validation dataset shape:", validation_data.shape)
print("Testing dataset shape:", test_data.shape)

print("\nTraining dataset saved:", train_file)
print("Validation dataset saved:", validation_file)
print("Testing dataset saved:", test_file)


# STEP 13: Verify missing values after imputation
print("\n========== MISSING VALUE VERIFICATION ==========")
print("Training missing values:\n", train_data.isnull().sum().sum())
print("Validation missing values:\n", validation_data.isnull().sum().sum())
print("Testing missing values:\n", test_data.isnull().sum().sum())

print("\nAll preprocessing steps completed successfully!")


# run this command in the terminal: python scripts_01_of_preProcessing_dataSet_01/04_split.py
