
import pandas as pd

# STEP 1: Load the complete cleaned dataset

file_path = "data/processed/merged_data_set/final_training_data_set/Non_scalling_data_set/inverter_1_with_faults_training_cleaned_non_scalling_final.csv"

data = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Total records:", len(data))


# STEP 2: Display cleaned dataset

print("\n========== CLEANED DATASET ==========")

print(data.head())


# STEP 3: Check data types

print("\n========== DATA TYPES ==========")

print(data.dtypes)


# STEP 4: Check missing values

print("\n========== MISSING VALUES ==========")

print(data.isnull().sum())

print("\nTotal missing values:", data.isnull().sum().sum())

# STEP 5: Check primary fault distribution
print("\n========== FAULT DISTRIBUTION ==========")
print(data["Fault"].value_counts(dropna=False))

# STEP 6: Display complete dataset shape

print("\n========== DATASET SHAPE ==========")

print("Rows:", data.shape[0])

print("Columns:", data.shape[1])

print("Dataset shape:", data.shape)


# STEP 7: Final verification

print("\n========== FINAL CHECK ==========")

if data.isnull().sum().sum() == 0:
    print("No missing values found!")
else:
    print("Missing values are still present.")

print("\nFinal dataset verification completed successfully!")


# run this command in the terminal: python scripts_01_of_preProcessing_dataSet_01/10_final_check.py