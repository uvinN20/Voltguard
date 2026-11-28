import os
import pandas as pd

# STEP 1: Load the entire dataset
input_file = "data/raw/dt2_electrical_production_inverter_1_with_faults.csv"

output_file = (
    "data/remove_duplicates/inverter_1_data_set_1/"
    "inverter_1_with_faults_removed_duplicates.csv"
)

df = pd.read_csv(input_file)

print("Dataset loaded successfully!")
print("Initial dataset shape:", df.shape)

# STEP 2: Clean column names
df.columns = df.columns.str.strip()

# STEP 3: FIND DUPLICATES (Inspect them first)
print("\n========== FINDING DUPLICATE RECORDS ==========")
total_duplicates = df.duplicated().sum()
print(f"Total duplicate rows found: {total_duplicates:,}")

if total_duplicates > 0:
  # Display a sample of the duplicate rows so you can inspect them
  duplicate_rows = df[df.duplicated(keep=False)]
  print("\nSample of duplicate rows found in the dataset:")
  print(duplicate_rows.head(10))
else:
  print("No duplicate rows found in this dataset.")

# STEP 4: REMOVE DUPLICATES
print("\n========== REMOVING DUPLICATE RECORDS ==========")
initial_rows = len(df)

# Drop the duplicates
df = df.drop_duplicates()

final_rows = len(df)
removed_count = initial_rows - final_rows

print(f"Rows before removal: {initial_rows:,}")
print(f"Rows after removal: {final_rows:,}")
print(f"Successfully removed {removed_count:,} duplicate rows.")

# STEP 5: SAVE THE CLEANED DATASET
# Automatically create the output directory if it doesn't exist yet
os.makedirs(os.path.dirname(output_file), exist_ok=True)

# Save the cleaned dataset without duplicates
df.to_csv(output_file, index=False)

print(f"\nCleaned dataset saved successfully to: {output_file}")
print("Duplicate inspection and removal completed successfully!")


# run this command in the terminal: python scripts_01_of_preProcessing_inverter_01_dataSet/02_duplicates.py