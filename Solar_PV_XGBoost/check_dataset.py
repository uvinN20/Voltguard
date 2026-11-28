import pandas as pd
from pathlib import Path

print("===== SOLAR PV DATASET VERIFICATION =====")

# Find CSV files inside project folders
root = Path(__file__).resolve().parent

file_names = ["train.csv", "validation.csv", "test.csv"]

for name in file_names:
    matches = list(root.rglob(name))

    if not matches:
        print(f"\nERROR: {name} not found!")
        continue

    path = matches[0]

    print(f"\n===== {name} =====")
    print("File location:", path)

    # Read column names only
    columns = pd.read_csv(path, nrows=0).columns

    print("Total columns:", len(columns))
    print("Column names:", columns.tolist())

    # Load only target column to save memory
    target = pd.read_csv(path, usecols=["inverter_fault"])

    print("Total records:", len(target))

    print("\nClass Distribution:")
    print(target["inverter_fault"].value_counts().sort_index())

    print("Missing target values:", target["inverter_fault"].isna().sum())

print("\n===== VERIFICATION COMPLETE =====")
