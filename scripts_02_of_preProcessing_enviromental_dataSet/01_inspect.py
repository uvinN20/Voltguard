import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# STEP 1: Load the entire dataset
file_path = "data/raw/dt1_solar_and_meteorological_measurement.csv"
data = pd.read_csv(file_path)

print("Dataset loaded successfully!")

# ==========================================
# STEP 2: Display first five records
# ==========================================

print("\nFIRST FIVE RECORDS")
print(data.head())

# ==========================================
# STEP 3: Display column names
# ==========================================

print("\nCOLUMN NAMES")
print(data.columns.tolist())

# ==========================================
# STEP 4: Display data types
# ==========================================

print("\nDATA TYPES")
print(data.dtypes)

# ==========================================
# STEP 5: Display dataset shape
# ==========================================

print("\nDATASET SHAPE")
print(data.shape)

print("Total rows:", data.shape[0])
print("Total columns:", data.shape[1])

# ==========================================
# STEP 6: Check missing values
# ==========================================

print("\nMISSING VALUES")
print(data.isnull().sum())

print("\nTOTAL MISSING VALUES:", data.isnull().sum().sum())

# ==========================================
# STEP 7: Check duplicate records
# ==========================================

print("\nDUPLICATE RECORDS")

duplicate_count = data.duplicated().sum()

print("Total duplicate records:", duplicate_count)

# ==========================================
# STEP 8: Display first 10 records
# ==========================================

print("\nFIRST 10 RECORDS")
print(data.head(10))

# ==========================================
# STEP 9: Statistical information
# ==========================================

print("\nSTATISTICAL SUMMARY")
print(data.describe(include="all"))

# ==========================================
# STEP 10: Visualize Data Distribution (EDA)
# ==========================================

print("\nGenerating data distribution plots...")

# Set visualization theme
sns.set_theme(style="whitegrid")

# Numerical features selected for analysis
numerical_cols = ["DTI", "GTI", "TA", "TPV"]

# Check whether the required columns exist
missing_columns = [
    col for col in numerical_cols if col not in data.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns are missing from dataset: {missing_columns}"
    )

# Convert selected columns to numeric if necessary
for col in numerical_cols:
    data[col] = pd.to_numeric(data[col], errors="coerce")

# Generate separate distribution plots
for col in numerical_cols:

    # Remove missing and infinite values
    column_data = data[col].replace(
        [float("inf"), float("-inf")], pd.NA
    ).dropna()

    if column_data.empty:
        print(f"Skipping {col}: No valid numerical values.")
        continue

    # Create figure
    plt.figure(figsize=(8, 5))

    # Histogram with KDE
    sns.histplot(
        column_data,
        kde=True,
        bins=30,
        color="blue"
    )

    # Calculate statistical values
    min_val = column_data.min()
    max_val = column_data.max()
    mean_val = column_data.mean()

    # Statistical information
    stats_text = (
        f"Min: {min_val:.2f}\n"
        f"Mean: {mean_val:.2f}\n"
        f"Max: {max_val:.2f}"
    )

    # Display statistics inside the graph
    plt.gca().text(
        0.95,
        0.95,
        stats_text,
        transform=plt.gca().transAxes,
        fontsize=11,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white",
            alpha=0.8
        )
    )

    # Graph titles and labels
    plt.title(
        f"Distribution of {col}",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel(col, fontsize=12)
    plt.ylabel("Frequency", fontsize=12)

    plt.tight_layout()
    plt.show()

print("\nAll individual parameter distribution plots generated successfully!")

# ==========================================
# END OF DATASET INSPECTION
# ==========================================

print("\nDataset inspection completed successfully!")

# run this command in the terminal: python scripts_02_of_preProcessing_enviromental_dataSet/01_inspect.py
