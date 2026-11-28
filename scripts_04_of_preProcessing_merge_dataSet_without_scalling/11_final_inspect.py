import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# STEP 1: Load the feature-engineered or cleaned dataset (NOT the raw file)
file_path = "data/processed/merged_data_set/final_training_data_set/Non_scalling_data_set/inverter_1_with_faults_training_cleaned_non_scalling_final.csv"
data = pd.read_csv(file_path)

print("Dataset loaded successfully!")

# STEP 2: Clean column names to prevent matching errors
data.columns = data.columns.str.strip()

# STEP 3: Display dataset shape
print("\nDATASET SHAPE")
print(data.shape)
print("Total rows:", data.shape[0])
print("Total columns:", data.shape[1])

# STEP 4: Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum().sum())

# STEP 5: Statistical information
print("\nSTATISTICAL SUMMARY")
print(data.describe(include="all"))

# ==========================================
# STEP 6: Visualize Data Distribution (EDA)
# ==========================================
print("\nGenerating data distribution plots...")

# Set seaborn theme for cleaner plots
sns.set_theme(style="whitegrid")

# ==========================================
# Target Variable Distributions (Count Plots)
# ==========================================
target_columns = ["Fault", "inverter_fault", "pv_fault", "shading_fault"]

for target in target_columns:
  if target in data.columns:
    plt.figure(figsize=(8, 5))
    sns.countplot(x=target, data=data, palette="viridis")
    plt.title(
        f"Distribution of Target Variable: {target}",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel(target, fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
  else:
    print(f"Warning: Target column '{target}' not found in dataset. Skipping...")

# 2. Numerical Features Distribution - Histograms with KDE curves
numerical_cols = [
    "Ia",
    "Ig",
    "Eg",
    "Fg",
    "Pg",
    "Va",
    "Vg",
    "P_DC",
    "Conversion_Ratio",
    "DC_AC_Difference",
    "AC_Apparent_Power_Ratio",
    "Power_Step",
    "PV_Voltage_Step",
    "PV_Current_Step",
    "Trailing_Mean_AC_Power",
    "Trailing_AC_Variability",
]

# Loop through each numerical feature to create a separate graph
for col in numerical_cols:
  if col not in data.columns:
    print(f"Warning: Column '{col}' not found in dataset. Skipping...")
    continue

  plt.figure(figsize=(8, 5))

  # 1. Plot histogram with KDE
  sns.histplot(data[col], kde=True, bins=30, color="blue")

  # 2. Calculate min, max, and average values
  min_val = data[col].min()
  max_val = data[col].max()
  mean_val = data[col].mean()

  # 3. Create a text box on the graph showing Min, Mean, and Max
  stats_text = (
      f"Min: {min_val:.2f}\nMean (Avg): {mean_val:.2f}\nMax: {max_val:.2f}"
  )
  plt.gca().text(
      0.95,
      0.95,
      stats_text,
      transform=plt.gca().transAxes,
      fontsize=11,
      verticalalignment="top",
      horizontalalignment="right",
      bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.8),
  )

  # 4. Set Titles and Axis Names
  plt.title(f"Distribution of {col}", fontsize=14, fontweight="bold")
  plt.xlabel(col, fontsize=12)
  plt.ylabel("Frequency / Density", fontsize=12)

  plt.tight_layout()
  plt.show()

print("All individual parameter distribution plots generated successfully!")

# Run this command in the terminal:
# python scripts_01_of_preProcessing_dataSet_01/11_final_inspect.py