import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# STEP 1: Load the entire dataset
file_path = "data/raw/dt2_electrical_production_inverter_1_with_faults.csv"
data = pd.read_csv(file_path)

print("Dataset loaded successfully!")

# STEP 2: Display first five records
print("\nFIRST FIVE RECORDS")
print(data.head())

# STEP 3: Display column names
print("\nCOLUMN NAMES")
print(data.columns.tolist())

# STEP 4: Display data types
print("\nDATA TYPES")
print(data.dtypes)

# STEP 5: Display dataset shape
print("\nDATASET SHAPE")
print(data.shape)
print("Total rows:", data.shape[0])
print("Total columns:", data.shape[1])

# STEP 6: Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# STEP 7: Display first 10 records
print("\nFIRST 10 RECORDS")
print(data.head(10))

# STEP 8: Statistical information
print("\nSTATISTICAL SUMMARY")
print(data.describe(include="all"))

print("\nDataset inspection completed successfully!")

# ==========================================
# STEP 9: Visualize Data Distribution (EDA)
# ==========================================
print("\nGenerating data distribution plots...")

# Set seaborn theme for cleaner plots
sns.set_theme(style="whitegrid")

# 1. Target Variable Distribution (Fault) - Count Plot
plt.figure(figsize=(8, 5))
sns.countplot(x="Fault", data=data)
plt.title("Distribution of Faults (Target Variable)")
plt.xlabel("Fault Category")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 2. Numerical Features Distribution - Histograms with KDE curves
# Assuming 'data' is already loaded and 'numerical_cols' is defined
numerical_cols = ["Ia", "Ig", "Eg", "Fg", "Pg", "Va", "Vg"]

# Set seaborn theme for cleaner plots
sns.set_theme(style="whitegrid")

# Loop through each numerical feature to create a separate graph
for col in numerical_cols:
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

# run this command in the terminal: python scripts_01_of_preProcessing_dataSet_01/01_inspect.py
