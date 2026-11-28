<<<<<<< HEAD
# Voltguard
Machine learning for classifying normal and shading conditions in rooftop solar PV data, comparing classical models, and estimating expected healthy AC power from electrical and weather measurements.
=======
# Electrical Fault ML

This project contains Python scripts for inspecting and preprocessing inverter
and environmental time-series datasets, engineering features, deriving fault
labels, and preparing training datasets.

## Project layout

- `data/raw/` — source CSV files and the source notebook.
- `data/remove_duplicates/` — deduplicated intermediate datasets.
- `data/processed/` — engineered, merged, split, and cleaned datasets.
- `reports/` — space for generated reports.
- `scripts_01_of_preProcessing_inverter_01_dataSet/` — inverter 1 inspection
  and duplicate removal.
- `scripts_02_of_preProcessing_enviromental_dataSet/` — environmental data
  inspection, duplicate removal, timestamp aggregation, merging, and feature
  engineering.
- `scripts_03_of_preProcessing_merge_dataSet/` — inverter 1 merged-data
  splitting and scaled-data preparation.
- `scripts_04_of_preProcessing_merge_dataSet_without_scalling/` — alternate
  merged-data preparation scripts.
- `scripts_05_of_preProcessing_merge_inverter_2__dataSet/` — inverter 2
  inspection, feature engineering, splitting, and cleaning.

## Setup

Run commands from the project root so the scripts' relative data paths resolve.
In PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

In VS Code, select `.venv\Scripts\python.exe` using **Python: Select
Interpreter**. This ensures the terminal and editor use the same environment.

## Running scripts

Run a script from the project root, for example:

```powershell
python scripts_01_of_preProcessing_inverter_01_dataSet\01_inspect.py
```

The scripts are individual programs, not a single orchestrated pipeline. Some
scripts create files consumed by later scripts; run them in their numbered
order after confirming the preceding output exists. Scripts `05_missing_value.py`,
`06_outlier_analysis.py`, and `07_invalid_values.py` only modify data in memory
and do not save their results. Running them as separate commands does not pass
those changes to the next script.

## Audit notes

An earlier audit parsed 32 scripts without syntax errors. Since then, the
environmental inspection and duplicate-removal scripts have been updated to
use the actual raw filename, and `duckdb==2.0.1` has been added to
`requirements.txt`. The processing scripts have not yet been rerun after these
fixes.

The current inverter 1/environmental workflow merges those two datasets only.
The environmental merge writes a CSV with the raw environmental columns
required by its feature-engineering step. The timestamp-aggregation and merge
steps both use CSV format.

The following other workflow issues remain:

1. The folder named `scripts_04_of_preProcessing_merge_dataSet_without_scalling`
   contains a `09_clean_dataset.py` script that applies `StandardScaler`; its
   output directory name says `Non_scalling_data_set` even though the features
   are scaled.
2. The two `08_scalling.py` scripts save to the same scaled-data directory and
   use the output name `dt2_inverter_1_train_scaled.csv`. This is misleading
   for the inverter 2 script and can cause the outputs and saved scaler to
   overwrite one another.
3. The inverter 2 feature script writes into a `data/processed/` subfolder
   without first creating that output directory. A fresh checkout may fail at
   `to_csv()` if the folder does not already exist.
4. The inverter 2 split script stratifies on combined fault-label
   combinations without pooling rare combinations. `train_test_split()` can
   fail if a combination has too few rows.

The raw datasets must be present at the paths expected by each script. The
repository's current raw data includes files for environmental measurements,
inverter 1, and inverter 2; generated intermediate datasets are required for
later stages.
>>>>>>> b58acc4 (Add preprocessing scripts for dataset cleaning and inspection)
