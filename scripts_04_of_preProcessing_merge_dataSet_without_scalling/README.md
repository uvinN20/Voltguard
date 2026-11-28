# Inverter 1 Training Data Cleaning

This folder contains scripts for checking and cleaning the inverter 1 training
split. Run commands from the project root because the scripts use paths
relative to it.

## Setup

Activate the virtual environment and install the project dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Input data

The scripts expect the training split created by
`scripts_03_of_PreProcessing_merge_dataSet\04_split.py`:

```text
data/processed/merged_data_set/inverter_1_train.csv
```

Create the split first:

```powershell
python scripts_03_of_PreProcessing_merge_dataSet\04_split.py
```

## Scripts

| Script | Purpose | Saves changes? |
| --- | --- | --- |
| `05_missing_value.py` | Reports missing data, drops rows without `Fault`, fills missing secondary fault labels with healthy defaults, and median-imputes sensor features. | No; changes are in memory only. |
| `06_outlier_analysis.py` | Reports and clips sensor-feature outliers using the 1.5 x IQR limits. | No; changes are in memory only. |
| `07_invalid_values.py` | Converts sensor features to numeric values and changes infinities or invalid values to missing values; drops rows without `Fault` and fills missing secondary fault labels. | No; changes are in memory only. |
| `09_clean_dataset.py` | Cleans sensor values, clips outliers, median-imputes, standardizes sensor features, removes duplicate rows, and saves the result. | Yes. |
| `10_final_check.py` | Checks the cleaned file's shape, types, missing values, and `Fault` distribution. | No. |
| `11_final_inspect.py` | Prints descriptive statistics and displays fault and sensor-feature distribution plots. | No. |

The folder name contains `without_scalling`, and the output filename contains
`non_scalling`, but `09_clean_dataset.py` applies `StandardScaler`. Its saved
sensor features are standardized.

## Run commands

The diagnostic scripts each reload the original training split. Their
in-memory changes are not passed to one another or to `09_clean_dataset.py`.
Run any diagnostics you need separately:

```powershell
python scripts_04_of_preProcessing_merge_dataSet_without_scalling\05_missing_value.py
python scripts_04_of_preProcessing_merge_dataSet_without_scalling\06_outlier_analysis.py
python scripts_04_of_preProcessing_merge_dataSet_without_scalling\07_invalid_values.py
```

To create and inspect the cleaned training file, run these commands in order:

```powershell
python scripts_04_of_preProcessing_merge_dataSet_without_scalling\09_clean_dataset.py
python scripts_04_of_preProcessing_merge_dataSet_without_scalling\10_final_check.py
python scripts_04_of_preProcessing_merge_dataSet_without_scalling\11_final_inspect.py
```

The cleaning script writes:

```text
data/processed/merged_data_set/final_training_data_set/Non_scalling_data_set/inverter_1_with_faults_training_cleaned_non_scalling_final.csv
```

`11_final_inspect.py` opens plots interactively; close each plot window to
continue through the remaining plots.
