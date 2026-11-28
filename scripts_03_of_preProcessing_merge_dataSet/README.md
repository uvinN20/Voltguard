# Merged Inverter 1 Dataset Preprocessing

This folder contains scripts for splitting, cleaning, scaling, and inspecting
the merged inverter 1 and environmental dataset. Run commands from the project
root because script paths are relative to that directory.

## Setup

Activate the project environment and install dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Select `.venv\Scripts\python.exe` as the VS Code Python interpreter.

## Input and outputs

The split script expects the feature-engineered dataset produced by the
environmental preprocessing folder:

```text
data/processed/merged_data_set/new_features/inverter_1_fault_new_features.csv
```

It writes training, validation, and test CSV files under
`data/processed/merged_data_set/`:

- `inverter_1_train.csv`
- `inverter_1_validation.csv`
- `inverter_1_test.csv`

The final cleaning script writes:

```text
data/processed/merged_data_set/final_training_data_set/scalling_data_set/inverter_1_with_faults_training_cleaned_scalling_final.csv
```

## Scripts

| Script | Purpose |
| --- | --- |
| `04_split.py` | Splits the merged data into train, validation, and test sets; imputes features using statistics fit on the training split. |
| `05_missing_value.py` | Reports and handles missing data in memory; does not save the modified dataset. |
| `06_outlier_analysis.py` | Reports and caps feature outliers in memory; does not save the modified dataset. |
| `07_invalid_values.py` | Handles invalid values in memory; does not save the modified dataset. |
| `08_scalling.py` | Scales training features and saves a scaled training file and fitted scaler. |
| `09_clean_dataset.py` | Cleans, imputes, clips, and scales training data, then saves a final dataset. |
| `10_final_check.py` | Reports final dataset shape, types, missing values, and fault distribution. |
| `11_final_inspect.py` | Prints summary statistics and displays distribution plots. |

Example:

```powershell
python scripts_03_of_preProcessing_merge_dataSet\04_split.py
```

Scripts `05_missing_value.py`, `06_outlier_analysis.py`, and
`07_invalid_values.py` are standalone diagnostics/transforms. Since they only
change an in-memory DataFrame, running them as separate commands does not pass
their changes to subsequent scripts. `08_scalling.py` and `09_clean_dataset.py`
are separate alternatives that both read the training split.

## Run scripts in this folder

Run these optional diagnostics separately after `04_split.py`:

```powershell
python scripts_03_of_PreProcessing_merge_dataSet\05_missing_value.py
python scripts_03_of_PreProcessing_merge_dataSet\06_outlier_analysis.py
python scripts_03_of_PreProcessing_merge_dataSet\07_invalid_values.py
```

For the cleaned training dataset and its final checks, run:

```powershell
python scripts_03_of_preProcessing_merge_dataSet\08_scalling.py 
python scripts_03_of_PreProcessing_merge_dataSet\09_clean_dataset.py
python scripts_03_of_PreProcessing_merge_dataSet\10_final_check.py
python scripts_03_of_PreProcessing_merge_dataSet\11_final_inspect.py
```

`08_scalling.py` is an alternative to `09_clean_dataset.py`; run it separately
if you want that scaling workflow:

```powershell
python scripts_03_of_PreProcessing_merge_dataSet\08_scalling.py
```

Run these commands from the project root, in order. They prepare the inverter 1
and environmental data, create the feature-engineered dataset, and split it:

```powershell
python scripts_01_of_preProcessing_inverter_01_dataSet\02_duplicates.py
python scripts_02_of_preProcessing_enviromental_dataSet\02_duplicates.py
python scripts_02_of_preProcessing_enviromental_dataSet\03_timestamp.py
python scripts_02_of_preProcessing_enviromental_dataSet\04_merge.py
python scripts_02_of_preProcessing_enviromental_dataSet\04_new_feature.py
python scripts_03_of_PreProcessing_merge_dataSet\04_split.py
```

Copy and run only the command lines inside the code block; do not enter the
PowerShell prompt or the Markdown fence characters.

The workflow uses inverter 1 and environmental measurements only. The
environmental preprocessing step summarizes measurements into non-overlapping
seven-second intervals, and both preprocessing stages exchange CSV files. The
merge matches by timestamp using a backward as-of join, not by row number, so
the input datasets do not need equal row counts. An environmental interval is
used only when it starts less than seven seconds before the inverter timestamp;
otherwise its values remain missing in the merged data.

## Known issues

- `08_scalling.py` writes to `data/processed/data_set_2/scaled/` and names its
  output `dt2_inverter_1_train_scaled.csv`, rather than using this folder's
  `merge_data_set` output location.
- `09_clean_dataset.py` independently performs outlier clipping, imputation,
  and scaling; it does not consume output from scripts `05` through `08`.
- If `09_clean_dataset.py` reports `PermissionError` while saving, close the
  output CSV in Excel or another program and rerun the script.
