# Inverter 1 Raw Data Scripts

This folder currently contains scripts to inspect the raw inverter 1 dataset
and remove exact duplicate rows. Run commands from the project root because
the scripts use relative paths.

## Setup

Activate the project virtual environment and install dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

In VS Code, select `.venv\Scripts\python.exe` using **Python: Select
Interpreter**.

## Input and output

Both scripts read:

```text
data/raw/dt2_electrical_production_inverter_1_with_faults.csv
```

`02_duplicates.py` writes the deduplicated dataset to:

```text
data/remove_duplicates/inverter_1_data_set_1/inverter_1_with_faults_removed_duplicates.csv
```

## Run order

`01_inspect.py` reports columns, types, missing values, and summary statistics,
then displays plots. `02_duplicates.py` removes exact duplicate rows and saves
the result. Run them from the project root:

```powershell
python scripts_01_of_preProcessing_inverter_01_dataSet\01_inspect.py
python scripts_01_of_preProcessing_inverter_01_dataSet\02_duplicates.py
```

The inspection script is read-only. The duplicate-removal script creates its
output directory if needed, but overwrites the output CSV when run again.

## Current limitation

There is no `03_new_feature.py` in this folder at present, so feature
engineering and rule-based fault-label generation are not done in this folder.
The duplicate-removal output is consumed by the environmental folder's
`04_merge.py`:

```text
data/remove_duplicates/inverter_1_data_set_1/inverter_1_with_faults_removed_duplicates.csv
```

Feature engineering and fault-label generation happen in
`scripts_02_of_preProcessing_enviromental_dataSet/04_new_feature.py` after the
environmental merge.
