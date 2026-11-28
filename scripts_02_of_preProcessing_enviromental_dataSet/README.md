# Environmental and Merged Dataset Scripts

This folder contains scripts to inspect and deduplicate environmental
measurements, calculate rolling means, merge with inverter data, and engineer
features. Run commands from the project root because paths are relative.

## Setup

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`duckdb` is included in `requirements.txt` for `03_timestamp.py` and
`04_merge.py`. Select `.venv\Scripts\python.exe` as the VS Code Python
interpreter.

## Scripts and outputs

| Script | Purpose and output |
| --- | --- |
| `01_inspect.py` | Inspects the raw environmental CSV and displays plots. |
| `02_duplicates.py` | Removes exact duplicate rows; writes `data/remove_duplicates/environmental_data_set/environmental_measurements_removed_duplicates.csv`. |
| `03_timestamp.py` | Validates timestamps and calculates seven-second rolling means/counts; writes CSV data to `data/processed/environmental_data_set/environmental_measurements_7s_mean.csv`. |
| `04_merge.py` | Joins inverter 1 and environmental data, including raw environmental readings; writes a CSV to `data/processed/merged_data_set/inverter_1_environmental_merged.csv`. |
| `04_new_feature.py` | Adds electrical, temporal, and environmental features plus fault labels; writes `data/processed/merged_data_set/new_features/inverter_1_fault_new_features.csv`. |

Both scripts use CSV files. `04_merge.py` reads the environmental CSV produced
by `03_timestamp.py` and writes a merged CSV for `04_new_feature.py`.

## Raw environmental input

`01_inspect.py` and `02_duplicates.py` use:

```text
data/raw/dt1_solar_and_meteorological_measurement.csv
```

This matches the raw CSV currently in `data/raw/`. From the project root, run:

```powershell
python scripts_02_of_preProcessing_enviromental_dataSet\01_inspect.py
python scripts_02_of_preProcessing_enviromental_dataSet\02_duplicates.py
python scripts_02_of_preProcessing_enviromental_dataSet\03_timestamp.py
```

## Merge and feature-engineering

Before merging, create the inverter 1 deduplicated file required by
`04_merge.py`:

```text
data/remove_duplicates/inverter_1_data_set_1/inverter_1_with_faults_removed_duplicates.csv
```

Run its producer from the project root:

```powershell
python scripts_01_of_preProcessing_inverter_01_dataSet\02_duplicates.py
```

Then run the inverter 1/environmental merge and feature engineering in order:

```powershell
python scripts_02_of_preProcessing_enviromental_dataSet\04_merge.py
python scripts_02_of_preProcessing_enviromental_dataSet\04_new_feature.py
```

The merge uses inverter 1 and environmental data only. It adds the raw
`GTI`, `DTI`, `TA`, and `TPV` columns required by `04_new_feature.py`; no
inverter 2 dataset is involved.

## Data assumptions

`03_timestamp.py` stops if timestamps are invalid or duplicated. Its rolling
window spans the current timestamp and the preceding six seconds.
`04_merge.py` uses a backward as-of match and only accepts environmental
readings up to one second older than an inverter timestamp.
