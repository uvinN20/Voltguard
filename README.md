# Voltguard

**Machine learning for solar PV fault and shading diagnosis**

Voltguard explores how electrical and weather measurements from a rooftop photovoltaic system can help classify normal operation and shading-related conditions. This repository currently contains the data-scaling workflow and preliminary model comparison for the supplied Inverter 1 dataset.

## Project goals

The project proposal describes a broader diagnostic workflow:

- Classify normal operation and supported shading conditions from PV measurements.
- Compare classical machine-learning models using per-class and class-balanced metrics.
- Investigate unusual operating patterns and estimate healthy AC power to help assess possible losses.
- Present measurements and model outputs in a simple offline dashboard.

The anomaly-detection, healthy-power regression, and dashboard items are project goals. They are not implemented in the current repository branch.

## Current repository contents

The `scaling/` directory contains:

- `scale_dataset.py` to select 26 input features, split the records in file order, impute missing feature values with training medians, and standardize features using training means and standard deviations.
- `train_fault_baseline.py` to train and evaluate Gaussian Naive Bayes models.
- `compare_fault_models.py` to compare Logistic Regression with the saved Gaussian Naive Bayes results on the same validation and test subsets.
- A requirements file, methodology, preliminary comparison metrics, and fault-code error analysis.

A data row can have faults in more than one subsystem. The workflow therefore models the three target columns separately.

| Target | Classes included |
| --- | --- |
| Inverter | `1.0`, `1.2`, `1.3` |
| PV | `2.0`, `2.1`, `2.2`, `2.3` |
| Shading | `3.0`, `3.1`, `3.2` |

Inverter codes `1.1` and `1.4` are outside the selected classification scope. They are excluded from inverter training and evaluation. Other targets use their own eligibility masks.

## Dataset

The proposal identifies the rooftop PV dataset published by Graillet et al. on Zenodo (DOI [10.5281/zenodo.7157424](https://doi.org/10.5281/zenodo.7157424)). The current workflow expects the prepared Inverter 1 CSV below, with 1,393,320 records:

`inverter_1_with_faults_training_cleaned_scalling_final.csv`

Place that CSV in the repository root before running the scripts. The dataset is not stored in this repository. The cleaned CSV's earlier preprocessing and scaling history has not been verified.

## Run the workflow

Use Python 3.10 or newer. Open a terminal at the repository root and run:

```bash
cd scaling
python -m pip install -r requirements.txt
python scale_dataset.py
python train_fault_baseline.py
python compare_fault_models.py
```

The scripts write generated data, predictions, and metrics locally:

- `scaling/scaling_output/` stores train, validation, and test arrays plus the fitted scaling parameters and label audit.
- `scaling/baseline_output/` stores the Naive Bayes model, predictions, and metrics.
- `scaling/model_comparison/` stores the comparison table and detailed metrics.

These generated outputs are excluded from version control. Re-running the workflow requires the CSV in the expected location.

## Preliminary model results

The following results use the same test records and target-specific label masks. Logistic Regression class weights were selected per target using validation macro-F1. `None` was selected for all three targets.

| Target | Model | Accuracy | Balanced accuracy | Macro-F1 |
| --- | --- | ---: | ---: | ---: |
| Inverter | Gaussian Naive Bayes | 76.58% | 78.28% | 0.642 |
| Inverter | Logistic Regression | 90.41% | 76.86% | 0.796 |
| PV | Gaussian Naive Bayes | 88.76% | 86.69% | 0.813 |
| PV | Logistic Regression | 93.89% | 90.41% | 0.914 |
| Shading | Gaussian Naive Bayes | 81.85% | 91.56% | 0.786 |
| Shading | Logistic Regression | 92.49% | 89.59% | 0.900 |

Macro-F1 is the unweighted average of the per-class F1 scores. Balanced accuracy averages recall across classes. The fault-code error analysis shows that overall scores can hide weaker recall for a particular code. For example, Logistic Regression detects fewer inverter `1.3` and shading `3.2` rows than Gaussian Naive Bayes in this test.

## Evaluation limits

The current split uses the first 60% of rows for training, the next 20% for validation, and the final 20% for testing. The supplied CSV has no timestamp or fault-event identifier, so this split cannot verify that readings from the same event remain together. Treat these scores as preliminary, not as a confirmed event-based evaluation.

The additional standardization in this workflow is fitted on the training subset and then applied to validation and test. Since the supplied CSV is named as a scaled file and its earlier processing is undocumented, the original scaling history and fit population remain unknown.

## Reports

- [Scaling methodology](scaling/Scaling_Methodology.txt)
- [Fault-code error analysis](scaling/Fault_Code_Error_Analysis.txt)
- [Comparison metrics CSV](scaling/comparison.csv)
- [Detailed comparison metrics](scaling/comparison.json)
