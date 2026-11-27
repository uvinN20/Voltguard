# Voltguard scaling contribution

This folder contains the feature-scaling workflow, a Gaussian Naive Bayes baseline, a Logistic Regression comparison, and the corresponding methodology and preliminary results.

## Run locally

Keep the source CSV in the repository root with this filename:

`inverter_1_with_faults_training_cleaned_scalling_final.csv`

From a terminal opened in this `scaling` folder, install the dependencies with `python -m pip install -r requirements.txt`, then run:

```text
python scale_dataset.py
python train_fault_baseline.py
python compare_fault_models.py
```

The scripts create `scaling_output/`, `baseline_output/`, and `model_comparison/` locally. Those generated datasets and predictions are excluded from this branch. The source CSV, ZIP archive, virtual environment, and installed packages are also excluded.

The split is provisional and follows CSV row order. The CSV has no timestamp or event identifier, so independent event separation has not been verified. The source file's earlier preprocessing and scaling history is also undocumented. Treat the reported metrics as preliminary.

Inverter classification uses codes 1.0, 1.2, and 1.3. Codes 1.1 and 1.4 are omitted from inverter training and evaluation. PV uses 2.0, 2.1, 2.2, and 2.3. Shading uses 3.0, 3.1, and 3.2.
