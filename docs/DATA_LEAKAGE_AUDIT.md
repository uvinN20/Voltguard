# Voltguard data leakage audit

## Binary detector: reproduced, not retrained on the test dates

- The checksum-matched dt2 data contains 1,809,811 unique timestamps. Training
  uses dates before March 2022, the alarm cutoff uses labeled Normal rows in
  March, and the April–May test is scored after fitting and calibration.
  No labeled shading event crosses a split. Later dates contain only labeled
  Normal readings, so they cannot validate fault detection.
- Input columns are limited to six measured electrical signals and four
  backward differences. Fault label, event ID, date and split are not features.
  Runs reject duplicate timestamps and reset causal history across splits.
  Normal-row sampling and the median imputer use training data only.
- A clean run from dt2 regenerated the same frozen model SHA-256 and all four
  confusion matrices. On April–May, accuracy was **97.87%**, shading recall
  **77.72%**, and balanced accuracy **88.06%**. Always Normal was **97.47%**
  accurate and detected zero shading rows. No test metric is required to pass
  before the reproduction command can write the results.
- This verifies separation of the computational fit and scoring steps. Those
  dates were inspected during earlier project experiments and model comparisons,
  so this is a *historical pilot*, not a new blind test or validation at another site.

## Subtype research: distinguish comparison from final assessment

The four-condition grouped comparison kept whole dates and fault events
together. It fit imputation, scaling, and sampling inside the training fold.
However, ranking the candidates by those same folds and quoting the winner's
score is an exploratory comparison, not an independent test of a selected
model. The two folds are also not chronological: a fold may train on dates
after the date it is predicting. The reported **95.71% accuracy / 0.717 macro-F1**
is a retrospective comparison only.

The rolling-feature code now explicitly resets at local midnight, so an
adjacent minute from another evaluation day cannot enter a feature window.
On the archived inputs no such adjacent midnight pair occurred, so the new
boundary does not change the archived features or conclusions.

For a separate, deployment-like check, six candidates are fit on pre-March
electrical readings. The winner is chosen by **March validation macro-F1**
and frozen before April–May scoring. Uniform shading is excluded from this
check: both labeled Uniform days are in February. The selected KNN scores
**94.47% accuracy, 59.53% balanced accuracy, and 0.445 macro-F1**. Constant
partial-shading recall is **16.22%**, while intermittent recall is **66.30%**.
Always Normal is more accurate (**97.53%**) but misses both fault classes. The
subtype check is not the deployed binary detector and still reuses historical
dates. See the [machine-readable scores](../evidence/proposal/forward_evaluation.json).

Expected-power regression remains a separate task. It fits healthy
pre-March rows using weather, with or without synchronous power from the
reference inverter. Actual power from the target inverter is the regression
target; it is subtracted only after prediction when estimating a deficit.

## Reproduce

```sh
python -m voltguard.train --csv /path/to/dt2.csv --output-root /tmp/voltguard-audit
python -m pytest -q
# After generating work/aligned_minutes.csv.gz, see research/README.md
python research/forward_eval.py
```

For a genuinely blind evaluation, freeze the features, algorithm and cutoff
before collecting or opening a new set of labeled shading events. Include
multiple days for each subtype if the claim covers all four conditions.
