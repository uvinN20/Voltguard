# Six-model benchmark: Normal vs Shading

The primary outcome is **test balanced accuracy**: average the percentage of
Normal readings correctly left unflagged and the percentage of Shading readings
correctly flagged. Report plain accuracy too, but don't use it to select a model:
97.47% of the April–May labels are Normal.

**Extra Trees was selected on March alone.** It scored **91.40% balanced
accuracy** and **97.26% ordinary accuracy** on the historical April–May test.
It detected **85.22% of shading readings** and all six labeled shading events,
but flagged **2.42% of Normal readings** versus **1.60%** for the bundled
Random Forest. The comparison does not replace the deployed demo model.

| Candidate | Fitted-row training accuracy | March balanced accuracy | April–May accuracy | April–May balanced accuracy | April–May shading recall |
|---|---:|---:|---:|---:|---:|
| Extra Trees (selected) | 95.05% | 80.77% | 97.26% | **91.40%** | 85.22% |
| Histogram Gradient Boosting | 96.02% | 79.84% | 97.60% | 90.67% | 83.37% |
| Random Forest (demo) | 95.98% | 78.88% | 97.87% | 88.06% | 77.72% |
| Decision Tree | 94.59% | 77.81% | 97.68% | 86.93% | 75.61% |
| Logistic Regression | 89.64% | 69.94% | 97.60% | 73.10% | 47.29% |
| Gaussian Naive Bayes | 87.22% | 58.19% | 95.94% | 54.31% | 10.45% |
| Always Normal (baseline) | — | — | 97.47% | 50.00% | 0.00% |

The selected model **exceeded** the intended 75–80% test balanced-accuracy
range; none landed inside it. No threshold was adjusted or model selected to
make the test result look closer to the range. These figures are for binary
detection only, not the separate subtype experiment.

## Evaluation protocol

1. Fix the six candidates and their settings. Use the same six electrical
   signals, four backward changes, and 149,214 fitting rows for each model.
   Sample only pre-March training rows and fit imputation/scaling there.
2. Set each model's three-reading alarm threshold on March with at most 1%
   of known Normal validation readings flagged. Select by highest March balanced
   accuracy and save the decision before any April–May predictions.
3. Evaluate every frozen candidate on April–May using its March threshold.
   The test has 316,871 Normal and 8,219 Shading readings from one inverter.
   It was inspected in earlier work, so this is a historical comparison, not
   a new blind validation. The 1% calibration cap is not a guarantee on test.

Reproduce with `python -m voltguard.benchmark --csv /path/to/dt2.csv`
after installing the project's requirements. See the [CSV with every metric
and confusion matrix](../evidence/binary_model_benchmark.csv) and the
[March selection record](../evidence/binary_benchmark_selection.json).
