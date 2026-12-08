# EC5203 research evidence

The deployed demo stays **Normal vs Shading**. This extension covers the
proposed retrospective distinction between Normal, uniform shading, constant
partial shading and intermittent partial shading. It also compares weather-only
and reference-assisted healthy power. The rooftop file does not label
inverter hardware, grid or communications faults.

## Reproduce

Use the original Zenodo record [7157425](https://zenodo.org/records/7157425)
for dt1 (weather), dt2 (labeled inverter) and dt3 (reference inverter).
The saved run used the public dt2 file and the team's shared copies of dt1/dt3;
input fingerprints are in `evidence/proposal/data_sources.json`. Byte-level
differences in those two copies are recorded, and the archived official
weather/reference copies were not rerun for these saved numbers.

```sh
python -m pip install -r requirements.txt -r requirements-research.txt
python research/preprocess.py --dt1 /path/to/dt1.csv --dt2 /path/to/dt2.csv --dt3 /path/to/dt3.csv
python research/experiments.py
python research/forward_eval.py
```

Processed tables and regenerated scores stay in ignored `work/`. Do not upload
raw data to GitHub. Each bin contains measurements strictly before its local
minute end. Rolling features reset at gaps and at local midnight. Electrical bins below six readings and mixed or unknown labels are
excluded from scoring. Weather features require at least 30 valid measurements
per feature; peer power requires six. Training-only imputation handles missing
covariates in classifier comparisons. The expected-power regression compares
the two models on a common observed cohort and fits only healthy training rows.

## Findings

| Study | Result | Interpretation |
|---|---:|---|
| Four conditions, Random Forest with 6 raw inputs | 0.594 mean macro-F1 | Two retrospective whole-date folds |
| Four conditions, Random Forest with 22 electrical features | 0.623 | Same held-out days and training sample |
| Four conditions, Random Forest with 31 combined features | 0.717 | Same folds; mean balanced accuracy 70.52% |
| Combined Forest recall for constant partial shading | 37.2% | Main weak class; no production claim |
| Combined Forest uniform-shading recall by fold | 99.2%, 40.0% | One positive day per fold; unstable |
| Healthy-power test MAE, weather vs weather plus peer | 63.36 W vs 15.06 W | 35,991 common healthy test minutes |
| Positive deficit, peer-assisted model | 2.82 kWh | Sum only across 910 valid observed labeled shading minutes |
| Chronological Isolation Forest | 5 / 914 shading minutes flagged | Supplementary baseline; do not deploy it |

The six supervised candidates share time-aware grouping and a fixed training-only
normal sampling budget. Hyperparameters were fixed before scoring for this
comparison. The selected public binary model was not retrained on retrospective
folds. Source tables include class recall, confusion matrices, permutation
importance on a sampled electrical holdout, and representative errors. The
research examples are selected held-out excerpts, not new verification events.

## Selection and forward evaluation

The retrospective two-fold results compare candidates on the same whole-date
folds used to rank them. Do not present the winning retrospective result as
an independent test score or a future-date forecast. The added forward check
uses six electrical candidates and selects the model by March validation
macro-F1 before scoring April–May. It covers Normal, Constant partial and
Intermittent partial only; there are no labeled Uniform shading days after
February. See the [data leakage audit](../docs/DATA_LEAKAGE_AUDIT.md) and the
[forward evaluation results](../evidence/proposal/forward_evaluation.json).
