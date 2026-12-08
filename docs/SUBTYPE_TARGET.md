# Shading subtype benchmark against 75% balanced accuracy

**The four-condition whole-day historical study reached 80.17%. The forward
April–May check reached 73.54%, so it did not meet 75%.** These are separate
protocols, not interchangeable outcomes. Neither is a blind new-site test.
The bundled live models were not replaced.

| Check | Conditions with test examples | Balanced accuracy | Ordinary accuracy |
|---|---|---:|---:|
| Previous electrical-only forward model | 3; no uniform shading | 59.72% | 92.58% |
| Validation-selected weather/reference Extra Trees, April–May forward check | 3; no uniform shading | **73.54%** | 94.91% |
| Nested whole-day historical evaluation, pooled out-of-fold predictions | All 4 | **80.17%** | 95.33% |

Balanced accuracy is the average recall across the conditions present. In the
nested check, recall was Normal 97.44%, uniform shading 98.51%, constant
partial 54.40% and intermittent partial 70.32%. Outer folds scored **79.95%**
and **80.48%**. Each held-out fold has only one uniform-shading day. This
does not establish performance for a newly collected uniform-shading event.

## What was changed

- Added within-minute variability and backward 5/15-minute summaries,
  voltage/current relationships and contemporaneous weather/reference power
  ratios. The computations never look ahead or cross day/gap boundaries.
- Compared 17 recipes covering Random Forest, Extra Trees, gradient
  boosting and a two-stage classifier. Training weights compensate for class
  imbalance or differing episode durations. No resampling was done on test.
- Initially used March alone to select the model, but March has just one
  constant-partial date, and this class was missed by all 17 March candidates.
  The second selection used whole-day groups in data **before April**. Only
  after the recipe and costs were selected did the model refit on development
  data and score April–May. The Extra Trees model recovered **641 of 641**
  constant-partial minutes, but caught only **69 of 273** intermittent minutes.
  That trade-off and the below-target result are why the live subtype model
  remains unchanged.
- Separately, the nested historical comparison keeps each outer test date
  out of training and selection for the corresponding model. The model and
  probability adjustments are chosen on other dates within each outer fold.
  Outer folds can use later calendar dates to train for earlier held-out
  dates. This measures historical date separation rather than deployment
  performance. The previously used rooftop archive is not a new blind set.

## Why there is still no independent four-condition test

The [first Zenodo version](https://zenodo.org/records/7157425) and the
[extended version](https://zenodo.org/records/7828879) were downloaded,
checksum-verified and matched by timestamps. All **1,179,003** additional
electrical readings in the extended version are labeled Normal, and no
overlapping labels changed. The later archive can provide a normal-only
false-alarm check, but cannot add fault recall evidence. A blind test needs
new **independently confirmed fault days**, including intermittent and uniform
shading, with synchronized electrical, weather and reference data.

## Reproduce or inspect

Use the aligned minute table from [research preprocessing](../research/README.md)
and the original v1 dt2 CSV. Use distinct output directories for the two
protocols:

```sh
python -m research.subtype_target --aligned work/aligned_minutes.csv.gz --dt2 /path/to/v1-dt2.csv --output work/subtype-forward --validation grouped
python -m research.subtype_target --aligned work/aligned_minutes.csv.gz --dt2 /path/to/v1-dt2.csv --output work/subtype-nested --validation nested
python -m research.audit_archive_versions /path/to/v1-dt2.csv /path/to/v3-dt2.csv work/archive_audit.json
```

Evidence: [candidate validation scores](../evidence/proposal/subtype_target/candidate_validation.csv),
[locked development selection](../evidence/proposal/subtype_target/selection.json),
[April–May forward test](../evidence/proposal/subtype_target/historical_test.json),
[nested day-held-out results](../evidence/proposal/subtype_target/nested_retrospective.json),
[archive label audit](../evidence/proposal/subtype_target/archive_label_audit.json).
