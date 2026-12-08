# Real-only balanced training data

**No synthetic rows.** This alternative keeps the team's verified 70%
training export's source window, restores measured electrical data and event
codes from [official v2 dt2](https://zenodo.org/records/7291380), and uses the
aligned weather and reference-inverter observations from the reproducible
[minute preprocessing](../research/README.md). It starts from timestamps and
unscaled measurements, not from the team's old pre-scaled training CSV.
All 24 genuine timestamps that the old feature deduplication collapsed are
kept as raw inputs. The common weather/reference archive period is used for
all classes; later Normal-only months without context are not used as a
shortcut for recognizing Normal. Mixed-label and under-sampled minutes are
excluded; the export contains **101,114** eligible measured minutes.

## What actually gets balanced

| Condition | Training minutes | Validation minutes | Test minutes |
|---|---:|---:|---:|
| Normal | 64,081 | 14,081 | 15,097 |
| Uniform shading | 252 | 0 | 285 |
| Constant partial | 1,077 | 269 | 242 |
| Intermittent partial | 3,914 | 1,220 | 596 |

First, group all rows from the same Réunion local date into the same split.
A fault date keeps its Normal rows. For each fault type with enough dates,
reserve the latest group for testing, the preceding group for validation, and
the remainder for training. The two Uniform dates go one each to training
and test; no Uniform validation score is claimed. Normal-only dates are
assigned by a deterministic hash of the date. No date or fault episode
crosses splits. Because dates are allocated per class, the overall split
is **not strictly chronological**.

Then weight only the 69,324 training minutes. For a class with `n` training
minutes, each has weight `69,324 / (4 × n)`. Consequently each class
contributes the same total training weight without duplicating any recordings.
The optional equal-row training sample has **252 unique measured minutes per
class**, selected without replacement. It discards most available examples,
so use it for inspection or teaching; the weighted dataset retains more
evidence. Neither validation nor test is reweighted, duplicated or sampled.

Do not give the model timestamps, calendar dates, split names or target
columns. Use the 31 ordered feature columns in the report; pass
`sample_weight` to the model's fitting method separately. Median imputation
fits only training rows. Extra Trees does not require rescaling. Any new
scaler must likewise fit on training only.

## Evaluation

Both models used the same Extra Trees settings. Validation balanced
accuracy over the three represented classes selected the class-weighted
model before test scoring. On the untouched split allocation, the test
balanced accuracy was **65.07%** vs **47.71%** without weights. The weighted
model's ordinary accuracy was **96.68%**, but constant-partial recall was
only **5.37%**. The 75% balanced-accuracy goal was not reached in this
particular test. This is a **new allocation of known historical dates**,
not fresh telemetry or a blind test. Results should not be compared as if
previous studies used this same split. The live detector is unchanged.

See [exact counts, validation and test metrics](../evidence/proposal/real_balance/report.json)
and [the fixed day assignment](../evidence/proposal/real_balance/day_split.csv).
Row-level data is delivered privately; no team files or raw telemetry are
included in the public repo.

## Reproduce

After creating the context table as described in the research README:

```sh
python -m research.real_balanced_data --team-csv /path/to/dataset.csv --official-csv /path/to/v2-dt2.csv --context-csv work/aligned_minutes.csv.gz --output work/real_balanced
```

The script exports four CSVs (gzip-compressed), the split manifest, and the
report. Do not use the test labels to alter weights or choose a different
recipe. An untouched field dataset remains necessary to verify a blind target.
