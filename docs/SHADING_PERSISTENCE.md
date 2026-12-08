# Constant partial shading: validation-only investigation

**Result:** Extra Trees with trailing features reached **79.75% balanced validation
accuracy**, up from **77.07%** on the same historical validation dates. It still
missed every constant-partial minute on one of the two validation days. The
candidate was **not** promoted to the dashboard or frozen independent-test kit.

## What changed

We used the [same measured whole-day split](REAL_BALANCED_DATA.md), with
69,324 real training minutes and 15,570 real validation minutes. We added
5-, 15-, and 30-minute trailing measurements of power relative to the peer
inverter and irradiance, and of changes in DC voltage and current. Each
window uses the current minute and earlier observations only. Windows restart
at each local midnight or a recording gap. Low reference-power or irradiance
denominators are excluded from the ratio. Training reweights the real
examples; no synthetic records or reweighted validation rows were used.
Scalers or imputers, where needed, are fitted on training rows only.

| Candidate | Balanced validation accuracy | Ordinary accuracy | Macro F1 | Constant partial recall | Intermittent partial recall |
|---|---:|---:|---:|---:|---:|
| Original weighted Extra Trees | 77.07% | 96.90% | 81.56% | 52.04% | 79.92% |
| **Extra Trees + trailing features** | **79.75%** | 98.04% | **85.20%** | **52.42%** | 86.97% |
| Histogram gradient boosting + trailing features | 78.86% | 98.20% | 83.59% | 46.84% | 89.84% |
| Two-stage detector and subtype model + trailing features | 76.99% | 97.93% | 82.41% | 43.87% | 87.21% |

Selection maximized the mean of Normal, Constant partial, and Intermittent
partial recall. Uniform shading is absent from the validation split and is
**not** evaluated here. These are tuning scores for known rooftop dates, not
test accuracy. This run did not read or score the test export. The prior
65.07% on the real-only historical test does not change, and there is no new
independent test score.

## The remaining failure

In the selected candidate, 141/152 constant-partial minutes were correct on
2022-04-27, but **0/117** on 2022-05-10. All 128 incorrect constant-partial
minutes in validation were classified as *Intermittent partial*, not Normal.
The overall gain came mostly from improved intermittent recall and fewer
Normal minutes marked as shaded.

Reference and irradiance were present in all 117 affected minutes on May 10,
so missing those inputs does not explain that day. For example, the May 10
median measured-to-reference power ratio was 0.814. The medians among
intermittent training days ranged from 0.683 to 0.803; constant-partial training
day medians ranged from 0.486 to 0.827. These overlapping ranges show why power
loss alone does not distinguish the labels; they do not establish the cause of the
May 10 error. Only six constant-partial days were available in training and
two in validation, despite the large number of underlying raw measurements.

For the next model update, prioritize real, annotated whole sessions for both
partial-shading types, including similar irradiance and loss levels. For an
honest test, keep separate capture dates and their labels out of training and
selection. Preserve the current candidate and dashboard until that evidence
is available.

## Reproduce

From the repository root, with the original real-only export directory
created by the command in [REAL_BALANCED_DATA.md](REAL_BALANCED_DATA.md):

```bash
python -m research.shading_persistence --data work/real_balanced --output work/shading_validation.json
```

The command checks the split manifest and reads only
`train_weighted.csv.gz` and `validation_real.csv.gz`. The aggregate
[research evidence](../evidence/proposal/shading_persistence/validation_only.json)
contains the full confusion matrices, per-day counts and context, and
input checksums. It contains no raw measurements, records with predictions,
or new model artifacts.
