# Voltguard independent subtype validation

**Status: candidate frozen and evaluator ready. No eligible new field dataset
has been supplied or verified, so no independent accuracy is reported.** The
dashboard's live models have not changed.

The candidate is the Extra Trees weather/reference model selected entirely on
pre-April day-separated development folds in the
[75% target study](SUBTYPE_TARGET.md). Its exact April–May confusion matrix was
reproduced before freezing. Historical balanced accuracy was **73.54%** across
the three conditions present. Neither this reproduction nor the earlier
80.17% retrospective nested study is a blind test.

`artifacts/independent_test/candidate.json` records the:
- frozen binary hash, exact scikit-learn version, feature and class order;
- chosen settings, training boundary, and aligned input fingerprints;
- fixed class multipliers (Normal 0.5, Uniform 1, Constant partial 2,
  Intermittent partial 0.5).

The evaluator never calls training, tuning, or feature selection. It refuses a
modified candidate and does not accept an uploaded model file.

## Data needed

Make copies of the [blank templates](../data/templates/independent_test/).
All timestamps must have a timezone offset. Prefer continuous records at
the original sampling rates (approximately one electrical/reference reading
per 5 seconds and one weather reading per second).

| File | Required values |
|---|---|
| electrical.csv | `time,Ia,Ig,Pg,Va,Vg,Fg`, including both main DC and AC measurements |
| weather.csv | `time,GTI,DTI,TA`; total and diffuse tilted irradiance and ambient temperature |
| reference.csv | `time,Pg`, same-minute output of a healthy reference inverter |
| labels.csv | `start,end,condition`; intervals confirmed independently of the classifier |
| provenance.json | Dataset ID, data and label source, local IANA timezone, original/independent site, and truthful attestations |

Use the exact labels: **Normal**, **Uniform shading**, **Constant partial**,
**Intermittent partial**. Record events from a trustworthy plant log or an
approved measurement campaign before running the model. Do not label a row
inferred from a model output as ground truth. This document does not authorize
changing live electrical equipment.

For the original rooftop, data must be later than the last published
timestamp in the [longer official archive](https://zenodo.org/records/7828879).
Data from a different site needs demonstrably independent collection and
matching labels/telemetry. The provenance entry is an attestation, not a
claim that the tool can verify where events originated.

## Run it from the Windows dashboard

Start Voltguard with `Run_Voltguard.bat` and open **Blind test**.
Upload the four CSVs and the completed provenance JSON. Select **Check data
coverage** first. It lists eligible labelled minutes, dates, and paired
context for each condition, without running the model. If a condition is
marked **No**, add genuinely new measurements or verified labels instead of
dropping that condition. Once all coverage checks pass, select **Run frozen
blind test**. Download and save the first report and predictions. The
dashboard uses the same fixed evaluator as the CLI and writes no telemetry
to the project folder. It is designed to run locally on your computer.

## Fixed scoring rule

The evaluator matches same-minute streams and counts only eligible electrical
minutes fully enclosed in independently labelled intervals. It neither looks
ahead nor moves labels to match predictions. Missing context is not dropped
from the reported metrics. The outcome can qualify for the **75% balanced
accuracy target** only when every condition has:

- at least two different local **label-start dates** represented;
- at least 20 scored minutes in total;
- matched weather and reference output for at least 90% of those minutes.

This is a minimum protocol for this project, not a claim that two days prove
generalization. Balanced accuracy averages per-condition recall. Incomplete
coverage cannot be declared a pass, even if the available classes score above
75%. The result records input hashes, per-condition recall and coverage, the
confusion matrix, and excluded minute counts. Keep the first result for each
dataset unchanged; any later tuning requires a different untouched test set.

```sh
python -m voltguard.blind_eval --electrical electrical.csv --weather weather.csv --reference reference.csv --labels labels.csv --provenance provenance.json --output blind_result
```

The command writes `validation_report.json` and `labelled_predictions.csv`
locally and does not send telemetry anywhere. It uses up to 500,000 rows per
electrical file, 2.5 million weather rows, and 256 MiB per telemetry file.
For more data, agree the test window before inspecting outcomes; don't choose
intervals after seeing results.

### Public-source check

- The longer [Réunion archive](https://zenodo.org/records/7828879) was already
  checksum-audited. It adds no new fault events to the original.
- The [FHC data paper](https://papers.phmsociety.org/index.php/phme/article/view/4977)
  and [dataset metadata](https://data.niaid.nih.gov/resources?id=zenodo_18979876)
  describe sheet-covered partial shading and tilted-module mismatch, not these
  three shading subtypes. The publication also distinguishes physical faults
  from artificially injected data anomalies. It is not a drop-in blind dataset.
- [GPVS-Faults](https://data.mendeley.com/datasets/n76t439f65/1) uses different
  controlled faults and an MPPT/IPPT setup. Its labels and telemetry cannot
  be substituted for synchronized rooftop measurements of all four conditions.
- [The derived PV Array Fault dataset](https://zenodo.org/records/23114394)
  reuses the Réunion measured shading events; its synthetic additions do
  not add blind real shading labels.

These checked sources do not provide a compatible independent test. The next
blocked input is separately collected and verified field telemetry, not a new
model setting.

### Team-shared file audit

The selected shared inverter CSV matched [official v2](https://zenodo.org/records/7291380)
byte for byte. All 1,990,478 timestamps and labels occur unchanged in the
already inspected v3 archive. The shared merged CSV contains 1,938,517
timestamped records, all within the known v3 measurement times, and no fault
label column. Neither file is a new labelled blind set. The separate notebook
folder listed notebooks rather than a new labelled dataset. The latest
split-folder contents could not be verified because Drive did not display
its listing. See [the two-file audit](../evidence/proposal/team_data_audit.json).
No shared raw readings or private Drive identifiers were committed.

### Manually labelled legacy splits

The earlier deduplicated team CSVs can now be relinked to measured timestamps
and archive labels using [the manual label alignment tool](TEAM_LABEL_ALIGNMENT.md).
These are historical Normal-only archive splits, not a valid substitute for
an independent four-condition evaluation.
