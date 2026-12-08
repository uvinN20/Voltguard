# Diagnosis from new CSVs

Open the dashboard's **Shading type & power** tab. Unlike **Research replays**,
this tab runs models on uploaded readings. The existing **Analyze telemetry**
tab still uses the separate binary Random Forest alarm.

| Upload | Columns | Used for |
|---|---|---|
| Main electrical, required | `time,Ia,Ig,Pg,Va,Vg,Fg` | Predicted Normal / Uniform shading / Constant partial / Intermittent partial; actual AC power |
| Weather, for power estimates | `time,GTI,DTI,TA` | Expected healthy AC power and estimated positive deficit |
| Reference inverter, optional | `time,Pg` | A second power estimate that also uses matched reference power |

Use timestamp offsets (for example `2022-05-19T09:43:00+04:00` or `Z`),
electrical readings in A, V, W and Hz, irradiance in W/m² and ambient
temperature in °C. The timestamps must be unique inside each CSV. Extra
fields and target labels are ignored. Each file must fit 24 MiB; split big
exports by time, up to 50,000 readings per electrical/reference file and
250,000 per weather file.

The upload path matches readings by completed local minute, never to a
future or neighboring minute. It needs at least six readings per required
electrical channel and at least 30 per weather feature. If matched weather
is missing or GTI is below 50 W/m², no expected power or estimated deficit
is reported. If only the reference is missing, the estimate uses weather
alone. No missing minutes are treated as zero or counted toward energy.
Each available positive deficit is
`max(expected_W - actual_W, 0) / 60000` kWh for that observed minute.
The result is an estimate of underperformance, not proof that shading caused
all of it.

Use **Try synthetic example** to test the workflow without your own files.
These readings exercise the live model and download; they are not performance
evidence.

## Validation and limits

The four-condition classifier uses 22 electrical features. Both expected
power models were trained only on labeled healthy pre-March observations.
In the historical April–May check, the weather-only model had **68.64 W MAE**
versus **15.10 W** with the reference inverter on 32,474 common healthy
daylight minutes. The subtype classifier had **59.72% balanced accuracy**
on the three classes present in that check. Constant partial recall was
22.46%; no labeled uniform-shading minutes appeared after February. These
are historical checks, not fresh external validation. The earlier six-model
benchmark is for **binary detection** and its accuracy does not describe
the subtype classifier. Do not use this prototype to diagnose open/short
circuits, locate affected modules, or control plant equipment.

See [model evidence](../evidence/proposal/live_diagnosis_evaluation.json) and
[data provenance](../research/README.md).

## Command-line use and reproduction

```sh
python -m voltguard.diagnose_csv electrical.csv diagnostics.csv --weather weather.csv --reference peer.csv
```

To regenerate the diagnosis model, use the original aligned-minutes command
in the research README, then run:

```sh
python -m voltguard.train_diagnosis --aligned work/aligned_minutes.csv.gz
```
