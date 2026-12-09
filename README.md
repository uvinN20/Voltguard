# Voltguard | Rooftop solar PV shading detector

A reproducible, local academic prototype. The final model detects **Normal vs
Shading** on data from one rooftop inverter. It does not control equipment,
diagnose hardware faults, or claim cross-site validity.

## Start here

**No setup:** extract this project folder and double-click **OPEN_DEMO.html**.
This is an offline replay of two selected real excerpts scored by the frozen
model. It does not score new data.

**Live, local CSV scoring on Windows:** install **Python 3.12** with the Python
launcher if needed, then double-click **Run_Voltguard.bat** after extracting
the ZIP. Internet is needed the first time to install packages. The local
dashboard opens on port 8501. Choose a sample or **Upload CSV**. Uploads are
processed in the local process and are not sent to an external service.

On macOS or Linux, or if you prefer a terminal:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Upload schema: `time,Ia,Ig,Pg,Va,Vg,Fg`. Use offset-aware ISO timestamps such
as `2022-05-19T09:43:00+04:00` and finite numeric measurements in the source
units. Upload limits are 12 MB and 50,000 rows. A label is optional and ignored
during scoring. The first two readings or readings immediately after a gap
can show **Warming up**. No alert does not certify healthy operation.

For batch scoring:

```bash
python -m voltguard.score data/sample/shading_event.csv scored.csv
```

## Shading type and power from uploads

Use **Shading type & power** in the local dashboard to score an electrical CSV
for the four documented conditions. Add a matching weather CSV for expected
healthy AC power and estimated positive energy deficit, and optionally add the
reference inverter. This is separate from the binary alarm and the archived
replays. See the [live diagnosis guide](docs/LIVE_DIAGNOSIS.md).

## Verified result

| Metric | Result |
|---|---:|
| Fitted-row training accuracy (default model decision) | **95.98%** |
| April-May overall accuracy (frozen alarm rule) | **97.87%** |
| April-May shading recall | **77.72%** |
| April-May shading precision | **55.70%** |
| April-May labeled shading episodes hit | **6 / 6** |
| April-May normal-row flag rate | **1.60%** |
| June-onward normal-row flag rate | **0.32%** (no labeled faults in that check) |

Always predicting Normal achieves 97.47% April-May accuracy but detects no
faults. The test set is a chronological pilot on one inverter, and the dates
were already inspected during the project. It is not independent production
validation. The June-onward check tests false alarms only. See
[the project report](docs/Voltguard_Final_Report.pdf) for scope and methods.

## What is in the package?

- `app.py`: local Streamlit dashboard and downloadable predictions.
- `voltguard/`: input validation, causal features, alarm logic, CLI and training.
- `artifacts/`: the trusted model and its pinned version/checksum.
- `data/sample/`: two small public, attributed archived examples.
- `evidence/`: metrics, fault events, weather ablation and alarm-rule tables.
- `docs/`: report, demo script, data and protocol notes.
- `tests/`: tests for the alarm rule, parsing, scored output and dashboard states.

## Reproduce and test

`python -m voltguard.train` downloads the official 123 MB Inverter 1 dt2 CSV
if absent, verifies its checksum, recreates artifacts and evaluates the fixed
splits. Alternatively pass `--csv path/to/original_dt2.csv`. The previously
checked release used Python 3.12, scikit-learn 1.8.0 and seed 42.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The MIT code license is in LICENSE. See [sample data attribution](data/ATTRIBUTION.md).

## EC5203 research evidence

The dashboard's **Research replays** tab shows archived four-condition and
healthy-power results. For your own CSV, use **Analyze telemetry** for the
frozen binary alarm or **Shading type & power** for live subtype predictions
and, with matching weather, expected power. See the
[research appendix](research/README.md) for the six supervised models,
day-held-out evaluation, feature ablation, supplementary Isolation Forest,
peer-assisted regression and energy-deficit estimate.

## Binary model benchmark

Six candidates were trained and one was selected using March validation only.
Extra Trees exceeded the 75–80% target for historical test balanced accuracy
at 91.40%; the shipped Random Forest still has fewer false alarms on that
period. See [the benchmark and full comparison](docs/BINARY_BENCHMARK.md).
The dashboard's **Evaluation** tab includes the benchmark results.

## Subtype accuracy target

The [subtype improvement study](docs/SUBTYPE_TARGET.md) reached 80.17%
balanced accuracy in nested whole-day historical evaluation across all four
conditions. Its separate April–May forward check scored 73.54% on the three
conditions represented. The live alarms and diagnosis bundle remain unchanged.

## Real-only balanced training

The [measured-data resplit](docs/REAL_BALANCED_DATA.md) separates whole fault
days before weighting training classes. Validation and test keep natural
counts, and the released live models are unchanged.

The [shading persistence audit](docs/SHADING_PERSISTENCE.md) compares four
candidates on validation only and explains why the best one was not released.

## Independent subtype test

Open the dashboard's **Blind test** tab to check data coverage and run the frozen scorer.
The candidate and scoring protocol are fixed: see
[the independent test guide and blank field-data templates](docs/INDEPENDENT_TEST.md).
A compatible unused field dataset with independently verified labels is
still needed. No independent score has been claimed.

## Data leakage audit

The released binary detector was independently reproduced from the same
raw file, without fitting on April–May. The historical test is not a fresh
blind set. The exploratory four-condition ranking is separate from the
validation-selected, chronological three-condition check. See the
[data leakage audit](docs/DATA_LEAKAGE_AUDIT.md) for scores and limitations.
