# Evaluation and data protocol

- **Fit:** ordinary model classification on the 149,214 fitting rows was
  95.98%. The fitting set includes all 29,214 labeled shading rows in the
  pre-March training period and 120,000 sampled Normal rows. It is not an
  independent generalization measure.
- **Validation:** March 2022, cutoff calibrated to at most 1% of known normal
  validation readings flagged by the 3-reading rule.
- **Test:** April-May 2022, untouched by the original cutoff calibration.
  Subsequent diagnostics refer to this same pilot, not a new blind test.
- **Later check:** June through October 6, 2022. All 685,438 known rows are
  labeled Normal. This answers a false-alarm question only.
- **Target:** documented fault code 0 = Normal; positive documented shading
  codes = Shading. Unknowns are excluded from label-based metrics; the
  exported inference workflow does not read labels as model features.
- **Inputs:** six measured signals Ia, Ig, Pg, Va, Vg, Fg and four causal
  changes for Ia, Ig, Pg and Va. After >60 s gaps, deltas reset and alarm
  streaks restart. Model score is not a calibrated probability.
- **Event:** contiguous positive labels, broken on Normal/unknown or a
  recording gap >60 s. A hit is any alarm overlap; detection at event
  onset can include an existing alarm. Rates use known-label denominators.

## Original executed experiments

`notebooks/` includes the labeled split baseline, the expected-power ablation,
and the March alarm rule comparison. The ablation notebooks use the weather
measurements from public Zenodo record 7157425 or a compatible verified team copy only when rerun. The saved weather outputs used the team copy. Their saved outputs
and corresponding evidence tables are included.

See the [data leakage audit](DATA_LEAKAGE_AUDIT.md) for the independent
reproduction, split guardrails, and limits of these historical test dates.
