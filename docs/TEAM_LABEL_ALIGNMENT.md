# Reattach verified manual labels to the team's Volt exports

The `Volt.ipynb` pipeline sorted the merged inverter CSV chronologically,
calculated 20 input features, split the rows 70/15/15, and fitted its median
imputer and RobustScaler on training rows only. It exported the feature
matrices without timestamps or labels, then removed duplicates within each
split, keeping the first occurrence.

The recovery tool replays those steps from the measured data. It refuses to
export row identities unless **every row and all 20 feature values** reproduce
the supplied CSV in the same order (with floating-point tolerance). This
verified **290,775 testing rows** and **290,774 validation rows**. The recovered
test period runs **21 September to 31 October 2022**. The exact timestamp
join to the [original v2 dataset](https://zenodo.org/records/7291380) returned
fault code 0 (Normal) for all recovered rows in both splits. The final positive
shading label in that archive is in May 2022.

The successful timestamp join does **not** verify a separate team's manual
annotation sheet. Imported manual labels are kept in their own column; they
never replace `archive_fault_code`. No label is inserted in an uncovered row.
A manually recorded fault interval is acceptable input if its provenance is
known. Model outputs, spreadsheet formulas, and thresholds computed from
the features are not independent fault evidence.

## Apply the verified row map

The verified maps and their checksum manifest were delivered privately
because they refer to the team's exact exports. Use the matching CSV and
the matching row map, including the original row order. To attach labels
based on observation times, use a CSV with header `start,end,label`.
Use UTC or explicit offsets, and non-overlapping intervals. A measurement at
the end time belongs outside that interval. Example command:

```sh
python -m voltguard.team_labels attach --export testing_dataset_deduplicated.csv --mapping testing_row_map.csv --manifest manifest.json --split testing --intervals manual_intervals.csv --output testing_with_manual_labels.csv
```

If the team kept 1-based row identifiers instead of event times, use
`--manual-rows manual_rows.csv` with columns
`export_row,export_sha256,label`. Copy the matching export SHA-256 from
`manifest.json` only after confirming the annotation sheet refers to that
exact file and row order. An unkeyed label vector isn't enough to prove
alignment. Run the command without an annotations option to attach only
the verified time and archive label, leaving manual labels blank.

The tool does not retrain, score, or change the live Voltguard model. With the
official labels alone this holdout can check false alarms on Normal
operation; it **cannot** measure recall for any fault type or establish
75% four-class blind accuracy. Independently verified real records from all
four target conditions are still required for that test.

## Reproduce from source

```sh
python -m voltguard.team_labels recover --raw dataset.csv --official dt2_electrical_production_inverter_1_with_faults.csv --validation validation_dataset_deduplicated.csv --testing testing_dataset_deduplicated.csv --output row_maps
```

The archive argument must be the checksum-matched v2 electrical CSV. Recovery
uses the preprocessing and deduplication rules in the group's Volt notebook.
The raw CSVs and row-by-row outputs are not published on GitHub.
