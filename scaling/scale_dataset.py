import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parent
SOURCE = PROJECT.parent / "inverter_1_with_faults_training_cleaned_scalling_final.csv"
OUTPUT = PROJECT / "scaling_output"
TARGET_CODES = {
    "inverter_fault": ("1.0", "1.2", "1.3"),
    "pv_fault": ("2.0", "2.1", "2.2", "2.3"),
    "shading_fault": ("3.0", "3.1", "3.2"),
}
EXCLUDED = {"PV_Voltage_Step", "PV_Current_Step", "PV_Current_Step_Abs",
            "Fault", *TARGET_CODES}


def counts(values):
    return {str(code): int(count) for code, count in values.value_counts(dropna=False).items()}


def main():
    columns = pd.read_csv(SOURCE, nrows=0).columns
    features = [name for name in columns if name not in EXCLUDED]
    assert len(features) == 26
    data = pd.read_csv(SOURCE, dtype={name: "string" for name in ("Fault", *TARGET_CODES)})
    values = data[features].to_numpy(dtype=np.float64)
    values[~np.isfinite(values)] = np.nan
    targets = data[list(TARGET_CODES)]

    # These row-order boundaries are for a development run. The CSV has no event IDs.
    train_end, validation_end = len(data) * 3 // 5, len(data) * 4 // 5
    splits = {
        "train": slice(0, train_end),
        "validation": slice(train_end, validation_end),
        "test": slice(validation_end, len(data)),
    }

    training = values[splits["train"]]
    median = np.nanmedian(training, axis=0)
    if not np.isfinite(median).all():
        raise ValueError("A feature has no finite training observations.")
    imputed_train = np.where(np.isnan(training), median, training)
    mean = imputed_train.mean(axis=0)
    std = imputed_train.std(axis=0)
    constant = std == 0
    scale = np.where(constant, 1.0, std)

    OUTPUT.mkdir(exist_ok=True)
    parameters = {
        "features": features, "median": median.tolist(),
        "mean": mean.tolist(), "scale": scale.tolist(),
    }
    (OUTPUT / "scaler.json").write_text(json.dumps(parameters, indent=2), encoding="utf-8")

    report = {
        "total_rows": len(data),
        "split_method": "Provisional row-order 60/20/20. Timestamp and event separation unverified.",
        "source_scaling": "Earlier scaler and its fit scope are unverified.",
        "source_Fault_counts": counts(data["Fault"]),
        "target_counts": {name: counts(targets[name]) for name in TARGET_CODES},
        "unsupported_labels": {
            name: counts(targets.loc[~targets[name].isin(codes), name])
            for name, codes in TARGET_CODES.items()
        },
        "rows_with_multiple_requested_faults": int(
            sum(targets[name].isin(codes[1:]).astype(int)
                for name, codes in TARGET_CODES.items()).gt(1).sum()
        ),
        "splits": {},
    }

    for name, part in splits.items():
        raw = values[part]
        scaled = ((np.where(np.isnan(raw), median, raw) - mean) / scale).astype(np.float32)
        if not np.isfinite(scaled).all():
            raise ValueError(f"Non-finite values in {name} output.")
        if name == "train":
            observed = scaled.astype(np.float64)
            np.testing.assert_allclose(observed.mean(axis=0), 0, atol=1e-5)
            np.testing.assert_allclose(observed.std(axis=0), ~constant, atol=1e-5)
        labels = targets.iloc[part]
        masks = {target: labels[target].isin(codes).to_numpy(dtype=bool)
                 for target, codes in TARGET_CODES.items()}
        np.savez(
            OUTPUT / f"{name}.npz",
            X=scaled,
            row_index=np.arange(part.start, part.stop),
            **{target: labels[target].fillna("").to_numpy(dtype="U") for target in TARGET_CODES},
            **{f"{target}_valid": mask for target, mask in masks.items()},
        )
        report["splits"][name] = {
            "rows": len(scaled),
            "label_counts": {target: counts(labels[target]) for target in TARGET_CODES},
        }
        print(f"{name}: {len(scaled):,} rows, {scaled.shape[1]} features", flush=True)

    (OUTPUT / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Verified scaled training means and standard deviations. Outputs: {OUTPUT}")


if __name__ == "__main__":
    main()

