import pandas as pd
import numpy as np
import joblib
from pathlib import Path

BASE = Path(__file__).resolve().parent

pred_path = BASE / "outputs" / "binary" / "final_test_predictions.csv"

labeler_path = BASE / "pseudo_labels" / "isolation_forest_labeler.joblib"

output_dir = BASE / "outputs" / "error_analysis"
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(pred_path)

labeler = joblib.load(labeler_path)
threshold = labeler["threshold"]

actual = df["pseudo_anomaly"]
predicted = df["xgboost_prediction"]

df["error_type"] = np.select(
    [
        (actual == 0) & (predicted == 0),
        (actual == 0) & (predicted == 1),
        (actual == 1) & (predicted == 0),
        (actual == 1) & (predicted == 1),
    ],
    ["TN", "FP", "FN", "TP"],
    default="Unknown",
)

df["distance"] = abs(df["anomaly_score"] - threshold)

results = []

for error_type in ["TN", "FP", "FN", "TP"]:

    group = df[df["error_type"] == error_type]

    row = {
        "Type": error_type,
        "Count": len(group),
        "Within_0.002_Percent": (group["distance"] <= 0.002).mean() * 100,
        "Within_0.005_Percent": (group["distance"] <= 0.005).mean() * 100,
        "Within_0.010_Percent": (group["distance"] <= 0.010).mean() * 100,
    }

    results.append(row)

summary = pd.DataFrame(results)

print("\n===== BOUNDARY SENSITIVITY =====")
print(summary.to_string(index=False, float_format="%.2f"))

summary.to_csv(output_dir / "boundary_sensitivity.csv", index=False)

print("\nBOUNDARY ANALYSIS COMPLETED!")
