"""Telemetry validation, causal features, and the frozen alarm rule."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import joblib
import sklearn

SIGNALS = ("Ia", "Ig", "Pg", "Va", "Vg", "Fg")
DELTA_SIGNALS = ("Ia", "Ig", "Pg", "Va")
REQUIRED = ("time", *SIGNALS)
FEATURES = [*SIGNALS, *("delta_" + k for k in DELTA_SIGNALS)]
ROOT = Path(__file__).resolve().parents[1]
MAX_ROWS = 50_000
TIMEZONE = "Indian/Reunion"

@dataclass(frozen=True)
class AlarmPolicy:
    cutoff: float
    consecutive: int = 3
    gap_seconds: int = 60

    def __post_init__(self):
        if not 0 <= self.cutoff <= 1 or self.consecutive < 1 or self.gap_seconds < 1:
            raise ValueError("Invalid bundled alarm configuration.")

def validate_readings(frame):
    """Sort offset-aware, finite telemetry. Never take labels as model inputs."""
    absent = [col for col in REQUIRED if col not in frame]
    if absent:
        raise ValueError("Missing CSV columns: " + ", ".join(absent))
    if not 1 <= len(frame) <= MAX_ROWS:
        raise ValueError(f"Upload between 1 and {MAX_ROWS:,} data rows.")
    out = frame.loc[:, list(REQUIRED)].copy()
    s = out["time"].astype(str).str.strip()
    if not s.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).all():
        raise ValueError("Each time needs an explicit timezone, e.g. 2022-05-19T09:40:00+04:00.")
    out["time"] = pd.to_datetime(s, format="ISO8601", utc=True, errors="coerce")
    if out.time.isna().any() or out.time.duplicated().any():
        raise ValueError("Timestamps must be valid and unique.")
    numeric = out.loc[:, list(SIGNALS)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Electrical columns must be numeric and finite; remove missing readings.")
    out.loc[:, list(SIGNALS)] = numeric
    out = out.astype({k:"float64" for k in SIGNALS})
    return out.sort_values("time").reset_index(drop=True)

def causal_features(frame, gap_seconds=60):
    out = frame.loc[:,list(SIGNALS)].copy()
    dt = frame.time.diff().dt.total_seconds()
    for k in DELTA_SIGNALS:
        out["delta_" + k] = frame[k].diff().where(dt.between(0,gap_seconds,inclusive="right"))
    return out[FEATURES]

def persistence(scores, times, n=3, gap_seconds=60):
    delta = times.diff().dt.total_seconds()
    segments = (delta.gt(gap_seconds) | delta.le(0)).cumsum()
    minimum = scores.rolling(n,min_periods=n).min().where(segments.eq(segments.shift(n-1)))
    return minimum

def calibrate(scores, times, normal, n=3, gap_seconds=60):
    streak = persistence(scores,times,n,gap_seconds).fillna(-np.inf)
    rank = np.sort(streak[normal].to_numpy())
    if len(rank) == 0:
        raise ValueError("Calibration needs labeled normal validation rows.")
    cutoff = float(rank[len(rank)-1-int(len(rank)*.01)])
    if not np.isfinite(cutoff):
        raise ValueError("No valid validation streak for threshold calibration.")
    return cutoff

def load_bundle():
    base = ROOT / "artifacts"
    metadata = json.loads((base / "model_card.json").read_text(encoding="utf-8"))
    if metadata["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(f"Use scikit-learn {metadata['sklearn_version']} (see requirements.txt).")
    binary = base / "voltguard_rf.joblib"
    with binary.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    if digest != metadata["model_sha256"]:
        raise RuntimeError("Bundled model checksum failed. Re-extract the trusted release ZIP.")
    # Never pass an upload or an arbitrary user-selected path to joblib.load.
    return joblib.load(binary), AlarmPolicy(**metadata["policy"]), metadata

def score_readings(frame, model, policy):
    data = validate_readings(frame)
    data["shading_score"] = model.predict_proba(causal_features(data,policy.gap_seconds))[:,1]
    score = persistence(data.shading_score,data.time,policy.consecutive,policy.gap_seconds)
    data["alert"] = score.gt(policy.cutoff)
    data["alert_start"] = data.alert & (
        ~data.alert.shift(fill_value=False) | data.time.diff().dt.total_seconds().gt(policy.gap_seconds))
    data["status"] = np.select([score.isna(),data.alert],["Warming up","Shading alert"],default="No alert")
    return data
