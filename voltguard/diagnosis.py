"""Score uploaded electrical, weather and reference telemetry in one-minute bins."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import BinaryIO

import joblib
import numpy as np
import pandas as pd
import sklearn

from research.preprocess import CLASSES, ELEC, S, W, make_features
from voltguard.detector import ROOT, TIMEZONE

WEATHER = ("GTI", "DTI", "TA")
PEER = (*WEATHER, "peer_pg")
MIN_GTI = 50.0
MIN_ELECTRICAL = 6
MIN_WEATHER = 30
MAX_ELECTRICAL_ROWS = 50_000
MAX_WEATHER_ROWS = 250_000
MAX_BYTES = 24 * 1024 * 1024
MODEL = "voltguard_diagnosis.joblib"
CARD = "diagnosis_card.json"


@dataclass(frozen=True)
class Models:
    condition: object
    weather: object
    weather_peer: object


def load_diagnosis(root=ROOT):
    """Load only the trusted, shipped bundle; never deserialize an upload."""
    path = root / "artifacts"
    card = json.loads((path / CARD).read_text(encoding="utf-8"))
    if card["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(f"Use scikit-learn {card['sklearn_version']} for the diagnosis bundle.")
    file = path / MODEL
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != card["model_sha256"]:
            raise RuntimeError("Diagnosis model checksum failed. Re-extract the release ZIP.")
    models = joblib.load(file)
    if (tuple(models.condition.feature_names_in_) != tuple(ELEC)
            or tuple(models.weather.feature_names_in_) != WEATHER
            or tuple(models.weather_peer.feature_names_in_) != PEER
            or set(models.condition.classes_) != set(CLASSES)):
        raise RuntimeError("Bundled diagnosis model does not match its documented inputs.")
    return models, card


def read_stream(source: Path | BinaryIO, columns, max_rows, *, max_bytes=MAX_BYTES):
    """Read only input columns, ignoring labels and other uploaded fields."""
    size = Path(source).stat().st_size if isinstance(source, (str, Path)) else getattr(source, "size", None)
    if size is not None and size > max_bytes:
        raise ValueError(f"CSV exceeds the {max_bytes // (1024 * 1024)} MiB limit.")
    if hasattr(source, "seek"):
        source.seek(0)
    return pd.read_csv(source, usecols=lambda c: c in ("time", *columns), nrows=max_rows + 1)


def minute_groups(frame, fields, stream, limit, minimum):
    required = ["time", *fields]
    absent = set(required) - set(frame)
    if absent:
        raise ValueError(f"{stream} CSV missing columns: {', '.join(sorted(absent))}.")
    if not 1 <= len(frame) <= limit:
        raise ValueError(f"{stream} CSV must have 1 to {limit:,} rows.")
    raw_time = frame.time.astype(str).str.strip()
    if not raw_time.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).all():
        raise ValueError(f"{stream} timestamps need an explicit UTC offset or Z.")
    time = pd.to_datetime(raw_time, format="ISO8601", utc=True, errors="coerce")
    if time.isna().any() or time.duplicated().any():
        raise ValueError(f"{stream} timestamps must be valid and unique.")
    raw = frame[list(fields)]
    numeric = raw.apply(pd.to_numeric, errors="coerce")
    if (raw.notna() & numeric.isna()).any().any() or np.isinf(numeric.to_numpy()).any():
        raise ValueError(f"{stream} readings must be finite numbers or empty.")
    index = time.dt.tz_convert(TIMEZONE).dt.floor("min").dt.strftime("%Y-%m-%d %H:%M")
    by = numeric.groupby(index, sort=True)
    means, count = by.mean().where(by.count().ge(minimum)), by.size()
    return means, count


def build_live_features(electrical, weather=None, peer=None, *,
                        electrical_limit=MAX_ELECTRICAL_ROWS, weather_limit=MAX_WEATHER_ROWS):
    minute, n = minute_groups(electrical, S, "Electrical", electrical_limit, MIN_ELECTRICAL)
    minute["n"] = n
    if weather is not None:
        weather_bins, _ = minute_groups(weather, WEATHER, "Weather", weather_limit, MIN_WEATHER)
        minute = minute.join(weather_bins)
    if peer is not None:
        peer_bins, peer_n = minute_groups(peer, ("Pg",), "Reference inverter",
                                          electrical_limit, MIN_ELECTRICAL)
        minute = minute.join(peer_bins.Pg.rename("peer_pg")).join(peer_n.rename("peer_n"))
    # Same feature generator as the historical research; unused optional
    # fields stay missing rather than borrowing readings across timestamps.
    for field in [*W, "peer_pg", "peer_n"]:
        if field not in minute:
            minute[field] = np.nan
    return make_features(minute)


def diagnose(electrical, models, weather=None, peer=None):
    d = build_live_features(electrical, weather, peer)
    usable = d[S].notna().all(axis=1)
    out = pd.DataFrame(index=d.index)
    out["minute_end"] = d.bin_end
    out["electrical_readings"] = d.n
    out["predicted_condition"] = "Insufficient electrical data"
    if usable.any():
        out.loc[usable, "predicted_condition"] = models.condition.predict(d.loc[usable, ELEC])
    out["actual_ac_w"] = d.Pg
    out["expected_ac_w"] = np.nan
    out["power_estimate_source"] = "Unavailable: insufficient electrical data"
    out.loc[usable, "power_estimate_source"] = "Unavailable: no matching weather"
    weather_ok = usable & d[list(WEATHER)].notna().all(axis=1)
    out.loc[weather_ok & d.GTI.lt(MIN_GTI), "power_estimate_source"] = "Unavailable: low daylight"
    daylight = weather_ok & d.GTI.ge(MIN_GTI)
    with_peer = daylight & d.peer_pg.notna()
    weather_only = daylight & ~with_peer
    for rows, estimator, fields, label in [
        (weather_only, models.weather, WEATHER, "Weather only"),
        (with_peer, models.weather_peer, PEER, "Weather + reference inverter"),
    ]:
        if rows.any():
            out.loc[rows, "expected_ac_w"] = np.maximum(0, estimator.predict(d.loc[rows, list(fields)]))
            out.loc[rows, "power_estimate_source"] = label
    out["estimated_positive_deficit_w"] = (out.expected_ac_w - out.actual_ac_w).clip(lower=0)
    out["estimated_positive_deficit_kwh"] = out.estimated_positive_deficit_w / 60_000
    return out.reset_index(drop=True)


def summarize_upload(result):
    usable = result.expected_ac_w.notna()
    return {
        "condition_minutes": int(result.predicted_condition.ne("Insufficient electrical data").sum()),
        "power_minutes": int(usable.sum()),
        "estimated_deficit_kwh": float(result.estimated_positive_deficit_kwh.sum()) if usable.any() else None,
    }
