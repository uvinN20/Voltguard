"""Causal electrical fluctuations and same-minute context for subtype modelling."""
import numpy as np
import pandas as pd

from research.preprocess import ELEC
from voltguard.detector import TIMEZONE

RAW_SIGNALS = ("Pg", "Ia", "Va")
SUB_MINUTE = [f"{c}_{s}_1m" for c in RAW_SIGNALS for s in ("sd", "range", "step")]
ER = ["voltage_ratio", "current_ratio", "power_variability"]
CR = ["peer_ratio", "peer_delta_w", "solar_ratio", "dc_solar_ratio", "peer_solar_ratio"]
WEATHER = ["GTI", "DTI", "TA", "peer_pg", "direct_tilt", "diffuse_fraction", "watts_per_gti"]
E_TARGET = ("Pg", "Va", "Ia", "eff_proxy", "Pg_sd_1m", "Ia_step_1m")
C_TARGET = ("peer_ratio", "solar_ratio", "peer_delta_w", "GTI")
HORIZONS = (5, 15)


def windows(columns):
    return [f"{c}_{s}{h}" for c in columns for h in HORIZONS for s in ("avg", "sd", "span")]


ELECTRICAL_FEATURES = [*ELEC, *SUB_MINUTE, *ER, *windows(E_TARGET)]
CONTEXT_FEATURES = [*ELECTRICAL_FEATURES, *WEATHER, *CR, *windows(C_TARGET)]


def subminute(electrical):
    """Aggregate fluctuation within completed minute, not across timestamps/gaps."""
    must = ["time", *RAW_SIGNALS]
    d = electrical[must].copy()
    d["t"] = pd.to_datetime(d.time, format="ISO8601", utc=True, errors="raise").dt.tz_convert(TIMEZONE)
    d = d.sort_values("t")
    d.index = d.t.dt.floor("min").dt.strftime("%Y-%m-%d %H:%M")
    g = d.groupby(level=0, sort=True)
    steps = d[list(RAW_SIGNALS)].diff().abs()
    steps.loc[~(d.index == d.index.to_series().shift().to_numpy()) | d.t.diff().dt.total_seconds().gt(15)] = np.nan
    counts = g[list(RAW_SIGNALS)].count().ge(6)
    vals = {}
    for c in RAW_SIGNALS:
        vals[f"{c}_sd_1m"] = g[c].std().where(counts[c])
        vals[f"{c}_range_1m"] = (g[c].max() - g[c].min()).where(counts[c])
        vals[f"{c}_step_1m"] = steps[c].groupby(level=0, sort=True).mean().where(counts[c])
    return pd.DataFrame(vals)


def richer_features(minutes, detail):
    d = minutes.join(detail).sort_index()
    r = {}
    r["voltage_ratio"] = d.Va / d.Vg.where(d.Vg.ge(100))
    r["current_ratio"] = d.Ig / d.Ia.where(d.Ia.ge(.2))
    r["power_variability"] = d.Pg_sd_1m / d.Pg.abs().where(d.Pg.abs().ge(30))
    r["peer_ratio"] = d.Pg / d.peer_pg.where(d.peer_pg.ge(60))
    r["peer_delta_w"] = (d.Pg - d.peer_pg).where(d.peer_pg.ge(60))
    r["solar_ratio"] = d.Pg / d.GTI.where(d.GTI.ge(60))
    r["dc_solar_ratio"] = d.dc_w / d.GTI.where(d.GTI.ge(60))
    r["peer_solar_ratio"] = d.peer_pg / d.GTI.where(d.GTI.ge(60))
    d = d.join(pd.DataFrame(r))
    day = d.bin_start.dt.date
    seg = (day.ne(day.shift()) | d.bin_start.diff().ne(pd.Timedelta(minutes=1))).cumsum()
    new = {}
    for c in (*E_TARGET, *C_TARGET):
        for h in HORIZONS:
            w = d.groupby(seg, sort=False)[c].rolling(h, min_periods=h)
            new[f"{c}_avg{h}"] = w.mean().droplevel(0)
            new[f"{c}_sd{h}"] = w.std().droplevel(0)
            new[f"{c}_span{h}"] = w.max().droplevel(0) - w.min().droplevel(0)
    return d.join(pd.DataFrame(new))
