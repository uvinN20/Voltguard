"""Check whether a later version of the original archive adds unseen fault dates."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

OLD_MD5 = "3648438f944539a68ab872fcaa81d76a"
NEW_MD5 = "79f7ca4af39347cf890b47f2b541e5f5"
TZ = "Indian/Reunion"


def read(path, expected):
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "md5").hexdigest()
    if digest != expected:
        raise ValueError(f"Archive checksum mismatch: {path.name}")
    d = pd.read_csv(path, usecols=["time", "Fault"])
    time = pd.to_datetime(d.time, format="ISO8601", utc=True, errors="raise").dt.tz_convert(TZ)
    if time.duplicated().any():
        raise ValueError(f"Non-unique timestamps in {path.name}.")
    return pd.Series(d.Fault.to_numpy(), index=pd.DatetimeIndex(time), name="fault").sort_index()


def audit(old, new):
    intersection = old.index.intersection(new.index)
    o, n = old.reindex(intersection), new.reindex(intersection)
    changed = (o.ne(n) & (o.notna() | n.notna()))
    delta = new.loc[~new.index.isin(old.index)]
    later = new.loc[new.index > old.index.max()]
    known_days = set(old.loc[old.gt(0)].index.date)
    recent_fault = new.loc[new.gt(0) & ~new.index.normalize().isin(pd.DatetimeIndex(old.index.normalize().unique()))]
    def summary(s):
        return {"rows": len(s), "first": s.index.min().isoformat() if len(s) else None,
                "last": s.index.max().isoformat() if len(s) else None,
                "normal": int(s.eq(0).sum()), "unknown": int(s.isna().sum()),
                "fault_rows": int(s.gt(0).sum()),
                "fault_code_counts": {str(k): int(v) for k, v in s[s.gt(0)].value_counts().sort_index().items()}}
    return {"original_md5": OLD_MD5, "latest_md5": NEW_MD5, "original": summary(old),
            "latest": summary(new), "overlapping_timestamps": len(intersection),
            "label_changes_at_overlapping_timestamps": int(changed.sum()),
            "additional_timestamps": summary(delta), "timestamps_after_original_endpoint": summary(later),
            "fault_dates_with_no_previous_readings": sorted({d.isoformat() for d in recent_fault.index.date}),
            "additional_fault_dates": sorted({d.isoformat() for d in set(new.loc[new.gt(0)].index.date) - known_days})}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("latest", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    report = audit(read(args.original, OLD_MD5), read(args.latest, NEW_MD5))
    args.result.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
