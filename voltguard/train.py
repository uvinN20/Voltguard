"""Reproduce the frozen rooftop binary detector and audit fixed chronological splits."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from urllib.request import urlretrieve
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, average_precision_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from voltguard.detector import (AlarmPolicy, FEATURES, ROOT, SIGNALS, TIMEZONE, causal_features,
                                calibrate, persistence, score_readings)

RAW = "dt2_electrical_production_inverter_1_with_faults.csv"
MD5 = "3648438f944539a68ab872fcaa81d76a"
URL = f"https://zenodo.org/records/7157425/files/{RAW}?download=1"

def get_raw(path):
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        pending = path.with_suffix(".part")
        urlretrieve(URL,pending)
        pending.replace(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f,"md5").hexdigest()!=MD5:
            raise ValueError("CSV checksum mismatch; use the official Zenodo dt2 file.")
    d = pd.read_csv(path,usecols=["time","Fault",*SIGNALS])
    d["time"] = pd.to_datetime(d.time,utc=True,errors="raise").dt.tz_convert(TIMEZONE)
    d = d.sort_values("time").reset_index(drop=True)
    if not d.time.is_unique or set(d.Fault.dropna()) != {0.,1.,2.1,2.2,2.3,3.1,3.2,4.}:
        raise ValueError("Unexpected source schema or class labels.")
    return chronological_parts(d)


def chronological_parts(d):
    """Assign whole known fault runs to chronological, disjoint periods."""
    d = d.copy()
    if d.time.isna().any() or not d.time.is_monotonic_increasing or not d.time.is_unique:
        raise ValueError("Chronological split requires sorted unique timestamps.")
    positive = d.Fault.gt(0)
    gap = d.time.diff().dt.total_seconds().gt(60)
    d["event_id"] = (positive & (~positive.shift(fill_value=False) | gap)).cumsum().where(positive)
    d["y"] = np.where(d.Fault.isna(),np.nan,positive.astype(int))
    cuts = [pd.Timestamp(f"2022-{month:02}-01",tz=TIMEZONE) for month in (3,4,6)]
    d["split"] = np.select([d.time.lt(c) for c in cuts],["Train","Validation","Test"],default="Later")
    if d.loc[positive].groupby("event_id").split.nunique().gt(1).any():
        raise ValueError("A fault event crossed a split boundary.")
    return {name:p.reset_index(drop=True) for name,p in d.groupby("split",sort=False)}

def fit(training,validation):
    normal = training[training.y.eq(0)]
    sample = pd.concat([training[training.y.eq(1)],normal.sample(n=min(len(normal),120_000),random_state=42)])
    model = make_pipeline(SimpleImputer(strategy="median"),RandomForestClassifier(
          n_estimators=100,max_depth=12,min_samples_leaf=20,max_features="sqrt",
          class_weight="balanced",random_state=42,n_jobs=4))
    # Compute deltas before row sampling to preserve the true previous reading.
    x_train = causal_features(training)
    model.fit(x_train.loc[sample.index],sample.y.astype(int))
    validation_score = probabilities(model,validation)
    cutoff = calibrate(validation_score,validation.time,validation.y.eq(0))
    return model, AlarmPolicy(cutoff), sample, x_train

def probabilities(model,part):
    return pd.Series(model.predict_proba(causal_features(part))[:,1],index=part.index)

def summarize(part,prob,policy,name):
    alarm = persistence(prob,part.time,policy.consecutive,policy.gap_seconds).gt(policy.cutoff)
    known = part.y.notna()
    y = part.loc[known,"y"].astype(int)
    tn,fp,fn,tp = confusion_matrix(y,alarm[known],labels=[0,1]).ravel()
    fault = part.y.eq(1)
    start = part[fault].groupby("event_id").time.min()
    first = part[fault&alarm].groupby("event_id").time.min()
    events = start.rename("start").to_frame().join(first.rename("first_alarm"))
    events["delay_seconds"] = (events.first_alarm-events.start).dt.total_seconds()
    nf = part.y.eq(0)&alarm
    gap = part.time.diff().dt.total_seconds().gt(policy.gap_seconds)
    episodes = int((nf & (~nf.shift(fill_value=False)|gap)).sum())
    days = part.loc[part.y.eq(0),"time"].dt.date.nunique()
    detected = events.delay_seconds.dropna()
    row = dict(split=name, normal_rows=int(tn+fp), shading_rows=int(tp+fn), unknown_rows=int((~known).sum()),
       tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),accuracy=(tn+tp)/len(y),
       fault_recall=float(tp/(tp+fn)) if tp+fn else None,
       precision=float(tp/(tp+fp)) if tp+fp and tp+fn else None,
       average_precision=average_precision_score(y,prob[known]) if tp+fn else None,
       normal_row_false_alarm_rate=float(fp/(tn+fp)),false_alarm_episodes=episodes,
       observed_normal_days=int(days),false_episodes_per_observed_day=episodes/days,
       events_total=len(events),events_hit=len(detected),
       median_detection_delay_s=float(detected.median()) if len(detected) else None,
       max_detection_delay_s=float(detected.max()) if len(detected) else None,
       first_time=part.time.min().isoformat(),last_time=part.time.max().isoformat())
    return row,events,alarm

def build(path,root):
    parts=get_raw(path)
    model,policy,fit_rows,x_train=fit(parts["Train"],parts["Validation"])
    out=root/"artifacts"; out.mkdir(parents=True,exist_ok=True)
    ev=root/"evidence"; ev.mkdir(parents=True,exist_ok=True)
    binary = out/"voltguard_rf.joblib"
    joblib.dump(model,binary,compress=3)
    with binary.open("rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
    meta=dict(sklearn_version=sklearn.__version__,python_version=platform.python_version(),
              source_md5=MD5,model_sha256=sha,features=FEATURES,policy=vars(policy),
              scope="Normal versus labeled shading on a single rooftop PV inverter")
    (out/"model_card.json").write_text(json.dumps(meta,indent=2)+"\n")
    rows=[]
    for name in ("Train","Validation","Test","Later"):
        p=parts[name]
        row,event,alarm=summarize(p,probabilities(model,p),policy,name)
        rows.append(row)
        if name=="Test":
            event.to_csv(ev/"heldout_shading_events.csv")
    defaults = model.predict(x_train.loc[fit_rows.index])
    fit_acc=accuracy_score(fit_rows.y.astype(int),defaults)
    fit_bal=balanced_accuracy_score(fit_rows.y.astype(int),defaults)
    (ev/"training_fit.json").write_text(json.dumps({
        "fit_rows":len(fit_rows),"default_prediction_training_accuracy":fit_acc,
        "default_prediction_training_balanced_accuracy":fit_bal},indent=2)+"\n")
    pd.DataFrame(rows).to_csv(ev/"fixed_split_evaluation.csv",index=False)
    (ev/"fixed_split_evaluation.json").write_text(json.dumps(rows,indent=2)+"\n")
    # Teaching examples deliberately selected from the scored interval; not additional evidence.
    test=parts["Test"]
    sample_dir=root/"data/sample"; sample_dir.mkdir(parents=True,exist_ok=True)
    for fn,from_,until in [("normal_morning.csv","2022-05-20 09:35","2022-05-20 10:05"),
                            ("shading_event.csv","2022-05-19 09:34","2022-05-19 10:06")]:
        lo,hi=(pd.Timestamp(x,tz=TIMEZONE) for x in (from_,until))
        clip=test[test.time.between(lo,hi)].loc[:,["time",*SIGNALS,"Fault"]]
        result=score_readings(clip,model,policy)
        clip.to_csv(sample_dir/fn,index=False)
        print(f"{fn}: {len(clip)} rows, {int(result.alert_start.sum())} alert episodes.")
    print(f"Threshold: {policy.cutoff:.10f}; training accuracy: {fit_acc:.6%}")
    print(pd.DataFrame(rows).drop(columns=["first_time","last_time"]).to_string(index=False))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",type=Path,default=ROOT/"data"/RAW)
    parser.add_argument("--output-root",type=Path,default=ROOT,help="Write model and evidence to this directory")
    args=parser.parse_args()
    build(args.csv,args.output_root)

if __name__=="__main__":
    main()
