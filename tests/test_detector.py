import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from voltguard.detector import (ROOT, SIGNALS, FEATURES, causal_features, load_bundle,
                                persistence, score_readings, validate_readings)

def frame(times):
    return pd.DataFrame({"time":times, **{key:[float(i) for i in range(len(times))] for key in SIGNALS}})

def test_causal_features_reset_only_after_gap():
    d=validate_readings(frame(["2022-05-01T07:00:00+04:00","2022-05-01T07:01:00+04:00",
                               "2022-05-01T07:02:01+04:00"]))
    x=causal_features(d)
    assert x.columns.tolist()==FEATURES
    assert np.isnan(x.delta_Pg.iloc[0]) and x.delta_Pg.iloc[1]==1 and np.isnan(x.delta_Pg.iloc[2])

def test_three_readings_then_reset_and_strict_threshold():
    t=pd.Series(pd.to_datetime(["2022-05-01T00:00:00Z","2022-05-01T00:00:05Z",
        "2022-05-01T00:00:10Z","2022-05-01T00:01:11Z","2022-05-01T00:01:16Z",
        "2022-05-01T00:01:21Z"]))
    score=pd.Series([.9,.9,.9,.8,.9,.9])
    assert persistence(score,t).gt(.8).tolist()==[False,False,True,False,False,False]

@pytest.mark.parametrize("bad",[
    ["2022-05-01T09:35:00"],["2022-05-01T09:35:00+04:00","2022-05-01T05:35:00Z"],
    ["not-a-dateZ"]
])
def test_bad_timestamps_have_clear_errors(bad):
    with pytest.raises(ValueError,match="timezone|timestamps|Timestamps"):
        validate_readings(frame(bad))

def test_missing_and_nonnumeric_fields_are_rejected():
    data=frame(["2022-05-01T09:35:00Z"])
    with pytest.raises(ValueError,match="Missing CSV columns"):
        validate_readings(data.drop(columns="Pg"))
    data["Pg"]="bad"
    with pytest.raises(ValueError,match="numeric and finite"):
        validate_readings(data)

def test_upload_sort_and_ignored_label():
    data=frame(["2022-05-01T09:35:05Z","2022-05-01T09:35:00Z"]).assign(Fault=4)
    table=validate_readings(data)
    assert table.time.is_monotonic_increasing
    assert "Fault" not in table

def test_bundled_model_matches_both_demo_intents():
    model,policy,_=load_bundle()
    for fn,n in [("normal_morning.csv",0),("shading_event.csv",2)]:
        result=score_readings(pd.read_csv(ROOT/"data/sample"/fn),model,policy)
        assert result.alert_start.sum()==n
        assert result.status.iloc[0]=="Warming up"

def test_verified_evidence_matches_fixed_reproduction():
    rows={x["split"]:x for x in json.loads((ROOT/"evidence/fixed_split_evaluation.json").read_text())}
    assert [rows["Test"][s] for s in ["tn","fp","fn","tp"]]==[311791,5080,1831,6388]
    assert rows["Test"]["events_hit"]==rows["Test"]["events_total"]==6
    assert rows["Later"]["fault_recall"] is None
    assert rows["Later"]["shading_rows"]==0

def test_cli_output_is_parseable(tmp_path):
    output=tmp_path/"score.csv"
    r=subprocess.run([sys.executable,"-m","voltguard.score",
       str(ROOT/"data/sample/shading_event.csv"),str(output)],capture_output=True,text=True,cwd=ROOT)
    assert r.returncode==0,r.stderr
    assert pd.read_csv(output).alert_start.sum()==2

def test_streamlit_normal_and_shading_flows():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
    assert not app.exception
    assert next(m for m in app.metric if m.label=="Alert episodes").value=="2"
    app.radio[0].set_value("Normal demo").run()
    assert not app.exception
    assert next(m for m in app.metric if m.label=="Alert episodes").value=="0"
    app.radio[0].set_value("Upload CSV").run()
    assert not app.exception
    assert any("Up to 50,000 rows" in cap.value for cap in app.caption)

def test_dashboard_csv_upload_handler_and_error_message(monkeypatch):
    from io import BytesIO
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class Upload(BytesIO):
        @property
        def size(self):
            return len(self.getvalue())

    uploaded=(ROOT/"data/sample/shading_event.csv").read_bytes()
    monkeypatch.setattr(st,"file_uploader",lambda label, *a, **k: Upload(uploaded) if label == "Upload inverter CSV" else None)
    view=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
    view.radio[0].set_value("Upload CSV").run()
    assert not view.exception
    assert next(m for m in view.metric if m.label=="Alert episodes").value=="2"

    monkeypatch.setattr(st,"file_uploader",lambda label,*a,**k: Upload(b"time,Pg\n2022-03-01T08:00:00Z,12\n") if label == "Upload inverter CSV" else None)
    view.run()
    assert not view.exception
    assert any("Missing CSV columns" in e.value for e in view.error)

def test_research_replays_are_separate_from_live_detector():
    from streamlit.testing.v1 import AppTest
    view=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
    assert not view.exception
    assert view.selectbox[0].options==["2022-02-14","2022-02-15","2022-03-09","2022-05-19"]
    v=pd.read_csv(ROOT/"evidence/proposal/multiclass_mean.csv")
    assert .716 < v.loc[(v.features=="31 combined") & (v.model=="Random Forest"),"macro_f1"].item() < .718
