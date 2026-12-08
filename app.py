"""Voltguard local dashboard. Launch with: python -m streamlit run app.py"""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from voltguard.detector import ROOT, MAX_ROWS, SIGNALS, load_bundle, score_readings
from voltguard.blind_panel import render_blind_panel
from voltguard.diagnosis import (MAX_ELECTRICAL_ROWS, MAX_WEATHER_ROWS, WEATHER,
                                 diagnose, load_diagnosis, read_stream, summarize_upload)

st.set_page_config(page_title="Voltguard · Rooftop PV Monitor", page_icon="☀️", layout="wide")
st.title("Voltguard")
st.caption("Rooftop solar PV  /  Shading detection  /  Academic prototype")

@st.cache_resource
def model_bundle():
    return load_bundle()

try:
    model,policy,card=model_bundle()
except (OSError,ValueError,RuntimeError) as exc:
    st.error(f"Voltguard could not load the bundled model. {exc}")
    st.stop()

monitor,diagnostic,evidence,research,blind=st.tabs(
    ["Analyze telemetry","Shading type & power","Evaluation","Research replays","Blind test"])
with monitor:
    st.subheader("Analyze an inverter trace")
    st.caption("Choose a real archived sample or upload a CSV. Predictions run on this machine.")
    mode=st.radio("Data source",["Shading demo","Normal demo","Upload CSV"],horizontal=True)
    source=None
    if mode=="Upload CSV":
        st.caption("Columns: time (with UTC offset), Ia, Ig, Pg, Va, Vg, Fg. Up to 50,000 rows; no labels required.")
        source=st.file_uploader("Upload inverter CSV",type=["csv"],max_upload_size=12)
    else:
        source=ROOT/"data/sample"/("shading_event.csv" if mode=="Shading demo" else "normal_morning.csv")
        st.caption("A selected historical excerpt, not a live feed or an independent validation set.")
    if source is not None:
        try:
            if not isinstance(source,Path) and source.size > 12*1024**2:
                raise ValueError("CSV exceeds 12 MB.")
            df=pd.read_csv(source,nrows=MAX_ROWS+1)
            result=score_readings(df,model,policy)
        except (OSError,ValueError,pd.errors.ParserError) as exc:
            st.error(str(exc))
        else:
            local=result.copy()
            local["time"]=local.time.dt.tz_convert("Indian/Reunion")
            k1,k2,k3=st.columns(3)
            k1.metric("Readings analyzed",f"{len(local):,}")
            k2.metric("Alert episodes",f"{int(local.alert_start.sum()):,}")
            k3.metric("Latest state",local.status.iloc[-1])
            if not local.alert.any() and not local.status.eq("No alert").any():
                st.info("The detector needs more consecutive readings before it can assess this trace.")
            elif local.alert.any():
                st.warning("Possible shading detected. Check operating conditions before acting.")
            else:
                st.success("The detector did not raise an alert in this trace.")
            plot=local.set_index("time")
            left,right=st.columns(2)
            with left:
                st.markdown("**Measured AC power (W)**")
                st.line_chart(plot[["Pg"]])
            with right:
                st.markdown("**Shading score and configured cutoff**")
                st.line_chart(plot[["shading_score"]].assign(cutoff=policy.cutoff))
            st.caption(f"An alert needs {policy.consecutive} consecutive scores above {policy.cutoff:.4f}. A gap over {policy.gap_seconds} seconds restarts the count. Chart and table use Réunion local time.")
            st.markdown("**Alert starts**")
            starts=local.loc[local.alert_start,["time","Pg","shading_score","status"]]
            if starts.empty:
                st.write("No alert starts.")
            else:
                st.dataframe(starts,hide_index=True)
            st.download_button("Download scored CSV",local.to_csv(index=False).encode("utf-8"),
                               file_name="voltguard_scored_readings.csv",mime="text/csv")
@st.cache_resource
def diagnosis_bundle():
    return load_diagnosis()


with diagnostic:
    st.subheader("Analyze shading conditions and power")
    st.caption("Scores your uploaded telemetry locally. This experimental classifier is separate from the binary alarm.")
    st.caption("Subtype accuracy is not the binary alarm accuracy. No labeled Uniform shading was present in the later historical test.")
    diag_mode = st.radio("Diagnosis data source", ["Upload diagnosis CSVs", "Try synthetic example"], horizontal=True)
    diag_e = diag_w = diag_r = None
    if diag_mode == "Try synthetic example":
        st.caption("Synthetic readings for trying the workflow, not evidence of model accuracy.")
        sample = ROOT / "data/sample/diagnosis"
        diag_e, diag_w, diag_r = (sample / f"synthetic_{name}.csv" for name in ("electrical", "weather", "reference"))
    else:
        a, b, c = st.columns(3)
        with a:
            diag_e = st.file_uploader("Diagnosis electrical CSV", type=["csv"], max_upload_size=24)
            st.caption("Required: time, Ia, Ig, Pg, Va, Vg, Fg. Up to 50,000 rows.")
        with b:
            diag_w = st.file_uploader("Weather CSV", type=["csv"], max_upload_size=24)
            st.caption("For expected power: time, GTI, DTI, TA. Up to 250,000 rows.")
        with c:
            diag_r = st.file_uploader("Reference inverter CSV", type=["csv"], max_upload_size=24)
            st.caption("Optional: time, Pg. Reference input improved the historical power baseline.")
        st.caption("Give every timestamp a UTC offset or Z. Upload matching time ranges; Fault labels are not needed.")
    if diag_e is not None:
        try:
            models, _ = diagnosis_bundle()
            electrical = read_stream(diag_e, SIGNALS, MAX_ELECTRICAL_ROWS)
            weather = read_stream(diag_w, WEATHER, MAX_WEATHER_ROWS) if diag_w is not None else None
            peer = read_stream(diag_r, ["Pg"], MAX_ELECTRICAL_ROWS) if diag_r is not None else None
            diagnosis_result = diagnose(electrical, models, weather, peer)
            totals = summarize_upload(diagnosis_result)
            loss = totals["estimated_deficit_kwh"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted condition minutes", totals["condition_minutes"])
            m2.metric("Minutes with power estimate", totals["power_minutes"])
            m3.metric("Estimated positive deficit", f"{loss:.3f} kWh" if loss is not None else "Unavailable")
            if loss is None:
                st.info("No matching daylight weather with enough readings. Shading type can still be predicted from electrical data.")
            else:
                curve = diagnosis_result.set_index("minute_end")[["actual_ac_w", "expected_ac_w"]]
                st.line_chart(curve.rename(columns={"actual_ac_w": "Measured AC (W)", "expected_ac_w": "Expected healthy AC (W)"}))
            st.dataframe(diagnosis_result, hide_index=True)
            st.caption("Only observed minutes are counted. A positive deficit indicates estimated underperformance, not proof that shading caused it. Uniform shading has limited historical evidence; no hardware faults are diagnosed.")
            st.download_button("Download diagnosis CSV", diagnosis_result.to_csv(index=False).encode("utf-8"),
                               file_name="voltguard_diagnosis.csv", mime="text/csv")
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            st.error(f"Could not analyze diagnosis CSVs: {exc}")


with evidence:
    st.subheader("What was verified")
    records=json.loads((ROOT/"evidence/fixed_split_evaluation.json").read_text(encoding="utf-8"))
    test=next(x for x in records if x["split"]=="Test")
    later=next(x for x in records if x["split"]=="Later")
    fitted=json.loads((ROOT/"evidence/training_fit.json").read_text(encoding="utf-8"))
    cols=st.columns(4)
    cols[0].metric("Training accuracy",f'{fitted["default_prediction_training_accuracy"]:.2%}')
    cols[1].metric("Test shading recall",f'{test["fault_recall"]:.2%}')
    cols[2].metric("Test shading episodes hit",f'{test["events_hit"]}/{test["events_total"]}')
    cols[3].metric("Test normal rows flagged",f'{test["normal_row_false_alarm_rate"]:.2%}')
    st.write(f"April–May 2022 historical test accuracy: {test['accuracy']:.2%}. This is not a fresh blind test. The June-onward check has no labeled faults; it checks false alarms only.")
    st.write(f'Later labeled-normal check: {later["normal_row_false_alarm_rate"]:.2%} of normal rows flagged.')
    st.info("One inverter, Normal vs Shading. The model does not identify inverter hardware, PV-module, grid, or sensor faults, and is not a certified protection system.")
    st.download_button("Download fixed-split metrics", (ROOT/"evidence/fixed_split_evaluation.csv").read_bytes(),
                      file_name="voltguard_evaluation.csv", mime="text/csv")


    with st.expander("Six-model binary benchmark"):
        benchmark_path = ROOT / "evidence/binary_model_benchmark.csv"
        benchmark = pd.read_csv(benchmark_path)
        winner = benchmark.loc[benchmark.selected_on_march_validation].iloc[0]
        st.write(f"March selected {winner.model}. Historical test balanced accuracy: "
                 f"{winner.test_balanced_accuracy:.2%} (target: 75–80%).")
        st.caption("Balanced accuracy gives Normal and Shading equal weight. The live CSV demo still uses Random Forest.")
        columns = {
            "model": "Model",
            "test_balanced_accuracy": "Test balanced accuracy",
            "test_accuracy": "Test accuracy",
            "test_shading_recall": "Test shading recall",
        }
        shown = benchmark[list(columns)].rename(columns=columns)
        for column in list(columns.values())[1:]:
            shown[column] = shown[column].map(lambda x: f"{x:.2%}")
        st.dataframe(shown, hide_index=True)
        st.download_button("Download benchmark metrics", benchmark_path.read_bytes(),
                           file_name="voltguard_binary_benchmark.csv", mime="text/csv")


    with st.expander("Shading subtype target study"):
        base = ROOT / "evidence" / "proposal" / "subtype_target"
        past = json.loads((base / "nested_retrospective.json").read_text(encoding="utf-8"))
        forward = json.loads((base / "historical_test.json").read_text(encoding="utf-8"))
        left, right = st.columns(2)
        left.metric("Four-condition historical day-held-out score",
                    f"{past['pooled']['balanced_accuracy_present_classes']:.2%}")
        right.metric("April–May forward balanced accuracy",
                     f"{forward['balanced_accuracy_present_classes']:.2%}")
        st.caption("Balanced accuracy. Target: at least 75%. The forward dates have no labeled uniform shading. "
                   "Neither result is from a new blind dataset; these are research scores, not the bundled upload model.")
        st.download_button("Download subtype candidate results", (base / "candidate_validation.csv").read_bytes(),
                           file_name="voltguard_subtype_validation.csv", mime="text/csv")


with research:
    st.subheader("Archived research replays")
    st.caption("Selected held-out examples. The live CSV detector still issues binary shading alerts only.")
    a=pd.read_csv(ROOT/"data/sample/expected_power_replay.csv",parse_dates=["bin_end"])
    a=a.rename(columns={"Pg":"Measured AC power","expected_weather_pg_w":"Expected: weather",
                        "expected_weather_plus_peer_pg_w":"Expected: weather + reference"})
    st.markdown("**Measured and expected AC power (W)**")
    st.line_chart(a.set_index("bin_end")[["Measured AC power","Expected: weather","Expected: weather + reference"]])
    st.caption("May 19, 2022. The expected-power models were trained only on labeled healthy minutes before March.")
    d=pd.read_csv(ROOT/"data/sample/subtype_replay.csv")
    d["local_day"]=d.bin_end.str[:10]
    day=st.selectbox("Retrospective held-out date",sorted(d.local_day.unique()))
    selected=d[d.local_day.eq(day)]
    st.markdown("**Documented and predicted minute conditions**")
    groups=pd.crosstab(selected.y,selected.predicted).rename_axis(index="Documented",columns="Predicted")
    st.dataframe(groups)
    st.caption("Four-condition research classifier. Whole-day comparison used to rank models, not an independent test of the winner.")
    st.download_button("Download this retrospective trace", selected.drop(columns="local_day").to_csv(index=False).encode(),
                       file_name="voltguard_retrospective_minutes.csv",mime="text/csv")


with blind:
    render_blind_panel()
