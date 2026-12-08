"""Voltguard local dashboard. Launch with: python -m streamlit run app.py"""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from voltguard.detector import ROOT, MAX_ROWS, load_bundle, score_readings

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

monitor,evidence,research=st.tabs(["Analyze telemetry","Evaluation","Research replays"])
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
