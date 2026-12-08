"""Local Streamlit intake and coverage gate for the frozen blind-test evaluator."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st

from research.preprocess import CLASSES
from voltguard.blind_eval import POLICY, evaluate, preflight
from voltguard.detector import ROOT

FILES = (
    ("electrical", "Blind electrical CSV", "csv", 256),
    ("weather", "Blind weather CSV", "csv", 256),
    ("reference", "Blind reference inverter CSV", "csv", 256),
    ("annotations", "Verified fault labels CSV", "csv", 16),
    ("manifest", "Test data provenance JSON", "json", 1),
)
STATE_KEY = "blind_form_results"


def percent(value):
    return f"{value:.2%}" if value is not None else "Not available"


def coverage_table(report):
    recall = report.get("recall_by_condition")
    return pd.DataFrame([{
        "Condition": name,
        "Label dates": report["label_start_dates_by_condition"][name],
        "Eligible labelled minutes": report["scored_minutes_by_condition"][name],
        "Weather + reference coverage": percent(report["weather_reference_coverage_by_condition"][name]),
        "Meets coverage rules": "Yes" if report["protocol_conditions_met"][name] else "No",
        **({"Recall": percent(recall[name])} if recall is not None else {}),
    } for name in CLASSES])


def run_uploads(uploads, *, check_only):
    """Use controlled temporary filenames; do not write any files to the project."""
    with TemporaryDirectory(prefix="voltguard-field-test-") as root:
        temp = Path(root)
        files = {}
        for name, _, ext, _ in FILES:
            path = temp / f"{name}.{ext}"
            with path.open("wb") as out:
                out.write(uploads[name].getbuffer())
            files[name] = path
        if check_only:
            return {"coverage": preflight(**files)}
        output = temp / "evaluation"
        report = evaluate(**files, output=output, require_coverage=True)
        return {"coverage": report, "score": report,
                "report_bytes": (output / "validation_report.json").read_bytes(),
                "predictions_bytes": (output / "labelled_predictions.csv").read_bytes()}


def render_blind_panel():
    st.subheader("Independent blind test")
    st.caption("Local scoring with the frozen Extra Trees candidate. The live alarms are unchanged. "
               "Use real recordings and labels set independently before scoring.")
    with st.expander("Get the blank input templates"):
        template = ROOT / "data" / "templates" / "independent_test"
        for filename in ("electrical.csv", "weather.csv", "reference.csv", "labels.csv", "provenance.json"):
            st.download_button(f"Download {filename}", (template / filename).read_bytes(), file_name=filename,
                               key=f"blind_template_{filename}", on_click="ignore")
    uploads = {name: st.file_uploader(label, type=[ext], max_upload_size=mb, key=f"blind_file_{name}")
               for name, label, ext, mb in FILES}
    sig = tuple(None if f is None else (getattr(f, "file_id", id(f)), f.name, f.size) for f in uploads.values())
    state = st.session_state.get(STATE_KEY, {})
    if state.get("signature") != sig:
        state = {"signature": sig}
        st.session_state[STATE_KEY] = state
    missing = [label for name, label, _, _ in FILES if uploads[name] is None]
    if missing:
        st.info("Waiting for: " + ", ".join(missing) + ".")
        return

    checked = state.get("coverage", {}).get("all_conditions_have_sufficient_coverage", False)
    left, right = st.columns(2)
    check = left.button("Check data coverage", key="blind_preflight")
    run = right.button("Run frozen blind test", key="blind_run", disabled=not checked)
    if check or run:
        try:
            with st.spinner("Checking labels and telemetry…" if check else "Scoring the frozen candidate…"):
                result = run_uploads(uploads, check_only=check)
            # Clear old results on a new check, so no previous score remains attached to this input.
            state = {"signature": sig, **result}
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            state = {"signature": sig, "error": str(exc)}
        st.session_state[STATE_KEY] = state
        if check and state.get("coverage", {}).get("all_conditions_have_sufficient_coverage"):
            st.rerun()

    if "error" in state:
        st.error(f"Blind test not run: {state['error']}")
    if "coverage" not in state:
        return

    coverage = state["coverage"]
    dataset_id = coverage.get("dataset_id", coverage.get("reported_provenance", {}).get("dataset_id", ""))
    st.text(f"Dataset: {dataset_id}")
    st.dataframe(coverage_table(coverage), hide_index=True)
    st.caption(f"Per condition: at least {POLICY['min_label_dates_per_condition']} label dates, "
               f"{POLICY['min_minutes_per_condition']} labelled minutes and "
               f"{POLICY['min_matched_context_fraction_per_condition']:.0%} matched context.")
    if not coverage["all_conditions_have_sufficient_coverage"]:
        st.warning("Not enough data for the full four-condition test. Add recordings or verified labels "
                   "for the rows marked No. No model score was calculated.")
        return
    if "score" not in state:
        st.success("Coverage check passed. No model score has been calculated; select Run frozen blind test.")
        return
    result = state["score"]
    st.metric("Independent balanced accuracy", percent(result["balanced_accuracy_all_four"]))
    target = result["policy"]["target_balanced_accuracy"]
    if result["passes_75_percent_protocol"]:
        st.success(f"The supplied dataset meets the {target:.0%} balanced-accuracy target.")
    else:
        st.warning(f"The supplied dataset did not meet the {target:.0%} balanced-accuracy target.")
    st.caption("Save this first result. Do not tune the model and then reuse these labels as a blind set.")
    st.download_button("Download independent test report", state["report_bytes"],
                       file_name="validation_report.json", mime="application/json", on_click="ignore")
    st.download_button("Download labelled predictions", state["predictions_bytes"],
                       file_name="labelled_predictions.csv", mime="text/csv", on_click="ignore")
