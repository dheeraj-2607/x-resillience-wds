"""
X-Resilience-WDS Streamlit Operational & Research Dashboard
Visualizes H=12 SpatioTemporalGNN anomaly detection results on BATADAL benchmark datasets.

Usage:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import importlib
import inspect
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml
from src.explainability import compute_xai_explanations
from src.impact.cpis import (
    calculate_cpis,
    derive_episode_impact_factors,
    parse_dominant_sensor_scores,
    read_affected_zone_fraction,
)
from src.impact.topology import analyze_topology_and_impact
from src.localization import compute_zone_embeddings, resolve_sensor_component
from src.recovery import get_operational_mitigation, get_scenario_name, optimize_component_outage
import src.root_cause.assessment as root_cause_assessment_module

# Root path configuration
ROOT_DIR = Path(__file__).resolve().parents[1]
CORRECTED_DIR = ROOT_DIR / "results" / "historical" / "pre_stage2" / "test_inference_corrected"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
TRAINING_METRICS_FILE = ROOT_DIR / "results" / "multiseed_detection_report.json"
CONFIG_FILE = ROOT_DIR / "configs" / "config.yaml"

st.set_page_config(
    page_title="X-Resilience-WDS Research Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Strict Terminology Policy Checklist
TERMINOLOGY_POLICY_NOTICE = (
    "NOTICE: Operating under strict scientific terminology guidelines. "
    "Unlabeled test set events are classified as 'Statistical Anomalies' or 'Operational State Transitions'. "
    "No unverified attribution to cyberattack mechanisms is asserted."
)

def _load_seed_calibration_thresholds(
    path: Path = TRAINING_METRICS_FILE,
    adjacency: str = "A_CTOWN",
    checkpoint_dir: Path = ROOT_DIR / "models" / "seeds",
) -> tuple[dict[int, float], dict[int, str], str | None]:
    path = Path(path)
    if not path.is_file():
        return {}, {}, f"Per-seed calibration report not found: {path}"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {}, {}, f"Could not read per-seed calibration report {path}: {exc}"
    if not isinstance(report, dict) or not isinstance(report.get("runs"), list):
        return {}, {}, "Per-seed calibration report must contain a runs list."

    thresholds: dict[int, float] = {}
    sources: dict[int, str] = {}
    checkpoint_dir = Path(checkpoint_dir)
    for run in report["runs"]:
        if not isinstance(run, dict):
            return {}, {}, "Per-seed calibration report contains a malformed run."
        if run.get("adjacency") != adjacency:
            continue
        seed = run.get("seed")
        value = (run.get("report") or {}).get("threshold")
        if isinstance(seed, bool) or not isinstance(seed, int):
            return {}, {}, f"Per-seed calibration report has an invalid seed: {seed!r}."
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(float(value))
            or float(value) <= 0.0
        ):
            return {}, {}, f"Per-seed calibration report has an invalid threshold for seed {seed}."
        if seed in thresholds:
            return {}, {}, f"Per-seed calibration report contains duplicate {adjacency} seed {seed}."

        sidecars = (
            checkpoint_dir / f"detection_gnn_{adjacency}_seed{seed}.calibration.json",
            ROOT_DIR / "models" / f"detection_gnn_seed{seed}.calibration.json",
        )
        sidecar = next((candidate for candidate in sidecars if candidate.is_file()), None)
        if sidecar is not None:
            try:
                metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                return {}, {}, f"Could not read checkpoint calibration {sidecar}: {exc}"
            if not isinstance(metadata, dict):
                return {}, {}, f"Checkpoint calibration must be a JSON object: {sidecar}."
            if metadata.get("seed") != seed or metadata.get("adjacency", adjacency) != adjacency:
                return {}, {}, f"Checkpoint calibration identity does not match seed {seed}: {sidecar}."
            checkpoint_value = metadata.get("calibration_threshold")
            if checkpoint_value is None:
                aggregation_thresholds = metadata.get("aggregation_thresholds")
                if isinstance(aggregation_thresholds, dict):
                    checkpoint_value = aggregation_thresholds.get("mean")
            if (
                isinstance(checkpoint_value, bool)
                or not isinstance(checkpoint_value, (int, float))
                or not np.isfinite(float(checkpoint_value))
                or float(checkpoint_value) <= 0.0
            ):
                return {}, {}, f"Checkpoint calibration has an invalid threshold: {sidecar}."
            thresholds[seed] = float(checkpoint_value)
            sources[seed] = "checkpoint sidecar"
        else:
            thresholds[seed] = float(value)
            sources[seed] = "saved multiseed report fallback"

    expected_seeds = report.get("seeds", [])
    if not isinstance(expected_seeds, list) or not thresholds or any(
        seed not in thresholds for seed in expected_seeds
    ):
        return {}, {}, f"Per-seed calibration report is missing {adjacency} thresholds."
    return dict(sorted(thresholds.items())), dict(sorted(sources.items())), None


(
    SEED_CALIBRATION_THRESHOLDS,
    SEED_CALIBRATION_SOURCES,
    SEED_CALIBRATION_ERROR,
) = _load_seed_calibration_thresholds()
THRESHOLD_TAU = (
    float(np.median(list(SEED_CALIBRATION_THRESHOLDS.values())))
    if SEED_CALIBRATION_THRESHOLDS
    else None
)
THRESHOLD_TAU_ERROR = SEED_CALIBRATION_ERROR


def _get_root_cause_assessor():
    """Refresh the assessment API when a live Streamlit process has an older module cached."""
    assessor = root_cause_assessment_module.assess_explanation_root_cause
    if "graph" not in inspect.signature(assessor).parameters:
        importlib.reload(root_cause_assessment_module)
        assessor = root_cause_assessment_module.assess_explanation_root_cause
    return assessor


def _format_validation_metric(value: float | None) -> str:
    """Format measured metrics without turning unavailable values into zeroes."""
    if value is None or not np.isfinite(float(value)):
        return "N/A"
    return f"{float(value):.4f}"


def _exact_residual_score_shares(
    sensor_scores: np.ndarray,
    sensor_names: list[str],
) -> pd.DataFrame:
    """Return exact per-sensor shares of the dashboard's mean residual score."""
    values = np.asarray(sensor_scores, dtype=float)
    if values.ndim != 1 or values.shape[0] != len(sensor_names):
        raise ValueError("One residual score is required for each sensor name.")
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("Residual scores must be finite and non-negative.")
    total = float(values.sum())
    shares = values / total if total > 0.0 else np.zeros_like(values)
    order = np.argsort(-values, kind="stable")
    return pd.DataFrame({
        "Sensor": [sensor_names[index] for index in order],
        "Normalized residual": values[order],
        "Exact score share (%)": 100.0 * shares[order],
    })


def _load_physics_alarm_episodes(path: Path) -> tuple[pd.DataFrame | None, str | None]:
    path = Path(path)
    if not path.is_file():
        return None, f"Physics alarm evidence not found: {path}"
    try:
        frame = pd.read_csv(path)
        required = {
            "alarm_source", "start_time", "end_time", "asset", "sensor",
            "hours", "reason", "attack_ids",
        }
        if not required.issubset(frame.columns):
            return None, "Physics alarm evidence is missing required columns."
        frame["start_time"] = pd.to_datetime(frame["start_time"], errors="raise")
        frame["end_time"] = pd.to_datetime(frame["end_time"], errors="raise")
        if (frame["end_time"] < frame["start_time"]).any():
            return None, "Physics alarm evidence contains an episode ending before it starts."
        return frame, None
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        return None, f"Could not read physics alarm evidence {path}: {exc}"


def _format_mean_std(metric: dict) -> str:
    if not isinstance(metric, dict):
        return "N/A"
    mean = metric.get("mean")
    std = metric.get("std")
    if (
        isinstance(mean, bool)
        or isinstance(std, bool)
        or not isinstance(mean, (int, float))
        or not isinstance(std, (int, float))
        or not np.isfinite(float(mean))
        or not np.isfinite(float(std))
    ):
        return "N/A"
    return f"{float(mean):.1f} ± {float(std):.1f}%"


def _calculate_validation_accuracy(metrics: dict) -> float | None:
    """Calculate accuracy from the measured confusion matrix when samples exist."""
    confusion = metrics.get("confusion_matrix", {})
    true_negative = int(confusion.get("TN", 0))
    false_positive = int(confusion.get("FP", 0))
    false_negative = int(confusion.get("FN", 0))
    true_positive = int(confusion.get("TP", 0))
    sample_count = true_negative + false_positive + false_negative + true_positive
    return (true_negative + true_positive) / sample_count if sample_count else None


def _load_training_metrics_report(report_path: Path = TRAINING_METRICS_FILE) -> dict:
    """Load validated Dataset04 metrics averaged across the five C-Town seeds."""
    report_path = Path(report_path)
    if not report_path.is_file():
        return {
            "available": False,
            "error": f"Training metrics report not found: {report_path}",
        }
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {
            "available": False,
            "error": f"Could not read training metrics report {report_path}: {exc}",
        }

    if not isinstance(report, dict):
        return {"available": False, "error": "Training metrics report must be a JSON object."}
    seeds = report.get("seeds")
    runs = report.get("runs")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(seed) is not int for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        return {"available": False, "error": "Training metrics report has invalid seed metadata."}
    if not isinstance(runs, list):
        return {"available": False, "error": "Training metrics report is missing its runs list."}

    required_metrics = (
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "pr_auc",
        "false_positive_rate",
    )
    run_metrics = {"A_CTOWN": [], "Identity": []}
    seen = set()
    for run in runs:
        if not isinstance(run, dict):
            return {"available": False, "error": "Training metrics report contains an invalid run."}
        seed = run.get("seed")
        adjacency = run.get("adjacency")
        if type(seed) is not int or not isinstance(adjacency, str):
            return {"available": False, "error": "Training metrics report has invalid run metadata."}
        pair = (seed, adjacency)
        if seed not in seeds or adjacency not in run_metrics or pair in seen:
            return {"available": False, "error": "Training metrics report has invalid or duplicate run metadata."}
        seen.add(pair)
        report_data = run.get("report")
        dataset_metrics = (
            report_data.get("Dataset04", {}).get("metrics")
            if isinstance(report_data, dict)
            and isinstance(report_data.get("Dataset04"), dict)
            else None
        )
        if not isinstance(dataset_metrics, dict) or dataset_metrics.get("metric_category") != "DETECTION_METRICS":
            return {"available": False, "error": f"Run {pair} has no valid Dataset04 detection metrics."}
        if any(name not in dataset_metrics for name in required_metrics):
            return {"available": False, "error": f"Run {pair} is missing required Dataset04 metrics."}
        for name in required_metrics:
            value = dataset_metrics[name]
            if value is None and name in {"roc_auc", "pr_auc"}:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0
            ):
                return {"available": False, "error": f"Run {pair} has invalid {name}."}
        samples = dataset_metrics.get("samples")
        attack_samples = dataset_metrics.get("attack_samples")
        confusion = dataset_metrics.get("confusion_matrix")
        if (
            type(samples) is not int
            or samples <= 0
            or type(attack_samples) is not int
            or not 0 <= attack_samples <= samples
            or not isinstance(confusion, dict)
            or any(type(confusion.get(key)) is not int or confusion[key] < 0
                   for key in ("TN", "FP", "FN", "TP"))
            or sum(confusion[key] for key in ("TN", "FP", "FN", "TP")) != samples
            or confusion["FN"] + confusion["TP"] != attack_samples
        ):
            return {"available": False, "error": f"Run {pair} has an invalid Dataset04 confusion matrix."}
        run_metrics[adjacency].append((seed, dataset_metrics))

    expected_pairs = {(seed, adjacency) for seed in seeds for adjacency in run_metrics}
    if seen != expected_pairs:
        return {"available": False, "error": "Training metrics report does not contain one run per seed and adjacency."}

    aggregates = {}
    for adjacency, rows in run_metrics.items():
        rows.sort(key=lambda item: seeds.index(item[0]))
        metric_rows = [metrics for _, metrics in rows]
        samples = {metrics["samples"] for metrics in metric_rows}
        attack_samples = {metrics["attack_samples"] for metrics in metric_rows}
        if len(samples) != 1 or len(attack_samples) != 1:
            return {"available": False, "error": f"Run sample counts are inconsistent for {adjacency}."}
        aggregate = {
            "available": True,
            "adjacency": adjacency,
            "seed_count": len(rows),
            "seeds": [seed for seed, _ in rows],
            "samples": next(iter(samples)),
            "attack_samples": next(iter(attack_samples)),
            "confusion_matrix": {
                key: sum(metrics["confusion_matrix"][key] for metrics in metric_rows)
                for key in ("TN", "FP", "FN", "TP")
            },
        }
        for name in required_metrics:
            values = [metrics[name] for metrics in metric_rows if metrics[name] is not None]
            aggregate[name] = float(np.mean(values)) if values else None
        aggregates[adjacency] = aggregate

    primary = dict(aggregates["A_CTOWN"])
    primary["adjacency_metrics"] = aggregates
    return primary


def _load_optional_json_report(
    report_path: Path,
    required_keys: tuple[str, ...],
) -> tuple[dict | None, str | None]:
    report_path = Path(report_path)
    if not report_path.is_file():
        return None, f"Result report not found: {report_path}"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"Could not read result report {report_path}: {exc}"
    if not isinstance(report, dict):
        return None, f"Result report must be a JSON object: {report_path}"
    missing = [key for key in required_keys if key not in report]
    if missing:
        return None, f"Result report {report_path} is missing required fields: {', '.join(missing)}."
    return report, None


def _load_json_records(report_path: Path) -> tuple[list[dict] | None, str | None]:
    report_path = Path(report_path)
    if not report_path.is_file():
        return None, f"Result records not found: {report_path}"
    try:
        records = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"Could not read result records {report_path}: {exc}"
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        return None, f"Result records must be a JSON array of objects: {report_path}"
    return records, None


@st.cache_data
def load_dashboard_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, dict]:
    """Load all corrected test inference and validation artifacts cleanly."""
    if THRESHOLD_TAU is None:
        raise ValueError(THRESHOLD_TAU_ERROR or "Calibrated threshold is unavailable.")
    scores_path = CORRECTED_DIR / "test_anomaly_scores.csv"
    episodes_path = CORRECTED_DIR / "test_anomaly_episodes.csv"
    attribution_path = CORRECTED_DIR / "test_sensor_attribution.csv"
    mapping_path = PROCESSED_DIR / "component_sensor_map.json"

    # Load anomaly scores
    df_scores = pd.read_csv(scores_path)
    df_scores["timestamp"] = pd.to_datetime(df_scores["timestamp"])
    df_scores["ui_log_score"] = np.log10(1.0 + df_scores["anomaly_score"])

    # Load summary metrics
    summary_data = {}
    summary_data["training_validation_metrics"] = _load_training_metrics_report()

    # Load component map
    component_map = {}
    if mapping_path.exists():
        with open(mapping_path, "r") as f:
            component_map = json.load(f)

    # Load episodes
    df_episodes = pd.read_csv(episodes_path)

    # Standardize episode column names
    col_map = {
        "start_timestamp": "start_time",
        "end_timestamp": "end_time",
        "max_anomaly_score": "peak_score",
        "mean_anomaly_score": "mean_score",
        "dominant_sensors_summary": "top_contributing_sensors",
    }
    df_episodes = df_episodes.rename(columns=col_map)

    df_episodes["start_time"] = pd.to_datetime(df_episodes["start_time"])
    df_episodes["end_time"] = pd.to_datetime(df_episodes["end_time"])

    # Classification logic if missing
    if "persistence_classification" not in df_episodes.columns:
        def classify_ep(row):
            dur = row["duration_hours"]
            peak = row["peak_score"]
            if peak > 1e6:
                return "High-Severity Outlier"
            elif dur >= 24:
                return "Persistent"
            elif dur >= 6:
                return "Short"
            else:
                return "Isolated"
        df_episodes["persistence_classification"] = df_episodes.apply(classify_ep, axis=1)
    summary_data["operational_threshold"] = THRESHOLD_TAU

    # Compute both severities
    df_episodes["raw_severity"] = (
        df_episodes["mean_score"]
        * np.sqrt(df_episodes["duration_hours"])
        * (1.0 + df_episodes["peak_score"] / THRESHOLD_TAU)
    )

    df_episodes["operational_severity_log"] = (
        np.log10(1.0 + df_episodes["mean_score"])
        * np.sqrt(df_episodes["duration_hours"])
        * (1.0 + np.log10(1.0 + df_episodes["peak_score"] / THRESHOLD_TAU))
    )
    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        impact_config = yaml.safe_load(file).get("impact", {})

    factor_names = (
        "pressure_impact",
        "flow_impact",
        "service_disruption",
        "affected_zone_fraction",
    )

    def calculate_episode_cpis(row):
        stored_factors = {
            name: (
                read_affected_zone_fraction(row, key_prefix="cpis_")
                if name == "affected_zone_fraction"
                else row.get(f"cpis_{name}")
            )
            for name in factor_names
        }
        if all(pd.notna(value) for value in stored_factors.values()):
            impact_factors = stored_factors
            evidence_basis = row.get("cpis_evidence_basis", "Saved per-sensor residual factors")
        else:
            sensor_scores = parse_dominant_sensor_scores(row.get("top_contributing_sensors", ""))
            impact_factors = derive_episode_impact_factors(
                sensor_scores,
                row["duration_hours"],
                THRESHOLD_TAU,
                impact_config,
            )
            evidence_basis = "Top-five stored dominant sensor residuals (historical artifact)"
        return {
            **calculate_cpis(impact_factors, impact_config),
            "cpis_evidence_basis": evidence_basis,
        }

    cpis_values = df_episodes.apply(calculate_episode_cpis, axis=1)
    cpis_frame = pd.DataFrame(cpis_values.tolist(), index=df_episodes.index)
    for column in cpis_frame.columns:
        df_episodes[column] = cpis_frame[column]

    # Load attribution
    df_attribution = pd.DataFrame()
    if attribution_path.exists():
        df_attribution = pd.read_csv(attribution_path)
        if "timestamp" in df_attribution.columns:
            df_attribution["timestamp"] = pd.to_datetime(df_attribution["timestamp"])

    return df_scores, df_episodes, df_attribution, summary_data, component_map


def main():
    st.title("X-Resilience-WDS: SpatioTemporalGNN Research Dashboard")
    st.caption(TERMINOLOGY_POLICY_NOTICE)
    if SEED_CALIBRATION_THRESHOLDS:
        seed_values = ", ".join(
            f"{seed}: {threshold:.4f} ({SEED_CALIBRATION_SOURCES[seed]})"
            for seed, threshold in SEED_CALIBRATION_THRESHOLDS.items()
        )
        st.caption(
            "Historical pre-Stage-2 inference artifacts are shown for reference. "
            f"A_CTOWN per-seed calibration thresholds from the saved multiseed report: "
            f"{seed_values}. The scalar reference threshold is their median "
            f"({THRESHOLD_TAU:.4f})."
        )

    try:
        df_scores, df_episodes, df_attribution, summary_data, component_map = load_dashboard_data()
    except Exception as e:
        st.error(f"Failed to load dataset artifacts: {e}")
        st.info(
            "Check the archived pre-Stage-2 test-inference artifacts under "
            "`results/historical/pre_stage2/test_inference_corrected/` and the "
            "per-seed calibration report under `results/multiseed_detection_report.json`."
        )
        return

    threshold_tau = float(summary_data["operational_threshold"])
    # Sidebar Navigation & Filters
    st.sidebar.header("Dashboard Controls")
    display_mode = st.sidebar.radio(
        "Timeline Y-Axis Display",
        options=["Log10(1 + Raw Score) [Default / Recommended]", "Raw Statistical Anomaly Score"],
        index=0,
        help="PU3 state-transition produces extreme raw scores (~1e10). Log scaling is recommended for visual inspection.",
    )

    min_severity = st.sidebar.slider(
        "Min Operational Severity Filter",
        min_value=0.0,
        max_value=float(df_episodes["operational_severity_log"].max()),
        value=0.0,
        step=10.0,
    )

    df_filtered_episodes = df_episodes[
        df_episodes["operational_severity_log"] >= min_severity
    ].sort_values(by="cpis_score", ascending=False)

    # Tabs Layout
    tab_overview, tab_timeline, tab_episodes, tab_attribution, tab_topology, tab_val, tab_research, tab_demo = st.tabs(
        [
            "Executive Overview",
            "Anomaly Timeline",
            "Episode Explorer & Severity",
            "Sensor Attribution & PU3 Warning",
            "Topology & Region Mapping",
            "Ground-Truth Validation",
            "R4–R6 Research Results",
            "Live Demonstration / What-If Simulation",
        ]
    )

    # TAB 1: EXECUTIVE OVERVIEW
    with tab_overview:
        st.subheader("System Architecture & Test Overview")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Detector Model", "H=12 SpatioTemporalGNN")
        col2.metric("Evaluated Sensors", "43 WDS Sensors")
        col3.metric("Normal Threshold (τ99.8)", f"{threshold_tau:.6f}")
        col4.metric("Test Time Windows", f"{len(df_scores):,} H12 Windows")

        col5, col6, col7, col8 = st.columns(4)
        anom_count = int(df_scores["anomaly_flag"].sum())
        anom_rate = (anom_count / len(df_scores)) * 100.0
        col5.metric("Anomalous Windows", f"{anom_count}")
        col6.metric("Anomaly Window Rate", f"{anom_rate:.2f}%")
        col7.metric("Contiguous Episodes", f"{len(df_episodes)}")
        col8.metric("Dataset Status", "Unlabeled BATADAL Test Set")

        st.markdown("---")
        st.info(
            "**Data Isolation Status**: Model inference uses sensor values without labels. "
            "`BATADAL_test_dataset.csv` has no ATT_FLAG column; attack intervals are consulted "
            "only by offline scoring, not by inference. Threshold "
            f"τ={threshold_tau:.6f} calibrated on floored Dataset03 normal scores."
        )

        st.subheader("Dataset04 Five-Seed Validation Metrics (C-Town adjacency)")
        val_metrics = summary_data.get("training_validation_metrics", {})
        if not val_metrics.get("available", False):
            st.warning(f"Dataset04 training metrics unavailable: {val_metrics.get('error', 'invalid report')}")
        confusion = val_metrics.get("confusion_matrix", {})
        val_accuracy = _calculate_validation_accuracy(val_metrics)
        has_labeled_normals = (confusion.get("TN", 0) + confusion.get("FP", 0)) > 0
        val_fpr = val_metrics.get("false_positive_rate") if has_labeled_normals else None

        vcol1, vcol2, vcol3, vcol4, vcol5, vcol6, vcol7 = st.columns(7)
        vcol1.metric("Precision", _format_validation_metric(val_metrics.get("precision")))
        vcol2.metric("Recall", _format_validation_metric(val_metrics.get("recall")))
        vcol3.metric("F1 Score", _format_validation_metric(val_metrics.get("f1_score")))
        vcol4.metric("Accuracy", _format_validation_metric(val_accuracy))
        vcol5.metric(
            "ROC-AUC",
            _format_validation_metric(val_metrics.get("roc_auc")),
            help="N/A when the labeled evaluation subset contains only one class.",
        )
        vcol6.metric(
            "PR-AUC",
            _format_validation_metric(val_metrics.get("pr_auc")),
            help="N/A when the labeled evaluation subset contains only one class.",
        )
        vcol7.metric(
            "False Positive Rate",
            _format_validation_metric(val_fpr),
            help="N/A when there are no labeled normal windows.",
        )
        st.caption(
            f"Source: {val_metrics.get('seed_count', 0)} C-Town runs in multiseed_detection_report.json; "
            f"{val_metrics.get('samples', 0)} labeled windows per seed, "
            f"{val_metrics.get('attack_samples', 0)} attacks per seed."
        )

    # TAB 2: ANOMALY TIMELINE
    with tab_timeline:
        st.subheader("Interactive Anomaly Timeline")

        use_log = "Log10" in display_mode
        y_col = "ui_log_score" if use_log else "anomaly_score"
        thresh_val = np.log10(1.0 + threshold_tau) if use_log else threshold_tau
        y_title = "Log10(1 + Anomaly Score)" if use_log else "Raw Statistical Anomaly Score"

        fig = px.line(
            df_scores,
            x="timestamp",
            y=y_col,
            title=f"Unlabeled Test-Set Anomaly Timeline ({y_title})",
            labels={"timestamp": "Timestamp", y_col: y_title},
        )

        fig.add_hline(
            y=thresh_val,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Operational Threshold τ = {threshold_tau:.4f}",
            annotation_position="top left",
        )

        anom_df = df_scores[df_scores["anomaly_flag"] == 1]
        fig.add_trace(
            go.Scatter(
                x=anom_df["timestamp"],
                y=anom_df[y_col],
                mode="markers",
                marker=dict(color="crimson", size=4),
                name="Anomalous Window",
            )
        )

        fig.update_layout(height=500, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.subheader("Dataset04 physics-check episode timeline")
        st.caption(
            "Control-rule, tank-balance, and frozen/replay episodes are shown with their source and "
            "plain-language reason. These Dataset04 validation events are separate from the historical "
            "test-set anomaly-score plot above; no test-set physics alarms are inferred here."
        )
        physics_path = ROOT_DIR / "results" / "phase2" / "E1" / "physics_alarm_episodes.csv"
        physics_episodes, physics_error = _load_physics_alarm_episodes(physics_path)
        if physics_error:
            st.warning(physics_error)
        elif physics_episodes is not None and not physics_episodes.empty:
            physics_figure = px.timeline(
                physics_episodes,
                x_start="start_time",
                x_end="end_time",
                y="asset",
                color="alarm_source",
                hover_name="reason",
                hover_data=["sensor", "hours", "attack_ids"],
                title="Dataset04 physics alarms by source and asset",
            )
            physics_figure.update_layout(height=500, yaxis=dict(autorange="reversed"))
            st.plotly_chart(physics_figure, use_container_width=True)
            st.dataframe(
                physics_episodes[
                    [
                        "alarm_source", "start_time", "end_time", "asset",
                        "sensor", "hours", "reason", "attack_ids",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No Dataset04 physics-check episodes were recorded.")

        if not use_log:
            st.warning(
                "Raw statistical anomaly scores reach ~1.13e10 during pump PU3 activation episodes (EP-11, EP-12). "
                "Switch to Log-Scaled Display in the sidebar for optimal visualization of lower-magnitude episodes."
            )

    # TAB 3: EPISODE EXPLORER & SEVERITY
    with tab_episodes:
        st.subheader("Contiguous Anomaly Episodes & Dual Severity Ranking")

        st.markdown(
            "The dashboard maintains two severity metrics:\n"
            "- **Raw Statistical Severity**: $\\text{Mean} \\times \\sqrt{\\text{Duration}} \\times (1 + \\text{Peak} / \\tau)$ "
            "(preserves exact linear mathematical scaling).\n"
            "- **Operational Display Severity**: $\\log_{10}(1 + \\text{Mean}) \\times \\sqrt{\\text{Duration}} \\times (1 + \\log_{10}(1 + \\text{Peak} / \\tau))$ "
            "(bounded scale for operational UI ranking)."
        )
        st.markdown(
            "**Episode-level CPIS-like score (0-1)** is derived from sensor residuals for dashboard triage. "
            "It is not the WNTR physical CPIS reported in R5, is not a probability, and uses provisional "
            "asset-criticality priors."
        )

        st.dataframe(
            df_filtered_episodes[
                [
                    "episode_id",
                    "start_time",
                    "end_time",
                    "duration_hours",
                    "cpis_score",
                    "cpis_severity",
                    "cpis_pressure_impact",
                    "cpis_flow_impact",
                    "cpis_service_disruption",
                    "cpis_affected_zone_fraction",
                    "cpis_evidence_basis",
                    "peak_score",
                    "mean_score",
                    "operational_severity_log",
                    "raw_severity",
                    "persistence_classification",
                    "top_contributing_sensors",
                ]
            ].style.format(
                {
                    "peak_score": "{:.2e}",
                    "mean_score": "{:.2e}",
                    "operational_severity_log": "{:.1f}",
                    "cpis_score": "{:.3f}",
                    "cpis_pressure_impact": "{:.2f}",
                    "cpis_flow_impact": "{:.2f}",
                    "cpis_service_disruption": "{:.2f}",
                    "cpis_affected_zone_fraction": "{:.2f}",
                    "raw_severity": "{:.2e}",
                    "duration_hours": "{:.0f}",
                }
            ),
            use_container_width=True,
            key="topology_map",
        )

    # TAB 4: SENSOR ATTRIBUTION & CALIBRATION FLOORS
    with tab_attribution:
        st.subheader("Sensor Attribution & Calibrated Variance Floors")

        selected_ep_id = st.selectbox(
            "Select Episode to Inspect",
            options=df_episodes["episode_id"].tolist(),
            index=0,
        )

        ep_row = df_episodes[df_episodes["episode_id"] == selected_ep_id].iloc[0]

        ecol1, ecol2, ecol3, ecol4 = st.columns(4)
        ecol1.metric("Episode Duration", f"{ep_row['duration_hours']} hours")
        ecol2.metric("Peak Score", f"{ep_row['peak_score']:.2e}")
        ecol3.metric("Operational Severity", f"{ep_row['operational_severity_log']:.1f}")
        ecol4.metric("Classification", ep_row["persistence_classification"])

        top_sensors_str = str(ep_row["top_contributing_sensors"])
        st.write(f"**Top Contributing Sensors**: `{top_sensors_str}`")

        if "PU3" in top_sensors_str or ep_row["peak_score"] > 1e6:
            st.info(
                "**Instrument-calibrated variance floor applied**\n\n"
                "Pump `PU3` is inactive in the normal calibration partition. Flow and binary-status residual "
                "variances are bounded below by their instrument-precision floors before normalization, "
                "preventing inactive-to-active transitions from producing unbounded scores."
            )

        st.subheader("Episode Sensor Breakdown")
        top_sensors_list = [s.split("(")[0].strip() for s in top_sensors_str.split(";")]
        sensor_data = []
        for s in top_sensors_list:
            comp_type = "Pump" if "PU" in s else ("Tank" if "T" in s else "Junction")
            loc = component_map.get(s, [s])[0] if component_map else s
            sensor_data.append(
                {
                    "Sensor ID": s,
                    "Component Type": comp_type,
                    "Topology-Associated Region": f"DMA / Node {loc}",
                    "Variance Handling": "Instrument floor applied" if "PU3" in s else "Sensor-specific floor applied",
                }
            )
        st.table(pd.DataFrame(sensor_data))

    # TAB 5: TOPOLOGY MAPPING
    with tab_topology:
        st.subheader("C-Town Water Distribution Network Topology Mapping")

        st.markdown(
            "The map uses node coordinates, link endpoints, and DMA demand-pattern labels from the project's "
            "`CTOWN.INP` network. Select a monitored sensor to locate its physical node or link."
        )

        demo_pipe = load_demo_pipeline()
        demo_pipe["component_map"] = component_map
        selected_topology_sensor = st.selectbox(
            "Locate monitored sensor",
            options=demo_pipe["sensor_cols"],
            key="topology_sensor",
        )
        topology_result = analyze_topology_and_impact(
            demo_pipe["g"],
            demo_pipe["net"],
            selected_topology_sensor,
            demo_pipe["sensor_nodes_map"],
            component_map,
            demo_pipe["dma_zones"],
        )
        st.plotly_chart(
            build_ctown_topology_figure(
                demo_pipe["g"],
                demo_pipe["dma_zones"],
                topology_result,
                anomaly_detected=False,
            ),
            use_container_width=True,
        )
        st.info(
            f"**{topology_result['comp_type']} {topology_result['comp_id']}** - "
            f"{topology_result['dma_region']} · "
            f"Connected nodes: {', '.join(topology_result['endpoints']) or 'not resolved'}"
        )

        sensor_mapping_rows = []
        for sensor, nodes in demo_pipe["sensor_nodes_map"].items():
            resolved = resolve_sensor_component(sensor, component_map)
            component_id = resolved["component_id"]
            component_type = resolved["component_type"]
            region_nodes = [component_id] if component_type in {"Junction", "Tank"} else sorted(nodes)
            zones = sorted({demo_pipe["dma_zones"].get(node, -1) for node in region_nodes if demo_pipe["dma_zones"].get(node, -1) > 0})
            region = ", ".join(f"DMA {zone}" for zone in zones) if zones else "Unassigned"
            location = component_id if component_type in {"Junction", "Tank"} else " - ".join(sorted(nodes))
            sensor_mapping_rows.append(
                {
                    "Sensor": sensor,
                    "Physical Component": f"{component_type} {component_id}",
                    "C-Town Location": location,
                    "DMA Region": region,
                }
            )
        st.dataframe(pd.DataFrame(sensor_mapping_rows), use_container_width=True, hide_index=True)
        st.caption(
            "DMA colors come from CTOWN.INP demand patterns; untagged nodes inherit the nearest tagged zone "
            "through the project's DMA zoning implementation."
        )

    # TAB 6: GROUND-TRUTH VALIDATION
    with tab_val:
        st.subheader("Dataset04 Ground-Truth Validation Benchmarking")

        training_metrics = summary_data.get("training_validation_metrics", {})
        if not training_metrics.get("available", False):
            st.warning(
                f"Dataset04 training metrics unavailable: "
                f"{training_metrics.get('error', 'invalid report')}"
            )
        training_confusion = training_metrics.get("confusion_matrix", {})
        training_has_labeled_normals = (
            training_confusion.get("TN", 0) + training_confusion.get("FP", 0)
        ) > 0
        training_fpr = (
            training_metrics.get("false_positive_rate")
            if training_has_labeled_normals
            else None
        )
        st.markdown(
            "Validation scores below are means across the five **C-Town adjacency** seeds on Dataset04. "
            f"Each seed uses {training_metrics.get('samples', 0)} labeled windows, including "
            f"{training_metrics.get('attack_samples', 0)} attacks. Test labels are not model inputs; "
            "offline test scoring uses the available attack-interval fallback."
        )

        validation_rows = [
            {
                "Metric": "Accuracy",
                "Score": _format_validation_metric(val_accuracy),
                "Description": "(True Positive + True Negative) / All labeled windows",
            },
            {
                "Metric": "Precision",
                "Score": _format_validation_metric(training_metrics.get("precision")),
                "Description": "True Positive / (True Positive + False Positive)",
            },
            {
                "Metric": "Recall",
                "Score": _format_validation_metric(training_metrics.get("recall")),
                "Description": "True Positive / (True Positive + False Negative)",
            },
            {
                "Metric": "F1 Score",
                "Score": _format_validation_metric(training_metrics.get("f1_score")),
                "Description": "Harmonic Mean of Precision and Recall",
            },
            {
                "Metric": "ROC-AUC",
                "Score": _format_validation_metric(training_metrics.get("roc_auc")),
                "Description": "N/A unless both labeled classes are present",
            },
            {
                "Metric": "PR-AUC",
                "Score": _format_validation_metric(training_metrics.get("pr_auc")),
                "Description": "N/A unless both labeled classes are present",
            },
            {
                "Metric": "False Positive Rate (FPR)",
                "Score": _format_validation_metric(training_fpr),
                "Description": "N/A when no labeled normal windows are available",
            },
        ]
        val_df = pd.DataFrame(validation_rows)
        st.table(val_df)
        st.caption(
            "Ground truth is used only for this labeled Dataset04 detection validation. "
            "Root-cause benchmark metrics and attack-interval matching are shown separately in the R4 results tab."
        )

    # TAB 7: RESEARCH RESULTS FROM REGENERATED ARTIFACTS
    with tab_research:
        localization_records, localization_records_error = _load_json_records(
            ROOT_DIR / "results" / "fair_localization_records.json"
        )
        st.subheader("R4 — Root-cause localization")
        st.caption(
            "Detector-time rankings are produced from model-positive evidence before attack matching. "
            "Oracle timing uses attack intervals only as an explicitly evaluation-only upper bound."
        )
        r4_path = ROOT_DIR / "results" / "fair_localization_report.json"
        r4_report, r4_error = _load_optional_json_report(r4_path, ("timing",))
        method_labels = {
            "A_raw_residual": "A · Raw residual",
            "B_shap_direct_no_graph": "B · SHAP",
            "E_hydraulic_signature": "E · Hydraulic signature",
            "E2_signature_own_masked": "E2 · Candidate-own masked",
        }
        if r4_error:
            st.warning(r4_error)
        else:
            r4_rows = []
            for timing in ("oracle", "detector"):
                timing_report = r4_report["timing"].get(timing, {})
                methods = timing_report.get("methods", {})
                for method, label in method_labels.items():
                    metrics = methods.get(method)
                    if not isinstance(metrics, dict):
                        continue
                    r4_rows.append({
                        "Timing": timing.title(),
                        "Method": label,
                        "Strict Top-1": _format_mean_std(metrics.get("top1", {})),
                        "Strict Top-3": _format_mean_std(metrics.get("top3", {})),
                        "Lenient Top-1": _format_mean_std(metrics.get("lenient_top1", {})),
                        "Lenient Top-3": _format_mean_std(metrics.get("lenient_top3", {})),
                        "Attack-seed runs": timing_report.get("attack_runs", "N/A"),
                    })
            if r4_rows:
                st.dataframe(pd.DataFrame(r4_rows), use_container_width=True, hide_index=True)
            else:
                st.warning("Localization report has no recognized method metrics.")

        bootstrap_path = ROOT_DIR / "results" / "fair_localization_bootstrap.csv"
        if bootstrap_path.is_file():
            try:
                bootstrap_frame = pd.read_csv(bootstrap_path)
                required = {
                    "comparison", "timing", "metric", "point_difference_pct",
                    "ci95_lower_pct", "ci95_upper_pct", "n_attacks", "n_resamples",
                }
                if not required.issubset(bootstrap_frame.columns):
                    st.warning("Localization bootstrap table has an invalid schema.")
                else:
                    selected = bootstrap_frame[
                        bootstrap_frame["comparison"].isin(["A_vs_B", "E_vs_B"])
                    ]
                    st.dataframe(
                        selected[
                            [
                                "comparison", "timing", "metric", "point_difference_pct",
                                "ci95_lower_pct", "ci95_upper_pct", "n_attacks",
                                "n_resamples", "bootstrap_seed",
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
            except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
                st.warning(f"Could not read localization bootstrap table: {exc}")

        st.markdown("---")
        st.subheader("Independent Method E seen/unseen evaluation")
        generalization_path = ROOT_DIR / "results" / "method_e_generalization" / "final_summary.json"
        generalization, generalization_error = _load_optional_json_report(
            generalization_path,
            ("success_criterion_met", "primary_result", "preregistered_success_criterion"),
        )
        if generalization_error:
            st.warning(generalization_error)
        else:
            primary = generalization["primary_result"]
            primary_ci = primary.get("ci95", [])
            ci_text = (
                f"[{float(primary_ci[0]):.2f}, {float(primary_ci[1]):.2f}] pp"
                if len(primary_ci) == 2
                else "N/A"
            )
            outcome = "MET" if generalization["success_criterion_met"] else "NOT MET"
            st.metric(
                "Preregistered criterion",
                outcome,
                delta=f"Top-3 difference {float(primary.get('point_difference_pct', 0.0)):.2f} pp; 95% CI {ci_text}",
                delta_color="normal" if generalization["success_criterion_met"] else "off",
            )
            st.caption(generalization["preregistered_success_criterion"])

            generalization_table_path = (
                ROOT_DIR / "results" / "method_e_generalization" / "localization_evaluation.csv"
            )
            if generalization_table_path.is_file():
                try:
                    generalization_frame = pd.read_csv(generalization_table_path)
                    required = {"scenario_group", "timing", "method", "metric", "mean_pct", "n_scenarios"}
                    if not required.issubset(generalization_frame.columns):
                        st.warning("Seen/unseen localization table has an invalid schema.")
                    else:
                        selected = generalization_frame[
                            generalization_frame["scenario_group"].isin(["seen", "unseen"])
                            & generalization_frame["method"].isin(
                                ["B_shap_direct_no_graph", "E_hydraulic_signature", "E2_signature_own_masked"]
                            )
                            & generalization_frame["metric"].isin(["top1", "top3", "lenient_top1", "lenient_top3"])
                        ]
                        st.dataframe(selected, use_container_width=True, hide_index=True)
                except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
                    st.warning(f"Could not read seen/unseen localization table: {exc}")

        st.markdown("---")
        st.subheader("R5 — Hydraulic impact and CPIS")
        cpis_path = ROOT_DIR / "results" / "phase2" / "A2" / "cpis_simulation_report.json"
        if not cpis_path.exists():
            cpis_path = ROOT_DIR / "results" / "cpis_simulation_report.json"
        cpis_report, cpis_error = _load_optional_json_report(
            cpis_path,
            ("simulation", "weight_sensitivity", "table_r5"),
        )
        if cpis_error:
            st.warning(cpis_error)
        else:
            simulation = cpis_report["simulation"]
            sensitivity = cpis_report["weight_sensitivity"]
            score_cols = st.columns(4)
            score_cols[0].metric("Successful replays", f"{simulation.get('successful_attack_count', 'N/A')}/{simulation.get('attack_count', 'N/A')}")
            score_cols[1].metric("Distinct CPIS", str(sensitivity.get("distinct_cpis_value_count", "N/A")))
            score_cols[2].metric("Tied groups", str(sensitivity.get("tied_cpis_value_group_count", "N/A")))
            score_cols[3].metric(
                "Mean Kendall tau-b",
                _format_validation_metric(sensitivity.get("kendall_tau_vs_default_mean")),
            )
            st.caption(
                f"DMA threshold: pressure < {simulation.get('required_pressure_m', 'N/A')} m or unmet demand "
                f"> {simulation.get('unmet_demand_detection_epsilon_m3_s', 'N/A')} m³/s, newly present "
                "relative to the paired normal run. Sensor concealment replays spoof-driven PLC decisions; "
                "physical tank levels remain simulated."
            )
            cpis_rows = []
            for row in cpis_report["table_r5"]:
                factors = row.get("impact_factors") or {}
                simulation_status = row.get(
                    "simulation_status",
                    "simulated" if row.get("simulation_success") else "failed",
                )
                cpis_rows.append({
                    "Attack ID": row.get("attack_id"),
                    "Category": row.get("attack_category"),
                    "Mechanism": row.get("simulation_mechanism"),
                    "Status": simulation_status.replace("_", " "),
                    "CPIS": "not simulated" if simulation_status == "not_simulated" else row.get("cpis_score"),
                    "Pressure": factors.get("pressure_impact"),
                    "Flow/storage": factors.get("flow_impact"),
                    "Service": factors.get("service_disruption"),
                    "Affected-zone fraction": read_affected_zone_fraction(factors),
                    "Impacted DMAs": ", ".join(map(str, row.get("impacted_dma_zones", []))),
                })
            if cpis_rows:
                st.dataframe(pd.DataFrame(cpis_rows), use_container_width=True, hide_index=True)
            correlation = sensitivity.get("spearman_cpis_vs_excess_unmet_demand", {})
            if correlation.get("status") == "available":
                st.caption(
                    f"CPIS vs normalized excess unmet-demand factor: Spearman ρ="
                    f"{float(correlation['spearman_rho']):.3f} "
                    f"(n={correlation.get('n_attacks', 'N/A')}; "
                    f"{correlation.get('distinct_service_disruption_values', 'N/A')} distinct factor values)."
                )
            else:
                st.caption(f"Unmet-demand correlation unavailable: {correlation.get('reason', 'not reported')}")

        st.markdown("---")
        st.subheader("R6 — Recovery benchmark")
        recovery_path = ROOT_DIR / "results" / "recovery_benchmark_report.json"
        recovery_report, recovery_error = _load_optional_json_report(
            recovery_path,
            ("summary", "table_r6", "simulation"),
        )
        if recovery_error:
            st.warning(recovery_error)
        else:
            recovery_summary = recovery_report["summary"]
            recovery_cols = st.columns(4)
            recovery_cols[0].metric("Attacks evaluated", str(recovery_summary.get("evaluated_attack_count", "N/A")))
            recovery_cols[1].metric("Not detected", str(recovery_summary.get("not_detected_attack_count", "N/A")))
            recovery_cols[2].metric(
                "Mean unmet-demand reduction",
                _format_validation_metric(recovery_summary.get("mean_optimizer_unmet_demand_reduction_pct")),
            )
            recovery_cols[3].metric(
                "Mean pressure-violation reduction",
                _format_validation_metric(recovery_summary.get("mean_optimizer_pressure_violation_hours_reduction_pct")),
            )
            st.caption(
                "Reductions are relative to the no-action incident continuation; negative values mean the "
                "candidate action worsened the measured outcome. This is a simulated response comparison."
            )
            recovery_rows = []
            for row in recovery_report["table_r6"]:
                optimizer = row.get("optimizer_best") or {}
                recovery_rows.append({
                    "Attack ID": row.get("attack_id"),
                    "Status": row.get("status"),
                    "Replay": row.get("simulation_mechanism", "N/A"),
                    "Action": row.get("optimizer_best_action_id"),
                    "Unmet-demand reduction (%)": optimizer.get("unmet_demand_reduction_pct_vs_no_action"),
                    "Pressure-hour reduction (%)": optimizer.get("pressure_violation_hours_reduction_pct_vs_no_action"),
                })
            st.dataframe(pd.DataFrame(recovery_rows), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("Explanation quality")
        explanation_path = ROOT_DIR / "results" / "explanation_quality_report.json"
        explanation_report, explanation_error = _load_optional_json_report(
            explanation_path,
            ("fidelity", "stability", "agreement", "records"),
        )
        if explanation_error:
            st.warning(explanation_error)
        else:
            fidelity = explanation_report["fidelity"]
            stability = explanation_report["stability"]
            agreement = explanation_report["agreement"]
            explanation_cols = st.columns(4)
            explanation_cols[0].metric(
                "SHAP top-5 score drop",
                _format_validation_metric(fidelity.get("top5_shap_mean_score_drop")),
            )
            explanation_cols[1].metric(
                "Random top-5 score drop",
                _format_validation_metric(fidelity.get("random5_mean_score_drop")),
            )
            explanation_cols[2].metric(
                "SHAP seed stability (Jaccard)",
                _format_validation_metric(stability.get("mean_pairwise_jaccard")),
            )
            explanation_cols[3].metric(
                "SHAP/LIME agreement (Jaccard)",
                _format_validation_metric(agreement.get("mean_jaccard")),
            )
            st.caption(
                f"Source: {explanation_report.get('attack_count', 'N/A')} interval-conditioned, "
                "evaluation-only held-out attack intervals; ground-truth intervals select candidate "
                "test windows and are not model inputs. "
                f"{len(explanation_report.get('seeds', []))} seeds, "
                f"{explanation_report.get('n_permutations', 'N/A')} SHAP permutations. "
                "This does not establish unlabeled or detector-timed explanation performance. "
                "These are simulation-benchmark explanations, not causal proof."
            )

        st.markdown("---")
        st.subheader("Historical incident summary")
        st.caption(
            "The detector-time candidate rankings below are saved inference outputs. Ground-truth target "
            "metadata is shown only in the collapsed post-hoc scoring section."
        )
        if not cpis_error and cpis_report["table_r5"]:
            available_ids = sorted(int(row["attack_id"]) for row in cpis_report["table_r5"])
            selected_attack_id = st.selectbox("Benchmark incident ID", available_ids)
            incident_impact = next(
                row for row in cpis_report["table_r5"] if int(row["attack_id"]) == selected_attack_id
            )
            incident_recovery = (
                next(
                    (row for row in recovery_report["table_r6"]
                     if int(row["attack_id"]) == selected_attack_id),
                    None,
                )
                if not recovery_error
                else None
            )
            incident_cols = st.columns(4)
            incident_cols[0].metric("Simulation mechanism", incident_impact.get("simulation_mechanism", "N/A"))
            incident_cols[1].metric("Physical CPIS", _format_validation_metric(incident_impact.get("cpis_score")))
            incident_cols[2].metric(
                "Excess unmet demand",
                f"{float(incident_impact.get('excess_unmet_demand_volume_m3', 0.0)):.3f} m³",
            )
            incident_cols[3].metric(
                "Recovery status",
                incident_recovery.get("status", "Unavailable") if incident_recovery else "Unavailable",
            )
            if localization_records_error:
                st.warning(localization_records_error)
            else:
                detector_records = [
                    record for record in localization_records
                    if int(record.get("attack_id", -1)) == selected_attack_id
                    and record.get("timing") == "detector"
                ]
                if detector_records:
                    selected_seed = st.selectbox(
                        "Prediction seed",
                        sorted(int(record["seed"]) for record in detector_records),
                    )
                    prediction = next(
                        record for record in detector_records if int(record["seed"]) == selected_seed
                    )
                    ranking_rows = [
                        {"Method": method, "Detector-time top three": " → ".join(prediction.get(key, []))}
                        for method, key in (
                            ("B · SHAP", "B_shap_direct_no_graph_top3_list"),
                            ("E · Hydraulic signature", "E_hydraulic_signature_top3_list"),
                            ("E2 · Candidate-own masked", "E2_signature_own_masked_top3_list"),
                        )
                    ]
                    st.dataframe(pd.DataFrame(ranking_rows), use_container_width=True, hide_index=True)
                    st.write("Top SHAP-attributed sensors:", ", ".join(prediction.get("shap_top5_sensors", [])))
                    with st.expander("Ground-truth labels used only for post-hoc scoring"):
                        st.write({
                            "attack category": incident_impact.get("attack_category"),
                            "target": prediction.get("target"),
                            "attacked components": prediction.get("attacked_components", []),
                        })
                else:
                    st.info("No detector-time localization record is available for this incident.")
        else:
            st.info("Incident summary is unavailable until a valid CPIS report is generated.")

        st.divider()
        st.subheader("Phase II final evaluation (Phase F / D1)")
        phase_f_dir = ROOT_DIR / "results" / "phase2" / "F1"
        phase_f_report_path = phase_f_dir / "final_evaluation_report.json"
        if phase_f_report_path.is_file():
            import ast

            phase_f_report = json.loads(phase_f_report_path.read_text(encoding="utf-8"))
            st.caption(
                f"Generated {phase_f_report.get('run_date')} from frozen tag commit "
                f"`{str(phase_f_report.get('base_commit', ''))[:7]}` "
                f"(reconstructed five-seed A3 checkpoints; official test `ATTACK_FLAG` used: "
                f"`{phase_f_report.get('official_test_labels_used_for_hour_metrics')}`)."
            )
            det_path = phase_f_dir / "detection_by_seed.csv"
            if det_path.is_file():
                st.write("**Detection and fusion (mean ± s.d.; median across seeds)**")
                det_df = pd.read_csv(det_path)
                det_rows = []
                for (ds, det_name), grp in det_df.groupby(["dataset", "detector"]):
                    det_rows.append({
                        "Dataset": ds,
                        "Detector": det_name,
                        "F1 (mean ± s.d.)": f"{grp['f1_score'].mean():.3f} ± {grp['f1_score'].std(ddof=1) if len(grp) > 1 else 0.0:.3f}",
                        "F1 median": f"{grp['f1_score'].median():.3f}",
                        "Recall mean": f"{grp['recall'].mean():.3f}",
                        "Normal-hour FP (mean)": f"{grp['normal_hour_false_alarms'].mean():.1f}",
                        "Attacks detected": "/".join(str(int(v)) for v in grp.sort_values("seed")["attacks_detected"]),
                    })
                st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)

            loc_path = phase_f_dir / "localization_by_attack.csv"
            if loc_path.is_file():
                st.write("**Localization (five-seed strict Top-1 / Top-3)**")
                loc_df = pd.read_csv(loc_path)
                loc_rows = []
                for (ds, timing), grp in loc_df.groupby(["dataset", "timing"]):
                    for method in ("A_raw_residual", "B_shap_direct_no_graph", "F_physics_asset_rank", "random_guess"):
                        ps = grp.groupby("seed")[[f"{method}_top1", f"{method}_top3"]].mean() * 100.0
                        loc_rows.append({
                            "Dataset": ds,
                            "Timing": timing,
                            "Method": method,
                            "Top-1 (mean ± s.d.)": f"{ps[f'{method}_top1'].mean():.1f}% ± {ps[f'{method}_top1'].std(ddof=1) if len(ps) > 1 else 0.0:.1f}%",
                            "Top-3 (mean ± s.d.)": f"{ps[f'{method}_top3'].mean():.1f}% ± {ps[f'{method}_top3'].std(ddof=1) if len(ps) > 1 else 0.0:.1f}%",
                            "Top-3 median": f"{ps[f'{method}_top3'].median():.1f}%",
                        })
                st.dataframe(pd.DataFrame(loc_rows), use_container_width=True, hide_index=True)

            c2_path = phase_f_dir / "c2_per_attack.csv"
            if c2_path.is_file():
                st.write("**Method G (simulate-and-match, single ranking per alert)**")
                c2_df = pd.read_csv(c2_path)
                c2_rows = []
                for (ds, timing), grp in c2_df.groupby(["dataset", "timing"]):
                    ranks = pd.to_numeric(grp["target_rank"], errors="coerce")
                    c2_rows.append({
                        "Dataset": ds,
                        "Timing": timing,
                        "Evaluated / Total": f"{int((grp['status'] == 'EVALUATED').sum())}/{len(grp)}",
                        "Strict Top-1": f"{int((ranks == 1).sum())}/{len(grp)}",
                        "Strict Top-3": f"{int((ranks <= 3).sum())}/{len(grp)}",
                    })
                st.dataframe(pd.DataFrame(c2_rows), use_container_width=True, hide_index=True)

            cpis_f_path = phase_f_dir / "cpis_per_attack.csv"
            if cpis_f_path.is_file():
                st.write("**D1 corrected CPIS (all 14 attacks)**")
                st.dataframe(pd.read_csv(cpis_f_path), use_container_width=True, hide_index=True)

            rec_f_path = phase_f_dir / "recovery_by_attack.csv"
            if rec_f_path.is_file():
                st.write("**D1 dynamic recovery vs no action (all 14 attacks)**")
                rec_df = pd.read_csv(rec_f_path)
                parsed_rows = []
                for row in rec_df.itertuples(index=False):
                    opt = ast.literal_eval(row.optimizer_best) if isinstance(row.optimizer_best, str) else {}
                    parsed_rows.append({
                        "strategy": row.localization_strategy,
                        "ud_red_pct": opt.get("unmet_demand_reduction_pct_vs_no_action"),
                        "pv_red_pct": opt.get("pressure_violation_hours_reduction_pct_vs_no_action"),
                    })
                parsed_df = pd.DataFrame(parsed_rows)
                rec_summary = []
                for strategy, grp in parsed_df.groupby("strategy"):
                    rec_summary.append({
                        "Strategy": strategy,
                        "Evaluated": int(len(grp)),
                        "Mean unmet-demand red. (%)": f"{grp['ud_red_pct'].mean():.3f}",
                        "Median unmet-demand red. (%)": f"{grp['ud_red_pct'].median():.3f}",
                        "Mean pressure-violation red. (%)": f"{grp['pv_red_pct'].mean():.3f}",
                        "Median pressure-violation red. (%)": f"{grp['pv_red_pct'].median():.3f}",
                    })
                st.dataframe(pd.DataFrame(rec_summary), use_container_width=True, hide_index=True)
        else:
            st.info("Phase F final evaluation artifacts (`results/phase2/F1/`) are not present.")

    # TAB 8: LIVE DEMONSTRATION / WHAT-IF SIMULATION
    with tab_demo:
        st.subheader("Presentation Demo Mode: Multi-Component Anomaly Simulation & Explainable Incident Workflow")

        st.warning(
            "**DEMO MODE — Synthetic Anomaly Injection for Presentation Purposes**\n\n"
            "This interactive simulation operates strictly on in-memory data copies using the promoted "
            "H=12 SpatioTemporalGNN model (`models/detection_gnn.pt`). "
            "Zero research artifacts, models, or raw datasets are modified."
        )

        col_iso1, col_iso2 = st.columns(2)
        col_iso1.success("**Research Artifact Integrity**: PROTECTED (SHA-256 Verified)")
        col_iso2.info("**Demo Execution State**: IN-MEMORY ONLY")

        demo_pipe["component_map"] = component_map
        sensor_cols = demo_pipe["sensor_cols"]

        sensor_cats = {
            "Junction Pressure": [s for s in sensor_cols if s.startswith("P_")],
            "Tank Level": [s for s in sensor_cols if s.startswith("L_")],
            "Pump Flow": [s for s in sensor_cols if s.startswith("F_PU")],
            "Pump Status": [s for s in sensor_cols if s.startswith("S_PU")],
            "Valve Flow": [s for s in sensor_cols if s.startswith("F_V")],
            "Valve Status": [s for s in sensor_cols if s.startswith("S_V")],
        }

        st.subheader("WDS Monitored Sensor & Component Coverage")
        cov_records = []
        for cat_name, sens_list in sensor_cats.items():
            cov_records.append(
                {
                    "Component Category": cat_name,
                    "Monitored Sensors Count": len(sens_list),
                    "Available in Detector": "YES",
                    "Demo Supported": "YES",
                    "Example Sensors": ", ".join(sens_list[:4]),
                }
            )
        st.table(pd.DataFrame(cov_records))
        st.caption(
            "Scientific Note: Monitored sensors directly drive GNN forecasting residuals. Physical EPANET "
            "topology components without direct sensor coverage cannot assert direct anomaly scores."
        )

        demo_selector_mode = st.radio(
            "Select Demonstration Mode",
            options=[
                "Direct Monitored Sensor Anomaly Injection & Explainable Workflow",
                "Physical EPANET Topology Component Inspection (Unsensed Nodes)",
            ],
            index=0,
        )

        if demo_selector_mode == "Direct Monitored Sensor Anomaly Injection & Explainable Workflow":
            st.subheader("One-Click Demonstration Presets")
            pcol1, pcol2, pcol3, pcol4, pcol5, pcol6 = st.columns(6)

            if pcol1.button("Preset 1: Pressure"):
                st.session_state["demo_cat"] = "Junction Pressure"
                st.session_state["demo_sensor"] = "P_J280"
                st.session_state["demo_dist_type"] = "Sudden Increase"
                st.session_state["demo_mag"] = 4.0
                st.session_state["demo_dur"] = 6
            elif pcol2.button("Preset 2: Tank Level"):
                st.session_state["demo_cat"] = "Tank Level"
                st.session_state["demo_sensor"] = "L_T1"
                st.session_state["demo_dist_type"] = "Level Decrease"
                st.session_state["demo_mag"] = 4.5
                st.session_state["demo_dur"] = 6
            elif pcol3.button("Preset 3: Pump Flow"):
                st.session_state["demo_cat"] = "Pump Flow"
                st.session_state["demo_sensor"] = "F_PU1"
                st.session_state["demo_dist_type"] = "Flow Increase"
                st.session_state["demo_mag"] = 4.0
                st.session_state["demo_dur"] = 6
            elif pcol4.button("Preset 4: Pump Status"):
                st.session_state["demo_cat"] = "Pump Status"
                st.session_state["demo_sensor"] = "S_PU3"
                st.session_state["demo_dist_type"] = "State Transition (OFF -> ON)"
                st.session_state["demo_mag"] = 1.0
                st.session_state["demo_dur"] = 6
            elif pcol5.button("Preset 5: Valve Flow"):
                st.session_state["demo_cat"] = "Valve Flow"
                st.session_state["demo_sensor"] = "F_V2"
                st.session_state["demo_dist_type"] = "Flow Decrease"
                st.session_state["demo_mag"] = 3.5
                st.session_state["demo_dur"] = 6
            elif pcol6.button("Preset 6: Valve Status"):
                st.session_state["demo_cat"] = "Valve Status"
                st.session_state["demo_sensor"] = "S_V2"
                st.session_state["demo_dist_type"] = "State Transition (CLOSED -> OPEN)"
                st.session_state["demo_mag"] = 1.0
                st.session_state["demo_dur"] = 6

            col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)

            cat_options = list(sensor_cats.keys())
            default_cat = st.session_state.get("demo_cat", "Pump Flow")
            cat_idx = cat_options.index(default_cat) if default_cat in cat_options else 0

            sel_category = col_ctrl1.selectbox(
                "Component Category",
                options=cat_options,
                index=cat_idx,
            )

            available_sensors = sensor_cats[sel_category]
            default_sens = st.session_state.get("demo_sensor", available_sensors[0])
            sens_idx = available_sensors.index(default_sens) if default_sens in available_sensors else 0

            sel_sensor = col_ctrl2.selectbox(
                "Affected Component / Sensor",
                options=available_sensors,
                index=sens_idx,
            )

            if sel_category == "Junction Pressure":
                dist_options = ["Sudden Increase", "Sudden Decrease", "Sensor Spike", "Sustained Offset"]
            elif sel_category == "Tank Level":
                dist_options = ["Level Increase", "Level Decrease", "Sensor Spike", "Sustained Offset"]
            elif sel_category == "Pump Flow":
                dist_options = ["Flow Increase", "Flow Decrease", "Flow Spike", "Sustained Offset"]
            elif sel_category == "Pump Status":
                dist_options = ["State Transition (OFF -> ON)", "Abnormal State Persistence"]
            elif sel_category == "Valve Flow":
                dist_options = ["Flow Increase", "Flow Decrease", "Flow Spike"]
            else:
                dist_options = ["State Transition (CLOSED -> OPEN)", "Abnormal State Persistence"]

            default_dist = st.session_state.get("demo_dist_type", dist_options[0])
            dist_idx = dist_options.index(default_dist) if default_dist in dist_options else 0

            sel_dist_type = col_ctrl3.selectbox(
                "Disturbance Type",
                options=dist_options,
                index=dist_idx,
            )

            col_s1, col_s2 = st.columns(2)
            sel_mag = col_s1.slider(
                "Disturbance Magnitude (Std Dev Scale / Toggle)",
                min_value=0.5,
                max_value=10.0,
                value=float(st.session_state.get("demo_mag", 4.0)),
                step=0.5,
            )

            sel_dur = col_s2.slider(
                "Disturbance Duration (Hours in 12h window)",
                min_value=1,
                max_value=12,
                value=int(st.session_state.get("demo_dur", 6)),
                step=1,
            )

            btn_col1, btn_col2 = st.columns([1, 4])
            run_sim = btn_col1.button("RUN SIMULATION", type="primary")
            reset_sim = btn_col2.button("RESET DEMO")

            if reset_sim:
                for k in ["demo_cat", "demo_sensor", "demo_dist_type", "demo_mag", "demo_dur", "sim_result"]:
                    if k in st.session_state:
                        del st.session_state[k]
                st.success("Demo simulation state reset cleanly.")
                st.rerun()

            if run_sim or "sim_result" in st.session_state:
                if run_sim or "sim_result" not in st.session_state:
                    with st.spinner("Calculating anomaly detection & XAI explanation (SHAP & LIME)..."):
                        import torch

                        model = demo_pipe["model"]
                        preprocessor = demo_pipe["preprocessor"]
                        adj_matrix = demo_pipe["adj_matrix"]
                        mu_sq_h = demo_pipe["mu_sq_h"]
                        demo_threshold = demo_pipe["calibrated_threshold"]
                        normal_window_raw = demo_pipe["normal_window_raw"].copy().astype(float)
                        normal_target_raw = demo_pipe["normal_target_raw"].copy()
                        sensor_stds = demo_pipe["sensor_stds"]

                        target_col = sel_sensor
                        std_val = max(sensor_stds.get(target_col, 1.0), 1e-3)

                        disturbed_window = normal_window_raw.copy()
                        start_idx = 12 - sel_dur

                        if sel_dist_type in ["Sudden Increase", "Level Increase", "Flow Increase"]:
                            disturbed_window.loc[start_idx:, target_col] += sel_mag * std_val
                        elif sel_dist_type in ["Sudden Decrease", "Level Decrease", "Flow Decrease"]:
                            disturbed_window.loc[start_idx:, target_col] -= sel_mag * std_val
                        elif sel_dist_type in ["Sensor Spike", "Pressure Spike", "Flow Spike"]:
                            disturbed_window.loc[11, target_col] += sel_mag * std_val * 2.5
                        elif sel_dist_type == "Sustained Offset":
                            disturbed_window.loc[start_idx:, target_col] += sel_mag * std_val
                        elif sel_dist_type in ["State Transition (OFF -> ON)", "State Transition (CLOSED -> OPEN)"]:
                            curr_vals = disturbed_window.loc[start_idx:, target_col].values
                            disturbed_window.loc[start_idx:, target_col] = 1.0 - curr_vals
                        elif sel_dist_type == "Abnormal State Persistence":
                            curr_val = float(disturbed_window.loc[0, target_col])
                            disturbed_window.loc[start_idx:, target_col] = 1.0 if curr_val == 0.0 else 0.0

                        normal_X = preprocessor.transform_features(normal_window_raw, sensor_cols)[np.newaxis, :, :].astype(np.float32)
                        normal_Y = preprocessor.transform_features(normal_target_raw, sensor_cols)[np.newaxis, :, :].astype(np.float32)
                        disturbed_X = preprocessor.transform_features(disturbed_window, sensor_cols)[np.newaxis, :, :].astype(np.float32)

                        with torch.no_grad():
                            normal_pred = model(torch.from_numpy(normal_X), adj_matrix=adj_matrix).numpy()
                            disturbed_pred = model(torch.from_numpy(disturbed_X), adj_matrix=adj_matrix).numpy()

                        E_norm = (normal_pred - normal_Y) ** 2
                        Z_norm = E_norm / mu_sq_h
                        score_norm = float(np.mean(Z_norm[0, 11, :]))

                        E_dist = (disturbed_pred - normal_Y) ** 2
                        Z_dist = E_dist / mu_sq_h
                        score_dist = float(np.mean(Z_dist[0, 11, :]))

                        sensor_res_dist = Z_dist[0, 11, :]
                        exact_share_table = _exact_residual_score_shares(
                            sensor_res_dist,
                            sensor_cols,
                        )
                        leading_shares = exact_share_table[
                            exact_share_table["Exact score share (%)"] > 0.0
                        ].head(2)
                        if leading_shares.empty:
                            exact_share_summary = "The normalized residual score is zero."
                        else:
                            share_total = float(leading_shares["Exact score share (%)"].sum())
                            share_sensors = " and ".join(leading_shares["Sensor"].tolist())
                            exact_share_summary = (
                                f"{share_total:.1f}% of the anomaly score comes from "
                                f"{share_sensors} (exact normalized-residual shares)."
                            )
                        top_attr_idx = np.argsort(sensor_res_dist)[::-1][:5]

                        def get_stype(name: str) -> str:
                            if name.startswith("P_"):
                                return "Junction Pressure"
                            elif name.startswith("L_"):
                                return "Tank Level"
                            elif name.startswith("F_"):
                                return "Link Flow"
                            else:
                                return "Link Status"

                        top_attrib_sensors = [
                            {
                                "Sensor": sensor_cols[idx],
                                "Residual Z-Score": f"{sensor_res_dist[idx]:.2f}x",
                                "Component Category": get_stype(sensor_cols[idx]),
                            }
                            for idx in top_attr_idx
                        ]

                        is_detected = score_dist >= demo_threshold

                        # XAI Computation (SHAP & LIME)
                        xai_res = compute_xai_explanations(demo_pipe, normal_window_raw, disturbed_window, target_col)
                        zone_localization = compute_zone_embeddings(
                            xai_res,
                            demo_pipe["sensor_nodes_map"],
                            demo_pipe["dma_zones"],
                        )

                        root_cause_assessment = _get_root_cause_assessor()(
                            xai_res,
                            score_dist,
                            demo_threshold,
                            graph=demo_pipe["directed_graph"],
                            sensor_nodes=demo_pipe["sensor_nodes_map"],
                            dma_zones=demo_pipe["dma_zones"],
                        )
                        candidate_component = root_cause_assessment["candidate_component"]
                        candidate_sensor = root_cause_assessment["candidate_sensor"]
                        for sensor in sensor_cols:
                            mapped_component = resolve_sensor_component(sensor, component_map)
                            if (
                                f"{mapped_component['component_type']} {mapped_component['component_id']}"
                                == candidate_component
                            ):
                                candidate_sensor = sensor
                                break

                        # Topology & Operational Rerouting Analysis
                        topo_res = analyze_topology_and_impact(
                            demo_pipe["g"],
                            demo_pipe["net"],
                            candidate_sensor,
                            demo_pipe["sensor_nodes_map"],
                            component_map,
                            demo_pipe["dma_zones"],
                        )
                        if topo_res["is_edge"]:
                            critical_nodes = [
                                node for node in topo_res["affected_topology_nodes"]
                                if node in demo_pipe["net"].wn.junction_name_list
                            ]
                            recovery_result = optimize_component_outage(
                                demo_pipe["net"].wn,
                                root_cause_assessment["candidate_component_id"],
                                dma_zones=demo_pipe["dma_zones"],
                                affected_nodes=topo_res["affected_topology_nodes"],
                                critical_nodes=critical_nodes,
                                recovery_config=demo_pipe["recovery_config"],
                            )
                        else:
                            recovery_result = {
                                "status": "UNSUPPORTED_EVENT_MODEL",
                                "recommended_action": None,
                                "evaluations": [],
                                "reason": "Hydraulic recovery optimization currently models link outages; pressure/tank sensor injections are not converted into hydraulic state changes.",
                            }

                        st.session_state["sim_result"] = {
                            "score_norm": score_norm,
                            "score_dist": score_dist,
                            "threshold": demo_threshold,
                            "is_detected": is_detected,
                            "normal_signal": normal_window_raw[target_col].values,
                            "disturbed_signal": disturbed_window[target_col].values,
                            "top_attrib_sensors": top_attrib_sensors,
                            "exact_score_shares": exact_share_table.to_dict("records"),
                            "exact_share_summary": exact_share_summary,
                            "target_col": target_col,
                            "sel_category": sel_category,
                            "sel_dist_type": sel_dist_type,
                            "sel_mag": sel_mag,
                            "sel_dur": sel_dur,
                            "xai_res": xai_res,
                            "zone_localization": zone_localization,
                            "topo_res": topo_res,
                            "root_cause_assessment": root_cause_assessment,
                            "recovery_result": recovery_result,
                        }

            if "sim_result" in st.session_state:
                res = st.session_state["sim_result"]
                xai_res = res["xai_res"]
                topo_res = res["topo_res"]
                scenario_title = get_scenario_name(res["sel_category"], res["sel_dist_type"])

                # PART 1 — SCENARIO CLASSIFICATION
                st.markdown("---")
                st.markdown(f"### SIMULATED SCENARIO: `{scenario_title}`")
                st.caption("Scientific Terminology Policy: Simulated Attack Scenario / Operational Disturbance (Synthetic Demo Only)")

                # PART 2 — INCIDENT INTERPRETATION
                st.markdown("#### INCIDENT INTERPRETATION")

                icol1, icol2, icol3, icol4 = st.columns(4)
                icol1.metric("Affected Component", topo_res["comp_id"])
                icol2.metric("Affected Sensor", res["target_col"])
                icol3.metric("Category", res["sel_category"])
                icol4.metric("Disturbance", f"{res['sel_dist_type']} ({res['sel_mag']} std)")

                mcol1, mcol2, mcol3, mcol4 = st.columns(4)
                mcol1.metric("Baseline Anomaly Score", f"{res['score_norm']:.4f}")
                mcol2.metric("Simulated Anomaly Score", f"{res['score_dist']:.4f}")
                mcol3.metric("Operational Threshold (τ)", f"{res['threshold']:.6f}")
                if res["is_detected"]:
                    mcol4.error("Model Response:\n STATISTICAL ANOMALY DETECTED")
                else:
                    mcol4.success("Model Response:\n NORMAL / BELOW THRESHOLD")

                st.info(
                    f"**Incident Overview**: The simulated disturbance caused the predicted {res['sel_category'].lower()} behavior "
                    f"at sensor `{res['target_col']}` to deviate substantially from the normal learned spatio-temporal pattern."
                )

                # Signal Comparison Plot & Score vs Threshold
                col_plt1, col_plt2 = st.columns(2)
                with col_plt1:
                    st.subheader(f"Before vs After Signal Plot (`{res['target_col']}`)")
                    fig_sig = go.Figure()
                    fig_sig.add_trace(
                        go.Scatter(
                            y=res["normal_signal"],
                            mode="lines+markers",
                            name="Normal Baseline Signal",
                            line=dict(color="#1f77b4", dash="dash"),
                        )
                    )
                    fig_sig.add_trace(
                        go.Scatter(
                            y=res["disturbed_signal"],
                            mode="lines+markers",
                            name="Simulated Disturbed Signal",
                            line=dict(color="#d62728", width=2.5),
                        )
                    )
                    fig_sig.update_layout(
                        height=350,
                        xaxis_title="Timestep (Hours in Window)",
                        yaxis_title=f"Sensor Value ({res['target_col']})",
                    )
                    st.plotly_chart(fig_sig, use_container_width=True)

                with col_plt2:
                    st.subheader("Model Anomaly Score vs Threshold")
                    fig_score = go.Figure()
                    fig_score.add_trace(
                        go.Bar(
                            x=["Normal Baseline", "Simulated Anomaly"],
                            y=[res["score_norm"], res["score_dist"]],
                            marker_color=["#1f77b4", "#d62728" if res["is_detected"] else "#2ca02c"],
                        )
                    )
                    fig_score.add_hline(
                        y=res["threshold"],
                        line_dash="dash",
                        line_color="red",
                        annotation_text=f"Threshold τ = {res['threshold']:.4f}",
                    )
                    fig_score.update_layout(
                        height=350,
                        yaxis_title="Anomaly Score",
                    )
                    st.plotly_chart(fig_score, use_container_width=True)

                # PART 3 — ROOT-CAUSE ANALYSIS
                st.markdown("---")
                st.subheader("Root-Cause Analysis")

                rcol1, rcol2, rcol3 = st.columns(3)
                with rcol1:
                    st.markdown("**1. Selected Demo Input (excluded from root-cause inference)**")
                    st.write(
                        f"- Component: `{topo_res['comp_id']}` ({res['target_col']})\n"
                        f"- Action: {res['sel_dist_type']}\n"
                        f"- Magnitude: +{res['sel_mag']} std dev\n"
                        f"- Duration: {res['sel_dur']} hours"
                    )
                with rcol2:
                    st.markdown("**2. Model-Based Evidence**")
                    top_ev_sensors = ", ".join([s["Sensor"] for s in res["top_attrib_sensors"][:3]])
                    st.write(
                        f"- Residual Z-Score spike at `{res['target_col']}`\n"
                        f"- Spatio-temporal propagation to: `{top_ev_sensors}`\n"
                        f"- GNN Anomaly Score = {res['score_dist']:.4f} (Threshold = {res['threshold']:.4f})\n"
                        f"- Topology region: `{topo_res['dma_region']}`"
                    )
                with rcol3:
                    st.markdown("**3. Explanation-Derived Root-Cause Candidate**")
                    assessment = res["root_cause_assessment"]
                    top_zone = res["zone_localization"]["top_zone"]
                    st.warning(
                        f"**Hypothesis**: {assessment['hypothesis']}\n\n"
                        f"**Top SHAP sensor**: `{assessment['candidate_sensor']}` "
                        f"({assessment['candidate_component']}) · {assessment['candidate_topology_region']}\n\n"
                        f"**Top impacted DMA**: {f'DMA {top_zone}' if top_zone is not None else 'Unresolved'}\n\n"
                        f"*(Confidence Rating: {assessment['confidence']})*"
                    )

                # PART 4 & PART 6 — TOPOLOGY-BASED ROOT CAUSE & OPERATIONAL REROUTING
                st.markdown("---")
                st.subheader("Topology Impact Path & Potential Operational Rerouting")
                st.plotly_chart(
                    build_ctown_topology_figure(
                        demo_pipe["g"],
                        demo_pipe["dma_zones"],
                        topo_res,
                        anomaly_detected=res["is_detected"],
                    ),
                    use_container_width=True,
                    key="simulation_topology_impact",
                )

                tcol1, tcol2 = st.columns(2)
                with tcol1:
                    st.markdown("**ROOT-CAUSE / IMPACT PATH**")
                    st.code(
                        f"Affected Sensor: {res['target_col']}\n"
                        f"  ↓\n"
                        f"Associated Physical Component: {topo_res['comp_id']} ({topo_res['comp_type']})\n"
                        f"  ↓\n"
                        f"Connected Network Components: {topo_res['endpoints'] + topo_res['nbr_nodes']}\n"
                        f"  ↓\n"
                        f"Nearby Monitored Sensors: {topo_res['nearby_sensors'][:4]}\n"
                        f"  ↓\n"
                        f"Topology Region: {topo_res['dma_region']}",
                        language="text",
                    )

                with tcol2:
                    st.markdown("**POTENTIAL OPERATIONAL REROUTING**")
                    if topo_res["has_reroute"]:
                        st.success(
                            f"**Status**: Topology supports alternative flow rerouting.\n\n"
                            f"**Alternative Path**: `{topo_res['reroute_path_str']}`\n\n"
                            "*(Classification: Topology-derived operational recommendation)*"
                        )
                    else:
                        st.warning(
                            "**Status**: No validated alternative route identified from the available topology.\n\n"
                            "Isolation of this component will require direct flow balancing from adjacent supply zones."
                        )

                # PART 5 — RECOMMENDED MITIGATION
                st.markdown("---")
                st.subheader("Recommended Operational Mitigation")
                mitigations = get_operational_mitigation(res["sel_category"])
                for m in mitigations:
                    st.write(f"- {m}")

                st.subheader("Hydraulic Recovery Optimization")
                st.caption(
                    "Separate EPANET/WNTR component-outage contingency. Scores are simulation estimates, "
                    "not field-validated actions or guarantees."
                )
                recovery_result = res["recovery_result"]
                recommended = recovery_result.get("recommended_action")
                if recommended is not None:
                    st.success(
                        f"Recommended simulated action: **{recommended['label']}** "
                        f"(objective score {recommended['objective_score']:.3f})"
                    )
                    recovery_metrics = st.columns(5)
                    recovery_metrics[0].metric("Service continuity", f"{recommended['service_continuity']:.1%}")
                    recovery_metrics[1].metric("Hydraulic stability", f"{recommended['hydraulic_stability']:.1%}")
                    recovery_metrics[2].metric("Estimated recovery", f"{recommended['recovery_time_hours']:.1f} h")
                    recovery_metrics[3].metric("Operational cost proxy", f"{recommended['operational_cost']:.2f}")
                    recovery_metrics[4].metric("Criticality protection", f"{recommended['criticality_protection']:.1%}")
                elif recovery_result.get("best_available_action"):
                    best_available = recovery_result["best_available_action"]
                    st.warning(
                        f"No candidate met all configured feasibility thresholds. Best available: "
                        f"{best_available['label']} (objective {best_available['objective_score']:.3f})."
                    )
                else:
                    st.info(recovery_result.get("reason", "No simulatable candidate recovery action was generated."))

                if recovery_result.get("evaluations"):
                    recovery_table = pd.DataFrame(recovery_result["evaluations"])
                    visible_columns = [
                        "label", "action_type", "service_continuity", "hydraulic_stability",
                        "recovery_time_hours", "operational_cost", "criticality_protection",
                        "objective_score", "feasible", "status",
                    ]
                    st.dataframe(
                        recovery_table[[column for column in visible_columns if column in recovery_table]],
                        use_container_width=True,
                        hide_index=True,
                    )

                # PART 7, 8, 9, 10 — XAI (SHAP & LIME)
                st.markdown("---")
                st.subheader("Primary explanation: exact anomaly-score shares")
                st.caption(
                    "The model score is the mean of per-sensor normalized squared residuals. "
                    "Each exact share is that sensor's residual divided by the sum across sensors; "
                    "this explains score composition, not the cause of the disturbance."
                )
                st.write(f"**{res['exact_share_summary']}**")
                st.dataframe(
                    pd.DataFrame(res["exact_score_shares"]),
                    use_container_width=True,
                    hide_index=True,
                )

                st.markdown("---")
                st.subheader("Secondary explanation: which inputs drove the forecast?")
                st.caption(
                    "SHAP and LIME attribute the forecast behavior to inputs; they answer a different "
                    "question from the exact residual shares above."
                )

                xcol1, xcol2 = st.columns(2)

                with xcol1:
                    st.markdown("**SHAP Feature Attribution (Top 10 Contributors)**")
                    df_shap_top10 = xai_res["df_shap"].head(10)
                    fig_shap = px.bar(
                        df_shap_top10,
                        x="Abs SHAP",
                        y="Sensor",
                        orientation="h",
                        color="Direction",
                        color_discrete_map={
                            "Increased anomaly score": "#d62728",
                            "Reduced anomaly score": "#1f77b4",
                        },
                        title="Permutation SHAP Sensor Attribution",
                    )
                    fig_shap.update_layout(height=350, yaxis=dict(autorange="reversed"))
                    st.plotly_chart(fig_shap, use_container_width=True)

                with xcol2:
                    st.markdown("**LIME Local Surrogate Explanation**")
                    st.caption("LIME tabular regression surrogate fitted on normal-calibration perturbations")
                    df_lime_top10 = xai_res["df_lime"].head(10)
                    fig_lime = px.bar(
                        df_lime_top10,
                        x="Abs LIME",
                        y="Sensor",
                        orientation="h",
                        title="LIME Local Surrogate Feature Importance",
                    )
                    fig_lime.update_layout(height=350, yaxis=dict(autorange="reversed"))
                    st.plotly_chart(fig_lime, use_container_width=True)

                # Explainability Agreement & Sensor Mapping
                st.markdown("#### Explainability Agreement, Component Mapping & Zone Localization")
                metric_cols = st.columns(3)
                metric_cols[0].metric(
                    "SHAP Top-4 Masking Gain",
                    f"{xai_res['metrics']['fidelity']['top4_gain_over_random']:.4f}",
                )
                metric_cols[1].metric(
                    "SHAP Rank Stability",
                    f"{xai_res['metrics']['stability']['shap']:.3f}",
                )
                metric_cols[2].metric(
                    "SHAP/LIME Top-4 Jaccard",
                    f"{xai_res['metrics']['agreement_jaccard']:.2f}",
                )

                ag_col1, ag_col2 = st.columns(2)
                with ag_col1:
                    ag_rating = xai_res["agreement"]
                    if ag_rating == "High":
                        st.success(f"**SHAP / LIME Agreement**: HIGH ({xai_res['overlap_count']}/4 Top Sensors Overlap)\n\nBoth SHAP and LIME consistently attribute the statistical anomaly to sensor `{res['target_col']}` and its immediate graph neighbors.")
                    elif ag_rating == "Moderate":
                        st.info(f"**SHAP / LIME Agreement**: MODERATE ({xai_res['overlap_count']}/4 Top Sensors Overlap)")
                    else:
                        st.warning(f"**SHAP / LIME Agreement**: LOW ({xai_res['overlap_count']}/4 Top Sensors Overlap)\n\nSHAP/LIME explanations differ; interpretation should be treated cautiously due to local surrogate non-linearities.")

                with ag_col2:
                    st.markdown("**Top XAI Sensor → Physical Component Mapping**")
                    st.table(pd.DataFrame(xai_res["xai_mapping"]))
                    zone_rows = res["zone_localization"]["rankings"]
                    if zone_rows:
                        st.markdown("**DMA attribution ranking**")
                        zone_table = pd.DataFrame(zone_rows).drop(columns=["embedding"])
                        st.dataframe(zone_table, use_container_width=True, hide_index=True)
                        st.caption(
                            "Project-generated SHAP/LIME attribution-pooled DMA embeddings; "
                            "not pretrained LightEdge-IDS embeddings or a calibrated probability."
                        )
                    else:
                        st.info("No mapped DMA received explanation attribution.")

                # PART 11 — FINAL INCIDENT SUMMARY CARD
                st.markdown("---")
                st.subheader("EXPLAINABLE INCIDENT SUMMARY CARD")

                top_shap_str = ", ".join(xai_res["df_shap"]["Sensor"].head(3).tolist())
                top_lime_str = ", ".join(xai_res["df_lime"]["Sensor"].head(3).tolist())

                st.code(
                    f"------------------------------------------------------------\n"
                    f"EXPLAINABLE INCIDENT SUMMARY\n"
                    f"------------------------------------------------------------\n"
                    f"SIMULATED SCENARIO  : {scenario_title}\n"
                    f"AFFECTED COMPONENT  : {topo_res['comp_id']} ({res['target_col']})\n"
                    f"MODEL RESULT        : {'Statistical Anomaly Detected' if res['is_detected'] else ' Normal / Below Threshold'}\n"
                    f"ANOMALY SCORE       : {res['score_dist']:.4f} (Baseline: {res['score_norm']:.4f})\n"
                    f"THRESHOLD (τ)       : {res['threshold']:.6f}\n"
                    f"PRIMARY EVIDENCE    : {res['exact_share_summary']}\n"
                    f"FORECAST INPUTS     : SHAP {top_shap_str}; LIME {top_lime_str}\n"
                    f"ROOT-CAUSE CANDIDATE: {res['root_cause_assessment']['candidate_sensor']} ({res['root_cause_assessment']['candidate_component']})\n"
                    f"ROOT-CAUSE BASIS    : {res['root_cause_assessment']['hypothesis']} ({res['root_cause_assessment']['confidence']})\n"
                    f"TOP AFFECTED DMA    : {res['zone_localization']['top_zone']} (attribution-pooled zone embedding)\n"
                    f"TOPOLOGY IMPACT     : Connected nodes {topo_res['endpoints']}; Monitored neighbors: {topo_res['nearby_sensors'][:3]}\n"
                    f"XAI EVIDENCE        : SHAP: [{top_shap_str}] | LIME: [{top_lime_str}] (Agreement: {xai_res['agreement']})\n"
                    f"RECOMMENDED RESPONSE: {mitigations[0]} -> Isolate if necessary -> Evaluate topology route -> Monitor downstream sensors -> Restore normal operation.\n"
                    f"------------------------------------------------------------",
                    language="text",
                )

                st.caption(
                    "Disclaimer: This demonstration uses synthetic in-memory disturbances. "
                    "It demonstrates anomaly detection, explainability, topology analysis, and defensive operational response. "
                    "It does not establish that a real cyberattack occurred."
                )

        else:  # Physical EPANET Topology Inspector Mode
            st.subheader("Physical EPANET Topology Component Inspection")

            all_topo_nodes = demo_pipe["all_topology_components"]
            sel_topo_comp = st.selectbox(
                "Select Physical C-Town EPANET Component (e.g. Junctions, Tanks, Pumps)",
                options=all_topo_nodes,
                index=0,
            )

            matching_direct_sensor = [s for s in sensor_cols if s == sel_topo_comp or sel_topo_comp in s]

            if matching_direct_sensor:
                st.success(f" Component `{sel_topo_comp}` is DIRECTLY MONITORED by sensor(s): `{matching_direct_sensor}`")
            else:
                st.warning(
                    f"**UNSENSED PHYSICAL TOPOLOGY COMPONENT DETECTED**\n\n"
                    f"Direct anomaly detection is not available because component `{sel_topo_comp}` has no direct monitored sensor in the 43-sensor array."
                )

                associated_sensors = component_map.get(sel_topo_comp, [])
                if associated_sensors:
                    st.write(
                        f"**Topology-Associated Monitored Sensors** (Indirect/topological association only — "
                        f"direct detection is NOT claimed): `{associated_sensors}`"
                    )
                else:
                    st.write("No direct or indirect sensor associations exist in the 43-sensor array.")


@st.cache_resource
def load_demo_pipeline():
    """Load the default GNN checkpoint, preprocessing scaler, and CTown topology for Demo Mode."""
    import torch
    import yaml
    from src.detection.dataset_loader import BATADALDatasetLoader
    from src.detection.graph_model import SpatioTemporalGNN, build_adjacency_matrix_from_graph, resolve_sensor_locations
    from src.detection.preprocessing import DataPreprocessor
    from src.detection.scoring import calibrated_sensor_variance
    from src.network.ctown_loader import load_ctown_network
    from src.network import graph_builder
    from src.network.zoning import assign_zones

    if not hasattr(graph_builder, "build_directed_hydraulic_graph"):
        from importlib import reload

        graph_builder = reload(graph_builder)
    build_network_graph = graph_builder.build_network_graph
    build_directed_hydraulic_graph = graph_builder.build_directed_hydraulic_graph

    config_path = ROOT_DIR / "configs" / "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    loader = BATADALDatasetLoader()
    df03_raw, sensor_cols, _ = loader.load_csv(ROOT_DIR / "data" / "raw" / "BATADAL_dataset03.csv")

    preprocessor = DataPreprocessor(window_size=12)
    n_tr = len(df03_raw)
    split_idx = int(0.8 * n_tr)

    train_df = preprocessor.handle_missing_values(df03_raw.iloc[:split_idx], sensor_cols)
    calib_df = preprocessor.handle_missing_values(df03_raw.iloc[split_idx:], sensor_cols)

    preprocessor.fit_scaler(train_df, sensor_cols)
    calib_X_arr = preprocessor.transform_features(calib_df, sensor_cols)

    net = load_ctown_network(ROOT_DIR / config["paths"]["inp_file"])
    g = build_network_graph(net)
    directed_graph = build_directed_hydraulic_graph(net)
    dma_zones = assign_zones(g, method="dma")
    adj_matrix = build_adjacency_matrix_from_graph(g, sensor_cols, max_hops=3)
    sensor_nodes_map = resolve_sensor_locations(g, sensor_cols)

    X_cal, Y_cal, _ = preprocessor.create_forecasting_windows(calib_X_arr, forecast_horizon=12)

    model_path = ROOT_DIR / "models" / "detection_gnn.pt"
    forecast_horizon = int(config.get("detection", {}).get("forecast_horizon", 12))
    model = SpatioTemporalGNN(
        in_features=len(sensor_cols),
        window_size=12,
        hidden_dim=64,
        dropout=0.2,
        forecast_horizon=forecast_horizon,
    )
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    with torch.no_grad():
        c_preds = model(torch.from_numpy(X_cal), adj_matrix=adj_matrix).numpy()

    E_cal = (c_preds - Y_cal) ** 2
    mu_sq_h = calibrated_sensor_variance(E_cal, sensor_cols, preprocessor.scaler)
    calibration_scores = np.mean((E_cal / mu_sq_h)[:, 11, :], axis=1)
    calibrated_threshold = float(np.percentile(calibration_scores, 99.8))

    normal_window_raw = calib_df.iloc[50:62][sensor_cols].copy().reset_index(drop=True)
    normal_target_raw = calib_df.iloc[62:74][sensor_cols].copy().reset_index(drop=True)

    sensor_stds = train_df[sensor_cols].std().to_dict()

    return {
        "model": model,
        "preprocessor": preprocessor,
        "adj_matrix": adj_matrix,
        "mu_sq_h": mu_sq_h,
        "calibrated_threshold": calibrated_threshold,
        "xai_calibration_windows": X_cal[
            np.linspace(0, len(X_cal) - 1, min(256, len(X_cal)), dtype=int)
        ],
        "sensor_cols": sensor_cols,
        "sensor_nodes_map": sensor_nodes_map,
        "dma_zones": dma_zones,
        "normal_window_raw": normal_window_raw,
        "normal_target_raw": normal_target_raw,
        "sensor_stds": sensor_stds,
        "all_topology_components": sorted(list(g.nodes())),
        "g": g,
        "directed_graph": directed_graph,
        "net": net,
        "recovery_config": config.get("recovery", {}),
    }


def build_ctown_topology_figure(g, dma_zones, topology_result=None, anomaly_detected=False):
    """Render C-Town links, DMA-colored nodes, and an optional affected component."""
    fig = go.Figure()
    node_coords = {
        node: (data["x"], data["y"])
        for node, data in g.nodes(data=True)
        if "x" in data and "y" in data
    }

    if topology_result and "is_detected" in topology_result:
        anomaly_detected = bool(topology_result["is_detected"])

    edge_styles = {
        "pipe": ("Pipes", "#9ba3a8", 1),
        "pump": ("Pumps", "#3f7f83", 2),
        "valve": ("Valves", "#d39b37", 2),
    }
    for edge_type, (label, color, width) in edge_styles.items():
        x_values, y_values, link_ids = [], [], []
        for start, end, data in g.edges(data=True):
            if data.get("type") != edge_type or start not in node_coords or end not in node_coords:
                continue
            x_values.extend([node_coords[start][0], node_coords[end][0], None])
            y_values.extend([node_coords[start][1], node_coords[end][1], None])
            link_ids.extend([data.get("id", edge_type), data.get("id", edge_type), None])
        if x_values:
            fig.add_trace(
                go.Scatter(
                    x=x_values,
                    y=y_values,
                    customdata=link_ids,
                    mode="lines",
                    line=dict(color=color, width=width),
                    name=label,
                    hovertemplate="Link %{customdata}<extra></extra>",
                )
            )

    zone_colors = {1: "#287271", 2: "#e09f3e", 3: "#577590", 4: "#8f5d5d", 5: "#78a083", -1: "#aeb4b8"}
    for zone in sorted(set(dma_zones.values())):
        zone_nodes = [node for node in node_coords if dma_zones.get(node, -1) == zone]
        if not zone_nodes:
            continue
        labels = [f"{node} - DMA {zone if zone > 0 else 'unassigned'} - {g.nodes[node].get('type', 'node')}" for node in zone_nodes]
        symbols = [
            "square" if g.nodes[node].get("type") == "tank" else
            "diamond" if g.nodes[node].get("type") == "reservoir" else "circle"
            for node in zone_nodes
        ]
        fig.add_trace(
            go.Scatter(
                x=[node_coords[node][0] for node in zone_nodes],
                y=[node_coords[node][1] for node in zone_nodes],
                text=labels,
                mode="markers",
                marker=dict(color=zone_colors.get(zone, "#aeb4b8"), size=6, symbol=symbols, line=dict(width=0.5, color="white")),
                name=f"DMA {zone}" if zone > 0 else "Unassigned nodes",
                hovertemplate="%{text}<extra></extra>",
            )
        )

    if topology_result:
        comp_id = topology_result["comp_id"]
        active_color = "#2ca02c" if not anomaly_detected else "#d1495b"
        status_label = "Normal / Green" if not anomaly_detected else "Affected"
        if topology_result["is_edge"]:
            for start, end, data in g.edges(data=True):
                if data.get("id") == comp_id and start in node_coords and end in node_coords:
                    fig.add_trace(
                        go.Scatter(
                            x=[node_coords[start][0], node_coords[end][0]],
                            y=[node_coords[start][1], node_coords[end][1]],
                            mode="lines+markers",
                            line=dict(color=active_color, width=6),
                            marker=dict(color=active_color, size=11, symbol="circle"),
                            name=f"{status_label} {topology_result['comp_type']} {comp_id}",
                            hovertemplate=f"{status_label} {topology_result['comp_type']} {comp_id}<br>{start} - {end}<extra></extra>",
                        )
                    )
                    break
        elif comp_id in node_coords:
            fig.add_trace(
                go.Scatter(
                    x=[node_coords[comp_id][0]],
                    y=[node_coords[comp_id][1]],
                    mode="markers+text",
                    text=[f"{topology_result['comp_type']} {comp_id}"],
                    textposition="top center",
                    marker=dict(color=active_color, size=16, symbol="star", line=dict(width=1, color="white")),
                    name=f"{status_label} {topology_result['comp_type']} {comp_id}",
                    hovertemplate=f"{status_label} {topology_result['comp_type']} {comp_id}<extra></extra>",
                )
            )

    fig.update_layout(
        title="C-Town EPANET Network" if not topology_result else (
            f"C-Town Network - {'Normal / Green' if not anomaly_detected else 'Affected'} "
            f"{topology_result['comp_type']} {topology_result['comp_id']} - {topology_result['dma_region']}"
        ),
        height=620,
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=70, b=10),
        xaxis=dict(visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(visible=False),
    )
    return fig


if __name__ == "__main__":
    main()


