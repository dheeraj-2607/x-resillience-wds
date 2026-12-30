"""Generate the Stage 2 report and publication figures from saved benchmark outputs."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.impact.cpis import read_affected_zone_fraction


RESULTS = ROOT / "results"
FIGURES = RESULTS / "final_figures"

METHODS = {
    "A_raw_residual": "A · Raw residual",
    "B_shap_direct_no_graph": "B · SHAP",
    "D_proposed_ppr_plus_shap": "D · PPR + SHAP",
    "E_hydraulic_signature": "E · Hydraulic signature",
    "E2_signature_own_masked": "E2 · Candidate-own masked",
}
GENERALIZATION_METHODS = {
    "A_raw_residual",
    "B_shap_direct_no_graph",
    "E_hydraulic_signature",
    "E2_signature_own_masked",
}


def load_json(relative_path: str) -> dict[str, Any]:
    path = RESULTS / relative_path
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def load_csv(relative_path: str) -> list[dict[str, str]]:
    path = RESULTS / relative_path
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Expected numeric value, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Expected finite number, got {value!r}")
    return result


def fmt(value: Any, digits: int = 2) -> str:
    return f"{number(value):.{digits}f}"


def markdown_escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def metric_cell(metric: dict[str, Any]) -> str:
    return f"{fmt(metric['mean'], 1)} ± {fmt(metric['std'], 1)}%"


def build_stage2_report() -> str:
    localization = load_json("fair_localization_report.json")
    bootstrap_rows = load_csv("fair_localization_bootstrap.csv")
    generalization = load_json("method_e_generalization/final_summary.json")
    generalization_bootstrap = load_json("method_e_generalization/bootstrap_report.json")
    generalization_rows = load_csv("method_e_generalization/localization_evaluation.csv")
    cpis = load_json("cpis_simulation_report.json")
    cpis_rows = load_csv("cpis_simulation_table.csv")
    stored_weights = cpis["default_weights"]
    default_weights = {
        "pressure_impact": stored_weights.get("pressure_impact"),
        "flow_impact": stored_weights.get("flow_impact"),
        "service_disruption": stored_weights.get("service_disruption"),
        "affected_zone_fraction": read_affected_zone_fraction(stored_weights),
    }
    recovery = load_json("recovery_benchmark_report.json")
    explanation = load_json("explanation_quality_report.json")
    detection = load_json("multiseed_detection_report.json")

    if generalization["frozen_signature_sha256"] != generalization["signature_file_sha256_after_evaluation"]:
        raise ValueError("Frozen signature hash changed during the unseen-fault evaluation.")
    detector_training = generalization["detector_training"]
    loss_rows = detector_training["training_loss"]
    first_losses = [number(row["first_epoch"]) for row in loss_rows]
    last_losses = [number(row["last_epoch"]) for row in loss_rows]
    threshold_stability = detector_training["threshold_stability"]
    normal_dataset = generalization["normal_dataset"]
    mechanism_labels = {
        "original_controls_no_observed_actuator_status": "original controls (no observed actuator status)",
        "observed_actuator_status_replay": "observed actuator-status replay",
        "spoofed_sensor_drives_original_plc_rules": "spoofed sensor drives original PLC rules",
    }
    replay_counts = cpis["simulation"]["simulation_mechanism_counts"]
    replay_summary = ", ".join(
        f"{mechanism_labels.get(name, name)}: {count}"
        for name, count in replay_counts.items()
    )

    detected_rows = [
        row for row in detection["runs"]
        if row.get("adjacency") == "A_CTOWN"
    ]
    seeds = detection["seeds"]
    if len(detected_rows) != len(seeds):
        raise ValueError("Detection report does not contain one C-Town run per seed.")
    dataset04_f1 = np.array([
        number(row["report"]["Dataset04"]["metrics"]["f1_score"])
        for row in detected_rows
    ])
    test_f1 = np.array([
        number(row["report"]["Test Dataset"]["metrics"]["f1_score"])
        for row in detected_rows
    ])
    detection_line = (
        f"C-Town detection was reused from the five-seed normal-only run "
        f"(seeds {', '.join(map(str, seeds))}; no retraining for release integration). "
        f"Mean Dataset04 F1 was {dataset04_f1.mean():.3f} ± {dataset04_f1.std(ddof=1):.3f}; "
        f"held-out test F1 was {test_f1.mean():.3f} ± {test_f1.std(ddof=1):.3f}. "
        "These are benchmark scores, not field performance."
    )

    report: list[str] = [
        "# Stage 2 Results",
        "",
        "## Scope and reproducibility",
        "",
        "This report is rendered from the current JSON and CSV research artifacts by "
        "`scratch/generate_stage2_artifacts.py`; the reported values are not hand-entered. "
        "The experiments use the simulated C-Town network and BATADAL data. They are "
        "simulation-based research results, not field validation or evidence of a real attack.",
        "",
        detection_line,
        "",
        "R4 uses five seeds and 50 permutation-SHAP permutations. Detector timing ranks "
        "model-positive events before matching them to attack intervals; the separate "
        "oracle timing uses labeled intervals only as an explicitly evaluation-only upper bound. "
        "The paired attack bootstrap resamples the 14 attacks after averaging each attack's "
        "five seed outcomes, with identical sampled attacks for both methods.",
        "",
        "## R4 — Root-cause localization",
        "",
        "Source: `fair_localization_report.json`, `fair_localization_records.json`, "
        "`fair_localization_bootstrap.csv`, and the saved five-seed detector checkpoints.",
        "",
        "| Timing | Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Detected / total runs |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for timing in ("oracle", "detector"):
        timing_report = localization["timing"][timing]
        for method_key, label in METHODS.items():
            metrics = timing_report["methods"].get(method_key)
            if not isinstance(metrics, dict):
                continue
            runs = (
                f"{timing_report.get('detected_runs', 'N/A')} / {timing_report['attack_runs']}"
                if timing == "detector"
                else f"{timing_report.get('detected_runs', timing_report['attack_runs'])} / {timing_report['attack_runs']}"
            )
            report.append(
                f"| {timing.title()} | {label} | {metric_cell(metrics['top1'])} | "
                f"{metric_cell(metrics['top3'])} | {metric_cell(metrics['lenient_top1'])} | "
                f"{metric_cell(metrics['lenient_top3'])} | {runs} |"
            )

    report.extend([
        "",
        "Strict matching requires the predicted component label to equal the ground-truth target. "
        "Lenient matching accepts a target whose mapped component is among the corresponding "
        "network-related candidate labels, as defined by the benchmark scorer. The reported "
        "standard deviations describe variation across model seeds; they are not confidence intervals.",
        "",
        "Method E compares the absolute permutation-SHAP evidence vector with the frozen "
        "hydraulic sensitivity signatures using cosine similarity, retaining all observable "
        "sensor channels. The earlier target-aware masking of the true target's sensors has "
        "been removed. Changing attack type, target, or concealed-sensor metadata leaves the "
        "ranking unchanged. E2 is a separate candidate-wise variant that excludes only the "
        "candidate's own mapped sensor channels, never channels selected using the actual target.",
        "",
    ])

    old_report = RESULTS / "historical" / "method_e_ground_truth_masked_20261203" / "fair_localization_report.json"
    if old_report.is_file():
        old = json.loads(old_report.read_text(encoding="utf-8"))
        prior = number(old["timing"]["oracle"]["methods"]["E_hydraulic_signature"]["top3"]["mean"])
        corrected = number(localization["timing"]["oracle"]["methods"]["E_hydraulic_signature"]["top3"]["mean"])
        delta = corrected - prior
        report.append(
            f"The corrected oracle Method E Top-3 is {corrected:.1f}% versus {prior:.1f}% "
            f"in the preserved target-masked historical report ({delta:+.1f} percentage points). "
            "The historical figure is retained only as a comparison reference; it is not a target."
        )
        report.append("")

    report.extend([
        "### Paired attack bootstrap",
        "",
        "Differences are method A minus method B in percentage points. Percentile intervals "
        "use 10,000 resamples and seed 20261203.",
        "",
        "| Comparison | Timing | Metric | Difference (pp) | 95% CI (pp) | Attacks | Seeds | Resamples |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in bootstrap_rows:
        if row.get("status") != "available":
            continue
        report.append(
            f"| {row['comparison'].replace('_vs_', ' vs ')} | {row['timing'].title()} | "
            f"{row['metric']} | {fmt(row['point_difference_pct'])} | "
            f"[{fmt(row['ci95_lower_pct'])}, {fmt(row['ci95_upper_pct'])}] | "
            f"{row['n_attacks']} | {row['n_seeds']} | {row['n_resamples']} |"
        )

    report.extend([
        "",
        "These are attack-level paired intervals, not a generalization test. The R4 oracle "
        "interval for E versus B touches zero; the corresponding detector interval also "
        "touches zero. The independent seen/unseen experiment below is the preregistered "
        "generalization analysis.",
        "",
        "### Independent seen/unseen Method E evaluation",
        "",
        "The original 22 × 43 sensitivity signatures were frozen before evaluation. The "
        "signature hash before and after is "
        f"`{generalization['frozen_signature_sha256']}`. "
        f"The generator attempted {generalization['scenario_generation']['scenario_count']} "
        f"scenarios: {generalization['scenario_generation']['successful_scenarios']} simulated "
        f"successfully and {generalization['scenario_generation']['failed_scenarios']} failed. "
        f"All 22 assets are represented; the evaluated set includes "
        f"{generalization['scenario_counts']['seen']} seen and "
        f"{generalization['scenario_counts']['unseen']} unseen scenarios. "
        "Failed simulations remain in the scenario summary and are excluded from scored metrics.",
        "",
        "A simulator-matched normal year used WNTR, 43 sensors, and seeded hourly demand "
        f"multipliers with 5–10% variability ({normal_dataset['rows']} hourly rows; "
        f"SHA-256 `{normal_dataset['dataset_sha256']}`). The detector used the existing "
        f"normal-only 80/20 chronological train/calibration protocol across "
        f"{detector_training['epoch_count']} epochs and {len(detector_training['seeds'])} seeds. "
        f"Mean training loss decreased from {np.mean(first_losses):.4f} to "
        f"{np.mean(last_losses):.4f} across seeds. Normal calibration thresholds had mean "
        f"{fmt(threshold_stability['mean'], 3)} ± {fmt(threshold_stability['std'], 3)} "
        f"(range {fmt(threshold_stability['min'], 3)}–{fmt(threshold_stability['max'], 3)}). "
        "The detector "
        "alarmed in at least one seed for "
        f"{generalization['detector_coverage']['unseen']['scenarios_with_any_seed_alarm']}/"
        f"{generalization['detector_coverage']['unseen']['scenarios_evaluated']} unseen scenarios; "
        f"there were {generalization['detector_coverage']['unseen']['seed_runs_with_alarm']}/"
        f"{generalization['detector_coverage']['unseen']['seed_runs_evaluated']} unseen "
        "scenario-seed runs with alarms. Detector-timed localization counts non-detections "
        "as failures. Method D was not part of this independent evaluation.",
        "",
        "The following table reports strict and lenient Top-1/Top-3 means ± standard "
        "deviations across the five seeds for each evaluated method. The row counts are "
        "scenarios, not scenario-seed runs; these deviations are not confidence intervals.",
        "",
        "| Group | Timing | Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Scenarios |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    metric_names = {
        "top1": "strict_top1",
        "top3": "strict_top3",
        "lenient_top1": "lenient_top1",
        "lenient_top3": "lenient_top3",
    }
    evaluation_map: dict[tuple[str, str, str], dict[str, dict[str, str]]] = {}
    for row in generalization_rows:
        group = row["scenario_group"]
        if group not in ("seen", "unseen") or row["method"] not in GENERALIZATION_METHODS:
            continue
        evaluation_map.setdefault((group, row["timing"], row["method"]), {})[row["metric"]] = row
    for group in ("seen", "unseen"):
        for timing in ("oracle", "detector"):
            for method in sorted(GENERALIZATION_METHODS):
                values = evaluation_map.get((group, timing, method))
                if not values or not all(metric in values for metric in metric_names):
                    continue
                count = values["top3"]["n_scenarios"]
                label = METHODS[method]
                report.append(
                    f"| {group} | {timing} | {label} | "
                    f"{fmt(values['top1']['mean_pct'], 1)} ± {fmt(values['top1']['std_pct'], 1)}% | "
                    f"{fmt(values['top3']['mean_pct'], 1)} ± {fmt(values['top3']['std_pct'], 1)}% | "
                    f"{fmt(values['lenient_top1']['mean_pct'], 1)} ± {fmt(values['lenient_top1']['std_pct'], 1)}% | "
                    f"{fmt(values['lenient_top3']['mean_pct'], 1)} ± {fmt(values['lenient_top3']['std_pct'], 1)}% | {count} |"
                )

    report.extend([
        "",
        "Paired scenario bootstrap comparisons use 10,000 resamples, seed 20261206, and "
        "scenario IDs as the independent units; the five seed outcomes are averaged within "
        "each scenario before resampling.",
        "",
        "| Group | Comparison | Timing | Top-3 difference (pp) | 95% CI (pp) | Scenarios |",
        "|---|---|---|---:|---:|---:|",
    ])
    for group in ("seen", "unseen"):
        group_result = generalization_bootstrap["comparisons"].get(group, {})
        for comparison in ("A_vs_B", "E_vs_B", "E2_vs_B"):
            result = group_result.get(comparison)
            if not result:
                continue
            for timing in ("oracle", "detector"):
                metric = result[timing]["top3"]
                report.append(
                    f"| {group} | {comparison.replace('_vs_', ' vs ')} | {timing} | "
                    f"{fmt(metric['point_difference_pct'])} | "
                    f"[{fmt(metric['ci95_lower_pct'])}, {fmt(metric['ci95_upper_pct'])}] | "
                    f"{metric['n_scenarios']} |"
                )

    criterion = generalization["preregistered_success_criterion"]
    primary = generalization["primary_result"]
    status = "MET" if generalization["success_criterion_met"] else "NOT MET"
    ci = primary["ci95"]
    report.extend([
        "",
        f"**Preregistered criterion: {status}.** {criterion} The unseen detector-timed "
        f"Method E versus B Top-3 difference was {fmt(primary['point_difference_pct'])} pp "
        f"(95% scenario-bootstrap CI [{fmt(ci[0])}, {fmt(ci[1])}] pp; "
        f"n={primary['n_scenarios']} scenarios). The interval does not exclude zero, so "
        "the criterion was not met. No fault parameters or signatures were changed after "
        "observing results.",
        "",
        "### R5 — Physical impact and CPIS",
        "",
        "Source: `cpis_simulation_report.json`, `cpis_simulation_table.csv`, "
        "`cpis_concealment_control_mapping.csv`, and `cpis_pda_timeseries.csv`. The CPIS "
        "definition retains the four configured factors: pressure impact, flow/storage "
        "impact, service disruption, and infrastructure criticality. The configured weights are "
        + ", ".join(f"{name}={number(value):.2f}" for name, value in default_weights.items())
        + ". CPIS is a prioritization score, not a probability.",
        "",
        f"WNTR PDA replay succeeded for {cpis['simulation']['successful_attack_count']}/"
        f"{cpis['simulation']['attack_count']} attacks using a 15-minute hydraulic step. "
        f"Mechanisms: {replay_summary}. For concealment, "
        f"the explicit assumption is: “{cpis['simulation']['spoofed_value_assumption']}” "
        "The spoofed reading drives the PLC decision; actual tank levels remain physical "
        "simulation state. This is not a field-validated PLC reconstruction.",
        "",
        "A DMA is impacted only if an incident junction-hour has pressure below the "
        f"{fmt(cpis['simulation']['required_pressure_m'], 0)} m required-pressure threshold "
        f"or unmet demand above {cpis['simulation']['unmet_demand_detection_epsilon_m3_s']} "
        "m³/s, and the same condition is absent at that junction-hour in the paired normal "
        "run. Per-DMA affected junctions, affected junction-hours, pressure hours, unmet "
        "demand, and new-versus-baseline status are preserved in the JSON report. Invalid "
        "or missing junction readings fail validation explicitly.",
        "",
        "| Attack | Category | Mechanism | CPIS | Pressure factor | Flow/storage factor | Service factor | Affected-zone fraction | Excess pressure-violation junction-hours | Excess unmet demand (m³) | Impacted DMA IDs (n) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in cpis_rows:
        dma_text = row.get("impacted_dma_zones", "").strip()
        dma_count = len([zone for zone in dma_text.split(";") if zone.strip()])
        report.append(
            f"| {row['attack_id']} | {markdown_escape(row['attack_category'])} | "
            f"{markdown_escape(row['simulation_mechanism'])} | {fmt(row['cpis_score'], 4)} | "
            f"{fmt(row['pressure_impact'], 4)} | {fmt(row['flow_impact'], 4)} | "
            f"{fmt(row['service_disruption'], 4)} | {fmt(read_affected_zone_fraction(row), 4)} | "
            f"{fmt(row['excess_pressure_violation_junction_hours'], 2)} | "
            f"{fmt(row['excess_unmet_demand_volume_m3'], 3)} | "
            f"{dma_text or 'None'} (n={dma_count}) |"
        )

    sensitivity = cpis["weight_sensitivity"]
    unmet_correlation = sensitivity["spearman_cpis_vs_excess_unmet_demand"]
    correlation_text = (
        f"Spearman ρ={fmt(unmet_correlation['spearman_rho'], 3)} "
        f"(n={unmet_correlation['n_attacks']}; "
        f"{unmet_correlation['distinct_service_disruption_values']} distinct values)."
        if unmet_correlation.get("status") == "available"
        else f"Unavailable: {unmet_correlation.get('reason', 'not reported')}."
    )
    report.extend([
        "",
        "Weight sensitivity used "
        f"{sensitivity['sample_count']} {sensitivity['distribution']} draws "
        f"(seed {sensitivity['random_seed']}). There were "
        f"{sensitivity['distinct_cpis_value_count']} distinct reported CPIS values, "
        f"{sensitivity['tied_cpis_value_group_count']} tied groups involving "
        f"{sensitivity['attacks_in_tied_groups']} attacks "
        f"({sensitivity['tied_attack_pair_count']} tied pairs). Kendall tau-b against the "
        f"default ranking had mean {fmt(sensitivity['kendall_tau_vs_default_mean'], 4)}, "
        f"median {fmt(sensitivity['kendall_tau_vs_default_median'], 4)}, and range "
        f"{fmt(sensitivity['kendall_tau_vs_default_min'], 4)}–"
        f"{fmt(sensitivity['kendall_tau_vs_default_max'], 4)}. Ties remain ties at reported "
        "four-decimal precision; no ID-based tie-break was applied. CPIS versus normalized "
        f"excess unmet-demand correlation: {correlation_text} This is descriptive because "
        "service disruption is itself part of CPIS.",
        "",
        "Attack 1 remains at zero CPIS because its paired replay produced no new physical "
        "impact. No non-zero impact is forced. The attack-to-sensor/control/actuator mapping "
        "and aligned normal/incident timeseries are available in the linked CSV artifacts.",
        "",
        "### R6 — Detection-timed recovery",
        "",
        "Source: `recovery_benchmark_report.json`. Recovery began at the saved observed "
        "detection time and compared no action, top-SHAP naive isolation, a random feasible "
        "action, and the optimizer-selected candidate. For concealment cases, post-detection "
        "replay resumes the original PLC rules from the saved spoofed observations after the "
        "detector time; this remains a simulation assumption.",
        "",
        f"{recovery['summary']['evaluated_attack_count']} of "
        f"{recovery['summary']['attack_count']} attacks had a detection-timed evaluation; "
        f"{recovery['summary']['not_detected_attack_count']} were not detected and have no "
        f"post-detection response result. Mean optimizer reduction versus no action was "
        f"{fmt(recovery['summary']['mean_optimizer_unmet_demand_reduction_pct'], 3)}% for "
        f"unmet-demand volume and "
        f"{fmt(recovery['summary']['mean_optimizer_pressure_violation_hours_reduction_pct'], 3)}% "
        "for pressure-violation junction-hours. These values are measured simulated outcomes, "
        "not evidence of operational effectiveness.",
        "",
        "| Attack | Status | Detection delay (h) | Unmet-demand reduction (%) | Pressure-hour reduction (%) |",
        "|---:|---|---:|---:|---:|",
    ])
    for row in recovery["table_r6"]:
        optimizer = row.get("optimizer_best") or {}
        delay = row.get("detection_delay_hours")
        unmet = optimizer.get("unmet_demand_reduction_pct_vs_no_action")
        pressure = optimizer.get("pressure_violation_hours_reduction_pct_vs_no_action")
        report.append(
            f"| {row['attack_id']} | {row['status']} | "
            f"{fmt(delay, 2) if delay is not None else 'N/A'} | "
            f"{fmt(unmet, 3) if unmet is not None else 'N/A'} | "
            f"{fmt(pressure, 3) if pressure is not None else 'N/A'} |"
        )

    fidelity = explanation["fidelity"]
    stability = explanation["stability"]
    agreement = explanation["agreement"]
    report.extend([
        "",
        "### Explanation quality",
        "",
        "Source: `explanation_quality_report.json`, regenerated with the saved five-seed "
        "detector protocol and 50 SHAP permutations. The top-five SHAP restoration-mask "
        f"score drop was {fmt(fidelity['top5_shap_mean_score_drop'], 2)} ± "
        f"{fmt(fidelity['top5_shap_score_drop_std'], 2)} anomaly-score units; the random-five "
        f"drop was {fmt(fidelity['random5_mean_score_drop'], 2)} ± "
        f"{fmt(fidelity['random5_score_drop_std'], 2)} units. Mean SHAP gain over random was "
        f"{fmt(fidelity['shap_gain_over_random'], 2)} units. Cross-seed top-five SHAP "
        f"Jaccard was {fmt(stability['mean_pairwise_jaccard'], 3)} "
        f"({stability['pair_count']} pairs). SHAP/LIME top-five Jaccard was "
        f"{fmt(agreement['mean_jaccard'], 3)}, with mean intersection "
        f"{fmt(agreement['mean_overlap_count'], 2)} of five sensors. Attribution is not "
        "causal proof; score-drop variation is high and the two explanation methods show "
        "limited overlap.",
        "",
        "## Dashboard and integration",
        "",
        "The Streamlit research dashboard reads saved inference and benchmark artifacts. "
        "Its R4–R6 results view presents detector-time rankings before post-hoc scoring; "
        "ground-truth labels are kept in a clearly separated validation expander and are "
        "not used to generate rankings. The interactive what-if demo is an in-memory "
        "presentation simulation, not an incident reconstruction. Missing reports are "
        "shown as unavailable instead of being replaced with hard-coded metrics.",
        "",
        "## Figures and reproduction",
        "",
        "Publication figures are under `results/final_figures/`: R4 localization, paired "
        "seen/unseen bootstrap effects, per-attack CPIS, recovery outcomes, and explanation "
        "quality. Error bars are labeled as seed standard deviations or bootstrap confidence "
        "intervals, as appropriate; they are not interchanged.",
        "",
        "Regenerate the summaries and figures from the repository root:",
        "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe scratch\\generate_stage2_artifacts.py",
        ".\\.venv\\Scripts\\python.exe -m pytest tests\\ -v",
        "```",
        "",
        "The unseen-fault result is conditional on the synthetic scenario family and simulator "
        "assumptions. It does not establish real-world fault generalization, field-ready "
        "deployment, or validated operational recovery.",
        "",
    ])
    return "\n".join(report)


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def generate_r4_figure() -> None:
    report = load_json("fair_localization_report.json")
    method_ids = [key for key in METHODS if key in report["timing"]["oracle"]["methods"]]
    labels = [METHODS[key] for key in method_ids]
    attack_seed_runs = report["timing"]["oracle"]["attack_runs"]
    x = np.arange(len(method_ids))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    for axis, metric, title in zip(axes, ("top1", "top3"), ("Strict Top-1", "Strict Top-3")):
        for offset, timing, color in ((-width / 2, "oracle", "#4778a8"), (width / 2, "detector", "#e1812c")):
            values = [number(report["timing"][timing]["methods"][method][metric]["mean"]) for method in method_ids]
            deviations = [number(report["timing"][timing]["methods"][method][metric]["std"]) for method in method_ids]
            axis.bar(x + offset, values, width, yerr=deviations, capsize=3, label=timing.title(), color=color)
        axis.set_title(title)
        axis.set_ylabel("Localization accuracy (%)")
        axis.set_xticks(x, labels, rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.25)
    axes[1].legend(title="Timing", frameon=False)
    fig.suptitle(f"R4 localization: five-seed mean ± standard deviation ({attack_seed_runs} attack-seed runs)")
    fig.text(0.5, 0.01, "Oracle timing is evaluation-only; detector rankings are generated before attack matching.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    save_figure(fig, "F4_r4_localization")


def generate_generalization_figure() -> None:
    report = load_json("method_e_generalization/bootstrap_report.json")
    comparisons = (("E_vs_B", "E − B", "#4477aa"), ("E2_vs_B", "E2 − B", "#cc6677"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for axis, group in zip(axes, ("seen", "unseen")):
        group_data = report["comparisons"][group]
        scenario_count = group_data["E_vs_B"]["detector"]["top3"]["n_scenarios"]
        y_values = np.arange(4)
        row_index = 0
        for timing in ("oracle", "detector"):
            for comparison, _, color in comparisons:
                result = group_data[comparison][timing]["top3"]
                point = number(result["point_difference_pct"])
                lower = number(result["ci95_lower_pct"])
                upper = number(result["ci95_upper_pct"])
                axis.errorbar(
                    point,
                    y_values[row_index],
                    xerr=[[point - lower], [upper - point]],
                    fmt="o",
                    capsize=3,
                    color=color,
                )
                row_index += 1
        axis.axvline(0, color="black", linewidth=1, linestyle="--")
        axis.set_title(f"{group.title()} scenarios (n={scenario_count})")
        axis.set_xlabel("Paired Top-3 difference (percentage points), 95% CI")
        axis.set_yticks(y_values, ["E−B · oracle", "E2−B · oracle", "E−B · detector", "E2−B · detector"])
        axis.grid(axis="x", alpha=0.25)
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="none", color=color, label=label)
        for _, label, color in comparisons
    ]
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=2)
    fig.suptitle("Independent Method E generalization: paired scenario bootstrap", y=0.99)
    fig.text(0.5, 0.01, "10,000 scenario-level resamples; five seed outcomes averaged within each scenario.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.84))
    save_figure(fig, "F5_method_e_generalization")


def generate_cpis_figure() -> None:
    rows = load_csv("cpis_simulation_table.csv")
    rows = sorted(rows, key=lambda row: int(row["attack_id"]))
    categories = sorted({row["attack_category"] for row in rows})
    colors = {"Actuator Manipulation": "#4477aa", "Sensor Spoofing/Concealment": "#cc6677"}
    fig, axis = plt.subplots(figsize=(11, 5))
    x = np.arange(len(rows))
    scores = [number(row["cpis_score"]) for row in rows]
    bar_colors = [colors.get(row["attack_category"], "#888888") for row in rows]
    bars = axis.bar(x, scores, color=bar_colors)
    for bar, score in zip(bars, scores):
        axis.text(bar.get_x() + bar.get_width() / 2, score + 0.003, f"{score:.3f}", ha="center", va="bottom", fontsize=8)
    axis.set_xticks(x, [row["attack_id"] for row in rows])
    axis.set_xlabel("Attack ID")
    axis.set_ylabel("CPIS (dimensionless prioritization score)")
    axis.set_title(f"R5 physical impact: paired WNTR PDA replays (n={len(rows)} attacks)")
    axis.set_ylim(0, max(scores, default=0.0) * 1.22 + 0.02)
    axis.grid(axis="y", alpha=0.25)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors.get(category, "#888888"), label=category)
        for category in categories
    ]
    axis.legend(handles=handles, frameon=False)
    fig.tight_layout()
    save_figure(fig, "F6_r5_cpis")


def generate_recovery_figure() -> None:
    report = load_json("recovery_benchmark_report.json")
    rows = report["table_r6"]
    included = []
    for row in rows:
        optimizer = row.get("optimizer_best") or {}
        unmet = optimizer.get("unmet_demand_reduction_pct_vs_no_action")
        pressure = optimizer.get("pressure_violation_hours_reduction_pct_vs_no_action")
        if unmet is not None and pressure is not None:
            included.append((row["attack_id"], number(unmet), number(pressure)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for axis, index, title in (
        (axes[0], 1, "Unmet-demand volume reduction"),
        (axes[1], 2, "Pressure-violation junction-hour reduction"),
    ):
        values = [row[index] for row in included]
        labels = [str(row[0]) for row in included]
        colors = ["#228833" if value >= 0 else "#cc3311" for value in values]
        axis.barh(np.arange(len(values)), values, color=colors)
        axis.axvline(0, color="black", linewidth=1)
        axis.set_title(title)
        axis.set_xlabel("Reduction vs no-action baseline (%)")
        axis.set_yticks(np.arange(len(values)), labels)
        axis.grid(axis="x", alpha=0.25)
    not_detected = int(report["summary"]["not_detected_attack_count"])
    outcome_handles = [
        Patch(color="#228833", label="Green: simulated reduction (improvement)"),
        Patch(color="#cc3311", label="Red: simulated increase (worse outcome)"),
    ]
    fig.suptitle(
        f"R6 recovery outcomes: {len(included)} evaluated attacks; {not_detected} not detected",
        y=0.98,
    )
    fig.legend(
        handles=outcome_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=2,
        frameon=True,
    )
    fig.text(0.5, 0.012, "Positive values indicate reduction; negative values indicate worse simulated outcomes.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.10, 1, 0.92))
    save_figure(fig, "F7_r6_recovery")


def generate_explanation_figure() -> None:
    report = load_json("explanation_quality_report.json")
    fidelity = report["fidelity"]
    stability = report["stability"]
    agreement = report["agreement"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    means = [number(fidelity["top5_shap_mean_score_drop"]), number(fidelity["random5_mean_score_drop"])]
    stds = [number(fidelity["top5_shap_score_drop_std"]), number(fidelity["random5_score_drop_std"])]
    axes[0].bar(["SHAP top-5", "Random top-5"], means, yerr=stds, capsize=4, color=["#4477aa", "#999999"])
    axes[0].set_ylabel("Anomaly-score drop (score units)")
    axes[0].set_title("Sensor restoration-mask fidelity")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(
        ["SHAP across seeds", "SHAP vs LIME"],
        [number(stability["mean_pairwise_jaccard"]), number(agreement["mean_jaccard"])],
        color=["#4477aa", "#cc6677"],
    )
    axes[1].set_ylabel("Top-five Jaccard overlap (0–1)")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Explanation stability and agreement")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle(
        f"Interval-conditioned explanation quality on simulated benchmark incidents "
        f"(n={report.get('attack_count', 'N/A')} attack intervals)"
    )
    fig.text(0.5, 0.01, "Error bars show reported standard deviations, not confidence intervals.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    save_figure(fig, "F8_explanation_quality")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    report = build_stage2_report()
    (RESULTS / "STAGE2_RESULTS.md").write_text(report, encoding="utf-8")
    generate_r4_figure()
    generate_generalization_figure()
    generate_cpis_figure()
    generate_recovery_figure()
    generate_explanation_figure()
    print(f"Wrote {RESULTS / 'STAGE2_RESULTS.md'}")
    print(f"Wrote five publication figures under {FIGURES}")


if __name__ == "__main__":
    main()
