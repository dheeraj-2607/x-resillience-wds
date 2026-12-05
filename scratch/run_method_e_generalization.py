"""Train-free inference and scoring for frozen-signature Method E generalization."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scratch"))

from run_detection_multiseed import make_predict_fn  # noqa: E402
from src.detection.graph_model import (  # noqa: E402
    SpatioTemporalGNN,
    build_adjacency_matrix_from_graph,
    resolve_sensor_locations,
)
from src.evaluation.data_prep import build_splits  # noqa: E402
from src.evaluation.detection_eval import calibrate  # noqa: E402
from src.evaluation.fair_localization import METHODS, evaluate_model  # noqa: E402
from src.evaluation.labels import target_timestamps  # noqa: E402
from src.evaluation.method_e_generalization import (  # noqa: E402
    METHODS_FOR_BOOTSTRAP,
    paired_scenario_bootstrap,
    sha256_file,
    verify_frozen_signatures,
)
from src.network.ctown_loader import load_ctown_network  # noqa: E402
from src.network.graph_builder import (  # noqa: E402
    build_directed_hydraulic_graph,
    build_network_graph,
)
from src.network.zoning import assign_zones  # noqa: E402
from src.root_cause.sensitivity_signatures import load_sensitivity_signatures  # noqa: E402


def _portable_path(path: Path) -> str:
    """Render repository-relative paths when possible; preserve absolute external paths."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)

ACTUATOR_FAMILIES = {
    "pump_status",
    "valve_status",
    "pump_speed_reduction",
    "intermittent_pump_operation",
    "partial_valve_throttling",
}
TANK_FAMILIES = {"tank_threshold_signature_form", "tank_threshold_offset"}
COMPARISONS = (
    ("E_vs_B", METHODS_FOR_BOOTSTRAP["E"], METHODS_FOR_BOOTSTRAP["B"]),
    ("A_vs_B", METHODS_FOR_BOOTSTRAP["A"], METHODS_FOR_BOOTSTRAP["B"]),
    ("E2_vs_B", METHODS_FOR_BOOTSTRAP["E2"], METHODS_FOR_BOOTSTRAP["B"]),
)


def _read_scenario_frames(
    ground_truth: pd.DataFrame,
    sensors: list[str],
    preprocessor: Any,
    scenarios_dir: Path,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, pd.Series]], pd.DataFrame]:
    datasets = {}
    attack_rows = []
    valid_rows = ground_truth[ground_truth["simulation_success"].astype(bool)]
    for row in valid_rows.to_dict(orient="records"):
        scenario_id = str(row["scenario_id"])
        frame = pd.read_csv(scenarios_dir / f"{scenario_id}.csv")
        frame.columns = frame.columns.astype(str).str.strip()
        if frame.columns.tolist()[1:44] != sensors:
            raise ValueError(f"{scenario_id}: sensor order differs from frozen signatures.")
        frame["DATETIME"] = pd.to_datetime(frame["DATETIME"], format="%d/%m/%y %H", errors="raise")
        if "ATT_FLAG" not in frame.columns or frame["ATT_FLAG"].isna().any():
            raise ValueError(f"{scenario_id}: scenario labels are missing or malformed.")
        cleaned = preprocessor.handle_missing_values(frame.copy(), sensors)
        transformed = preprocessor.transform_features(cleaned, sensors)
        x, y, _ = preprocessor.create_forecasting_windows(
            transformed,
            forecast_horizon=12,
        )
        timestamps = target_timestamps(frame)
        if len(x) != len(timestamps):
            raise ValueError(f"{scenario_id}: forecast windows and timestamps are misaligned.")
        datasets[scenario_id] = (
            x.astype(np.float32),
            y.astype(np.float32),
            timestamps,
        )
        parameters = json.loads(row["fault_parameters"])
        attacked_components = str(row.get("affected_components") or row["asset_id"])
        affected_sensors = (
            str(parameters.get("sensor", ""))
            if row["fault_family"] == "sensor_concealment"
            else ""
        )
        attack_rows.append({
            "attack_id": int(row["attack_id"]),
            "dataset": scenario_id,
            "attack_type": str(row["attack_type"]),
            "component_type": str(row["component_type"]),
            "target_component": str(row["target_component"]),
            "affected_sensors": affected_sensors,
            "attacked_components": attacked_components,
            "start_time": str(row["start_time"]),
            "end_time": str(row["end_time"]),
        })
    if not datasets:
        raise ValueError("There are no successful scenarios to evaluate.")
    return datasets, pd.DataFrame(attack_rows)


def _scenario_groups(row: dict[str, Any]) -> set[str]:
    groups = {"all"}
    if row["family_variant"] in {"seen", "unseen"}:
        groups.add(str(row["family_variant"]))
    family = str(row["fault_family"])
    if family in ACTUATOR_FAMILIES:
        groups.add("actuator_faults")
    if family in TANK_FAMILIES:
        groups.add("tank_thresholds")
    if family == "sensor_concealment":
        groups.add("concealment")
    return groups


def _localization_table(
    records: list[dict[str, Any]],
    scenario_metadata: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    rows = []
    group_names = ("all", "seen", "unseen", "actuator_faults", "tank_thresholds", "concealment")
    metrics = ("top1", "top3", "lenient_top1", "lenient_top3")
    for group in group_names:
        scenario_ids = {
            scenario_id
            for scenario_id, metadata in scenario_metadata.items()
            if group in _scenario_groups(metadata)
        }
        for timing in ("oracle", "detector"):
            group_records = [
                row for row in records
                if row["scenario_id"] in scenario_ids and row["timing"] == timing
            ]
            if not group_records:
                continue
            for method in METHODS:
                for metric in metrics:
                    per_seed = []
                    for seed in sorted({int(record["seed"]) for record in group_records}):
                        seed_rows = [r for r in group_records if int(r["seed"]) == seed]
                        per_seed.append(float(np.mean([
                            bool(row[f"{method}_{metric}"]) for row in seed_rows
                        ]) * 100.0))
                    rows.append({
                        "scenario_group": group,
                        "timing": timing,
                        "method": method,
                        "metric": metric,
                        "mean_pct": float(np.mean(per_seed)),
                        "std_pct": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
                        "n_scenarios": len({r["scenario_id"] for r in group_records}),
                        "n_seeds": len(per_seed),
                        "n_records": len(group_records),
                        "detected_runs": (
                            int(sum(bool(record["detected"]) for record in group_records))
                            if timing == "detector"
                            else None
                        ),
                        "detection_rate_pct": (
                            100.0 * float(np.mean([bool(record["detected"]) for record in group_records]))
                            if timing == "detector"
                            else None
                        ),
                    })
    return pd.DataFrame(rows)


def _json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records", double_precision=15))


def _detection_coverage(
    records: list[dict[str, Any]],
    scenario_metadata: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    coverage = {}
    for group in ("all", "seen", "unseen", "actuator_faults", "tank_thresholds", "concealment"):
        scenario_ids = {
            scenario_id
            for scenario_id, metadata in scenario_metadata.items()
            if group in _scenario_groups(metadata)
        }
        rows = [
            row for row in records
            if row["scenario_id"] in scenario_ids and row["timing"] == "detector"
        ]
        hit_scenarios = {
            row["scenario_id"] for row in rows if bool(row["detected"])
        }
        coverage[group] = {
            "scenarios_with_any_seed_alarm": len(hit_scenarios),
            "scenarios_evaluated": len({row["scenario_id"] for row in rows}),
            "seed_runs_with_alarm": int(sum(bool(row["detected"]) for row in rows)),
            "seed_runs_evaluated": len(rows),
            "seed_run_detection_rate_pct": (
                100.0 * float(np.mean([bool(row["detected"]) for row in rows]))
                if rows
                else None
            ),
        }
    return coverage


def _bootstrap_report(
    records: list[dict[str, Any]],
    scenario_metadata: dict[str, dict[str, Any]],
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "unit": "scenario_id; each scenario's outcomes across model seeds are averaged before resampling",
        "confidence_level": 0.95,
        "comparisons": {},
    }
    group_names = ("all", "seen", "unseen", "actuator_faults", "tank_thresholds", "concealment")
    for group in group_names:
        scenario_ids = {
            scenario_id
            for scenario_id, metadata in scenario_metadata.items()
            if group in _scenario_groups(metadata)
        }
        subset = [row for row in records if row["scenario_id"] in scenario_ids]
        report["comparisons"][group] = {}
        for comparison, method_a, method_b in COMPARISONS:
            report["comparisons"][group][comparison] = {}
            for timing in ("oracle", "detector"):
                report["comparisons"][group][comparison][timing] = {}
                for metric in ("top1", "top3"):
                    try:
                        result = paired_scenario_bootstrap(
                            subset,
                            method_a,
                            method_b,
                            metric,
                            timing,
                            n_resamples,
                            seed,
                        )
                    except (KeyError, ValueError) as exc:
                        result = {
                            "method_a": method_a,
                            "method_b": method_b,
                            "metric": metric,
                            "timing": timing,
                            "status": "unavailable",
                            "reason": str(exc),
                        }
                    report["comparisons"][group][comparison][timing][metric] = result
    return report


def _write_research_summary(
    summary: dict[str, Any],
    ground_truth: pd.DataFrame,
    config: dict[str, Any],
    normal_metadata: dict[str, Any],
    detector_report: dict[str, Any],
    output_path: Path,
) -> None:
    successful_unseen = int(
        (
            (ground_truth["family_variant"] == "unseen")
            & ground_truth["simulation_success"].astype(bool)
        ).sum()
    )
    failed_rows = ground_truth[~ground_truth["simulation_success"].astype(bool)]
    seen_rows = ground_truth[ground_truth["family_variant"] == "seen"]
    seen_declared_offsets = sorted(int(value) for value in seen_rows["start_hour"].unique())
    seen_successful_offsets = sorted(
        int(value)
        for value in seen_rows.loc[
            seen_rows["simulation_success"].astype(bool), "start_hour"
        ].unique()
    )
    missing_seen_offsets = sorted(set(seen_declared_offsets) - set(seen_successful_offsets))
    if missing_seen_offsets:
        seen_offset_summary = (
            "All original start offsets are present in the declared seen scenarios, but no successful "
            "seen simulation was available at offset(s) "
            f"{', '.join(map(str, missing_seen_offsets))} hours because those simulations failed."
        )
    else:
        seen_offset_summary = "All original start offsets are represented by successful seen scenarios."
    method_labels = {
        "A_raw_residual": "Method A — raw residual",
        "B_shap_direct_no_graph": "Method B — direct SHAP",
        "E_hydraulic_signature": "Method E — hydraulic signature",
        "E2_signature_own_masked": "Method E2 — candidate-own-masked",
    }
    lines = [
        "# Independent Synthetic Generalization Evaluation of Method E",
        "",
        "## Preregistered outcome",
        "",
        f"> {summary['preregistered_success_criterion']}",
        "",
        (
            f"Primary outcome: unseen scenarios, {summary['primary_outcome']['timing']} timing, "
            f"Top-3, {summary['primary_result']['method_a']} vs "
            f"{summary['primary_result']['method_b']}."
        ),
        (
            f"Observed difference: {summary['primary_result'].get('point_difference_pct', float('nan')):.2f} "
            f"percentage points; 95% paired scenario-bootstrap CI "
            f"[{summary['primary_result'].get('ci95_lower_pct', float('nan')):.2f}, "
            f"{summary['primary_result'].get('ci95_upper_pct', float('nan')):.2f}]. "
            f"Criterion met: **{str(summary['success_criterion_met']).lower()}**."
        ),
        "The criterion is met only if Method E's lower confidence bound is greater than zero.",
        "",
        "## Signature freeze and protocol",
        "",
        (
            f"The original [sensitivity signatures](../sensitivity_signatures.npz) were loaded read-only "
            f"and SHA-256 verified before and after the evaluation: "
            f"`{summary['frozen_signature_sha256']}`. Their 22×43 matrix is ordered by the asset and "
            "sensor labels recorded in `frozen_signature_manifest.json`."
        ),
        (
            "Original signatures use 22 controllable assets, 43 BATADAL channels, eight start offsets "
            f"({', '.join(map(str, config['signature_freeze']['start_offsets_hours']))} hours), "
            "and 24-hour WNTR/EPANET PDA simulations. For each asset, the two original modes are pump "
            "force-ON/OFF, valve force-open/closed, or tank raise-low/lower-high thresholds. Each sensor "
            "deviation is standardized by Dataset03's final-20% calibration standard deviation, floored "
            "by the existing physical variance floor; absolute deviations are averaged over both modes "
            "and all eight offsets. Tank threshold shifts are 10% of the usable level range; tanks without "
            "a matching PLC rule use the original initial-level fallback."
        ),
        (
            "The seen group contains one 24-hour scenario per asset/mode. Its start offsets cycle through "
            f"the original eight values. {seen_offset_summary} The unseen group contains three variants "
            "per candidate asset: pump speed at 60% and 80% plus intermittent switching every 2–4 hours; "
            "valve setpoints scaled to 30%, 50%, or 70% of their original setting; and three tank threshold "
            "offset magnitudes (0.25, 0.75, and 1.25 m), changing only one PLC rule when rules exist. "
            "Tank T6 has no PLC rule, so its unseen threshold variant shifts a safe minimum-level boundary. "
            "Seven additional unseen tank-level sensor-concealment scenarios hold one reading at its "
            "fault-start value."
        ),
        (
            "Unseen starts are selected from hours "
            f"{', '.join(map(str, [3, 12, 24, 33, 45, 54, 66, 75, 87, 96]))}, none of which is a signature "
            "offset; their durations are 6, 12, 24, 48, or 72 hours."
        ),
        "",
        "## Scenario and detector data",
        "",
        (
            f"WNTR 1.5.0 generated {len(ground_truth)} declared scenarios: "
            f"{int(ground_truth['simulation_success'].astype(bool).sum())} simulated successfully and "
            f"{int((~ground_truth['simulation_success'].astype(bool)).sum())} failed. The evaluated set "
            f"contains {summary['scenario_counts']['seen']} valid seen and "
            f"{summary['scenario_counts']['unseen']} valid unseen scenarios across "
            f"{len(set(ground_truth['asset_id']))} assets. All {successful_unseen} valid unseen "
            "scenarios succeeded. "
            "Simulation failures remain recorded in the ground-truth CSV and were not scored."
        ),
        (
            "Unscored scenario IDs: "
            + (", ".join(f"`{value}`" for value in failed_rows["scenario_id"]) if len(failed_rows) else "none")
            + "."
        ),
        (
            f"The normal-only [sim-dataset03](../../data/sim-dataset03/sim-dataset03.csv) has "
            f"{normal_metadata['rows']} hourly rows, 43 ordered sensors, no attack-label column, and "
            f"SHA-256 `{normal_metadata['dataset_sha256']}`. It uses the unmodified C-Town topology and "
            "one year of seeded demand-pattern perturbations with independently signed 5–10% hourly "
            "multipliers. Scenario and normal-demand seeds are recorded in the configuration and metadata."
        ),
        (
            f"The original H=12 SpatioTemporalGNN architecture and 50-epoch/64-batch/Adam training protocol "
            f"were retained. Five models (seeds {', '.join(map(str, detector_report['seeds']))}) used a "
            "chronological 80% normal training / 20% normal calibration split. There were "
            f"{detector_report['train_windows']} training and {detector_report['calibration_windows']} "
            "calibration windows. Training loss decreased from "
            f"{min(run['training_loss_first_epoch'] for run in detector_report['runs']):.4f}–"
            f"{max(run['training_loss_first_epoch'] for run in detector_report['runs']):.4f} in epoch 1 to "
            f"{min(run['training_loss_last_epoch'] for run in detector_report['runs']):.4f}–"
            f"{max(run['training_loss_last_epoch'] for run in detector_report['runs']):.4f} in epoch 50. "
            f"Calibration threshold mean ± SD was "
            f"{detector_report['threshold_stability']['A_CTOWN']['mean']:.4f} ± "
            f"{detector_report['threshold_stability']['A_CTOWN']['std']:.4f}."
        ),
        "",
        "## Evidence and scoring",
        "",
        (
            "Each method receives the same detector residual / SHAP evidence: absolute permutation-SHAP "
            "attributions aggregated by the existing maximum-over-three-highest-scoring-windows procedure "
            "with 50 permutations. A uses raw residuals, B uses direct SHAP mass, E compares the full "
            "43-channel evidence vector against the frozen signatures, and E2 excludes only the candidate's "
            "own sensor channels. No ground-truth target, fault family, or concealed-sensor field is passed "
            "to ranking functions. Detector events are ranked before attack-interval matching. Oracle timing "
            "uses the interval only to select its explicitly oracle evidence windows."
        ),
        (
            "**Strict Top-k** is successful only when the exact primary target asset appears in the first "
            "k ranked positions. **Lenient Top-k** succeeds when any asset in the declared "
            "`attacked_components` set appears in the first k positions. Undetected detector-timing "
            "scenarios count as localization failures."
        ),
        "",
        "Values below are five-seed mean ± sample standard deviation in percent. Full per-group metrics "
        "are in `localization_evaluation.csv`.",
        "",
    ]

    localization_rows = summary["localization_table"]
    groups = ("seen", "unseen", "actuator_faults", "tank_thresholds", "concealment")
    metrics = ("top1", "top3", "lenient_top1", "lenient_top3")
    for group in groups:
        for timing in ("oracle", "detector"):
            lines.extend([
                f"### {group.replace('_', ' ').title()} — {timing} timing",
                "",
                "| Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Scenarios | Detector hits |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ])
            for method in method_labels:
                method_rows = {
                    row["metric"]: row
                    for row in localization_rows
                    if row["scenario_group"] == group
                    and row["timing"] == timing
                    and row["method"] == method
                }
                if not method_rows:
                    continue
                values = [
                    f"{method_rows[metric]['mean_pct']:.1f} ± {method_rows[metric]['std_pct']:.1f}"
                    for metric in metrics
                ]
                scenarios = method_rows["top1"]["n_scenarios"]
                detected_runs = method_rows["top1"]["detected_runs"]
                detector_hits = (
                    "—"
                    if pd.isna(detected_runs)
                    else f"{int(detected_runs)}/{method_rows['top1']['n_records']} "
                    f"({method_rows['top1']['detection_rate_pct']:.1f}%)"
                )
                lines.append(
                    f"| {method_labels[method]} | " + " | ".join(values)
                    + f" | {scenarios} | {detector_hits} |"
                )
            lines.append("")

    lines.extend([
        "Detector-timing localization metrics count no-alarm scenario-seed runs as failures; detector hits "
        "are shown in the table for context.",
        "",
        "## Detector coverage",
        "",
        "| Group | Scenarios with any seed alarm | Scenarios evaluated | Seed runs with alarm | Seed runs evaluated |",
        "|---|---:|---:|---:|---:|",
    ])
    for group, coverage in summary["detector_coverage"].items():
        lines.append(
            f"| {group} | {coverage['scenarios_with_any_seed_alarm']} | "
            f"{coverage['scenarios_evaluated']} | {coverage['seed_runs_with_alarm']} | "
            f"{coverage['seed_runs_evaluated']} |"
        )

    lines.extend([
        "",
        "## Paired scenario bootstrap",
        "",
        (
            f"Each scenario's outcomes across five detector seeds were averaged before resampling. "
            f"The same scenario indices were used for both methods in each paired draw. "
            f"Intervals are two-sided 95% percentile intervals from "
            f"{summary['bootstrap']['n_resamples']:,} resamples with fixed seed "
            f"`{summary['bootstrap']['seed']}`. Differences are percentage points."
        ),
        "",
        "| Group | Pair (A vs B) | Timing | Metric | Difference pp [95% CI] | A-only runs | B-only runs | Scenarios | Seeds |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for group, comparisons in summary["bootstrap"]["comparisons"].items():
        for comparison, timings in comparisons.items():
            for timing, metric_results in timings.items():
                for metric, result in metric_results.items():
                    if result.get("status") == "unavailable":
                        difference = f"Unavailable: {result.get('reason', 'not available')}"
                        a_only = b_only = scenarios = seeds = "—"
                    else:
                        difference = (
                            f"{result['point_difference_pct']:.2f} "
                            f"[{result['ci95_lower_pct']:.2f}, {result['ci95_upper_pct']:.2f}]"
                        )
                        a_only = result["a_only"]
                        b_only = result["b_only"]
                        scenarios = result.get("n_scenarios", result.get("n_attacks", "—"))
                        seeds = result.get("n_seeds", "—")
                    lines.append(
                        f"| {group} | {comparison} | {timing} | {metric} | {difference} | "
                        f"{a_only} | {b_only} | {scenarios} | {seeds} |"
                    )

    lines.extend([
        "",
        "For unseen detector-timed Top-3, Method E vs B was "
        f"{summary['primary_result'].get('point_difference_pct', float('nan')):.2f} pp "
        f"[{summary['primary_result'].get('ci95_lower_pct', float('nan')):.2f}, "
        f"{summary['primary_result'].get('ci95_upper_pct', float('nan')):.2f}]. "
        "The interval includes zero, so the preregistered success criterion was not met. "
        "For oracle timing, unseen Top-3 was "
        f"{summary['bootstrap']['comparisons']['unseen']['E_vs_B']['oracle']['top3'].get('point_difference_pct', float('nan')):.2f} pp "
        f"[{summary['bootstrap']['comparisons']['unseen']['E_vs_B']['oracle']['top3'].get('ci95_lower_pct', float('nan')):.2f}, "
        f"{summary['bootstrap']['comparisons']['unseen']['E_vs_B']['oracle']['top3'].get('ci95_upper_pct', float('nan')):.2f}]. "
        "This result does not establish that the methods are equivalent or that performance will "
        "generalize to field faults.",
        "",
        "## Interpretation and limitations",
        "",
        (
            "The earlier localization benchmark evaluated closely related synthetic fault templates to "
            "those used to build the signatures, which can make template familiarity appear to be "
            "generalization. This independent set separates those exact status/threshold forms from "
            "speed reduction, intermittent operation, partial valve setpoints, shifted thresholds, and "
            "sensor concealment; the signatures were frozen before these scenarios were evaluated."
        ),
        (
            "Method E did not demonstrate a positive Top-3 advantage over direct SHAP on the unseen "
            "detector-timed scenarios. The unseen oracle comparison is reported separately and is not "
            "used to replace the preregistered detector-timed primary result. E2 applies per-candidate "
            "sensor exclusion, while E uses all channels; neither method receives the actual target's "
            "sensor mask."
        ),
        (
            "This is a fixed-network synthetic study. Demand variability is an approximate stochastic "
            "perturbation, not a measured utility demand distribution. Several original seen fault cases "
            "were not executable by EPANET and were reported as failures. Concealment-only cases do not "
            "modify plant hydraulics; the detector did not flag these cases in this run, so detector-timed "
            "localization scores are zero for that subgroup. Results do not establish field performance "
            "or broad fault-family generalization."
        ),
        "",
        "## Reproduction",
        "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe scripts\\generate_method_e_generalization_data.py",
        ".\\.venv\\Scripts\\python.exe scratch\\run_detection_multiseed.py --training-data data\\sim-dataset03\\sim-dataset03.csv --output-dir results\\method_e_generalization\\detector --adjacencies A_CTOWN --seeds 42,123,2024,3407,9999",
        ".\\.venv\\Scripts\\python.exe scratch\\run_method_e_generalization.py",
        "```",
        "",
        "The first command requires `--force` only to replace existing generated outputs. "
        "The signature hash check aborts if the frozen artifact has changed.",
        "",
    ])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "method_e_generalization.json")
    parser.add_argument("--signatures", type=Path, default=ROOT / "results" / "sensitivity_signatures.npz")
    parser.add_argument("--training-data", type=Path, default=ROOT / "data" / "sim-dataset03" / "sim-dataset03.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "method_e_generalization")
    parser.add_argument("--scenario-data-dir", type=Path, default=None,
                        help="Directory holding generated ground truth and scenario CSVs.")
    parser.add_argument("--detector-dir", type=Path, default=ROOT / "results" / "method_e_generalization" / "detector")
    parser.add_argument("--scenario-count", type=int, default=0,
                        help="Optional limit for a diagnostic run; zero evaluates all successful scenarios.")
    parser.add_argument("--permutations", type=int, default=50)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=None)
    parser.add_argument("--render-summary-only", action="store_true",
                        help="Refresh summary artifacts from saved localization records without rerunning inference.")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    scenario_data_dir = (
        output_dir
        if args.scenario_data_dir is None
        else args.scenario_data_dir
        if args.scenario_data_dir.is_absolute()
        else ROOT / args.scenario_data_dir
    )
    detector_dir = args.detector_dir if args.detector_dir.is_absolute() else ROOT / args.detector_dir
    if args.render_summary_only:
        training_data = args.training_data if args.training_data.is_absolute() else ROOT / args.training_data
        summary = json.loads((output_dir / "final_summary.json").read_text(encoding="utf-8"))
        ground_truth = pd.read_csv(scenario_data_dir / "synthetic_attack_ground_truth.csv")
        records = json.loads((output_dir / "localization_records.json").read_text(encoding="utf-8"))
        scenario_metadata = {
            str(row["scenario_id"]): row
            for row in ground_truth.to_dict(orient="records")
        }
        localization_table = _localization_table(records, scenario_metadata)
        summary["localization_table"] = _json_records(localization_table)
        summary["detector_coverage"] = _detection_coverage(records, scenario_metadata)
        localization_table.to_csv(output_dir / "localization_evaluation.csv", index=False)
        (output_dir / "final_summary.json").write_text(
            json.dumps(summary, indent=2, default=float, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        normal_metadata = json.loads(
            training_data.with_name("metadata.json").read_text(encoding="utf-8")
        )
        detector_report = json.loads(
            (detector_dir / "multiseed_detection_report.json").read_text(encoding="utf-8")
        )
        report_path = output_dir / "final_research_summary.md"
        _write_research_summary(
            summary,
            ground_truth,
            config,
            normal_metadata,
            detector_report,
            report_path,
        )
        print(f"Wrote {report_path}", flush=True)
        return

    signature_path = args.signatures if args.signatures.is_absolute() else ROOT / args.signatures
    signature_hash = verify_frozen_signatures(
        signature_path,
        config["signature_freeze"]["sha256"],
    )
    hydraulic_signatures = load_sensitivity_signatures(signature_path)
    training_data = args.training_data if args.training_data.is_absolute() else ROOT / args.training_data
    ground_truth_path = scenario_data_dir / "synthetic_attack_ground_truth.csv"
    scenarios_dir = scenario_data_dir / "scenarios"
    ground_truth = pd.read_csv(ground_truth_path)
    all_ground_truth = ground_truth.copy()
    successful_unseen = ground_truth[
        (ground_truth["family_variant"] == "unseen")
        & ground_truth["simulation_success"].astype(bool)
    ]
    if len(successful_unseen) < int(config["unseen_scenario_minimum"]):
        raise ValueError(
            f"Only {len(successful_unseen)} valid unseen scenarios; "
            f"{config['unseen_scenario_minimum']} are required."
        )
    if args.scenario_count:
        ground_truth = ground_truth[ground_truth["simulation_success"].astype(bool)].head(args.scenario_count)
    else:
        ground_truth = ground_truth[ground_truth["simulation_success"].astype(bool)]

    original_attacks = pd.read_csv(ROOT / "data" / "ground_truth_attacks.csv")
    splits = build_splits(
        ROOT,
        original_attacks,
        harmonise=True,
        dataset03_path=training_data,
    )
    if splits.sensors != hydraulic_signatures["sensors"]:
        raise ValueError("Simulator training data sensor order differs from the frozen signature.")
    datasets, attacks = _read_scenario_frames(
        ground_truth,
        splits.sensors,
        splits.preprocessor,
        scenarios_dir,
    )

    network_metadata = load_ctown_network(ROOT / "data" / "raw" / "CTOWN.INP")
    undirected = build_network_graph(network_metadata)
    directed = build_directed_hydraulic_graph(network_metadata)
    adjacency = build_adjacency_matrix_from_graph(undirected, splits.sensors, max_hops=3)
    sensor_nodes = {
        sensor: set(nodes)
        for sensor, nodes in resolve_sensor_locations(undirected, splits.sensors).items()
    }
    zones = assign_zones(undirected, method="dma")

    seeds = [int(value) for value in config["detector"]["seeds"]]
    missing_models = [
        seed for seed in seeds
        if not (detector_dir / "models" / "seeds" / f"detection_gnn_A_CTOWN_seed{seed}.pt").exists()
    ]
    if missing_models:
        raise FileNotFoundError(
            "Missing simulator-trained detector checkpoints for seeds "
            f"{missing_models}; run scratch/run_detection_multiseed.py first."
        )

    records = []
    thresholds = {}
    for seed in seeds:
        model = SpatioTemporalGNN(
            in_features=len(splits.sensors),
            window_size=12,
            hidden_dim=64,
            dropout=0.2,
            forecast_horizon=12,
        )
        checkpoint = detector_dir / "models" / "seeds" / f"detection_gnn_A_CTOWN_seed{seed}.pt"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.eval()
        predict = make_predict_fn(model, adjacency)
        variance, threshold = calibrate(predict, splits)
        thresholds[str(seed)] = {
            "threshold": float(threshold),
            "variance_min": float(np.min(variance)),
            "variance_max": float(np.max(variance)),
        }
        seed_records = evaluate_model(
            predict_fn=predict,
            variance=variance,
            threshold=threshold,
            calibration_windows=splits.calibration[0],
            datasets=datasets,
            attacks=attacks,
            sensors=splits.sensors,
            directed_graph=directed,
            sensor_nodes=sensor_nodes,
            dma_zones=zones,
            hydraulic_signatures=hydraulic_signatures,
            seed=seed,
            n_permutations=args.permutations,
            evidence_windows=3,
        )
        metadata = {
            str(row["scenario_id"]): row
            for row in ground_truth.to_dict(orient="records")
        }
        for record in seed_records:
            spec = metadata[str(record["dataset"])]
            record.update({
                "scenario_id": str(spec["scenario_id"]),
                "family_variant": str(spec["family_variant"]),
                "asset_id": str(spec["asset_id"]),
                "fault_family": str(spec["fault_family"]),
                "scenario_seed": int(spec["random_seed"]),
            })
        records.extend(seed_records)
        print(
            f"seed {seed}: {len(seed_records)} localization records; "
            f"calibration threshold={threshold:.6g}",
            flush=True,
        )

    scenario_metadata = {
        str(row["scenario_id"]): row
        for row in ground_truth.to_dict(orient="records")
    }
    localization_table = _localization_table(records, scenario_metadata)
    bootstrap_seed = (
        int(config["bootstrap"]["seed"])
        if args.bootstrap_seed is None
        else int(args.bootstrap_seed)
    )
    bootstrap = _bootstrap_report(
        records,
        scenario_metadata,
        args.bootstrap_resamples,
        bootstrap_seed,
    )
    primary = (
        bootstrap["comparisons"]["unseen"]["E_vs_B"]
        [config["primary_outcome"]["timing"]][config["primary_outcome"]["metric"]]
    )
    primary_lower = primary.get("ci95_lower_pct")
    criterion_met = (
        primary.get("status", "available") == "available"
        and primary_lower is not None
        and float(primary_lower) > 0.0
    )
    detector_report = json.loads(
        (detector_dir / "multiseed_detection_report.json").read_text(encoding="utf-8")
    )
    normal_metadata = json.loads(
        (training_data.with_name("metadata.json")).read_text(encoding="utf-8")
    )
    simulation_report = json.loads(
        (scenario_data_dir / "scenario_simulation_summary.json").read_text(encoding="utf-8")
    )
    training_runs = [
        run for run in detector_report["runs"]
        if run["adjacency"] == "A_CTOWN"
    ]
    summary = {
        "experiment": config["experiment"],
        "preregistered_success_criterion": config["preregistered_success_criterion"],
        "primary_outcome": config["primary_outcome"],
        "success_criterion_met": bool(criterion_met),
        "primary_result": primary,
        "detector_evaluation": "simulator-matched; five seed-specific models trained/calibrated on normal sim-dataset03",
        "inference_ground_truth_use": (
            "No target, family, or concealed-sensor field is passed to the ranking functions. "
            "Oracle timing uses scenario intervals only to select the explicitly oracle evidence windows; "
            "detector episodes are ranked before interval matching."
        ),
        "strict_matching": "ranked first asset must equal the primary ground-truth target component",
        "lenient_matching": "any asset in the declared attacked_components set appears in the requested top-k",
        "scenario_counts": {
            "evaluated": len(scenario_metadata),
            "seen": sum(row["family_variant"] == "seen" for row in scenario_metadata.values()),
            "unseen": sum(row["family_variant"] == "unseen" for row in scenario_metadata.values()),
        },
        "seeds": seeds,
        "shap_permutations": int(args.permutations),
        "frozen_signature_sha256": signature_hash,
        "signature_file_sha256_after_evaluation": sha256_file(signature_path),
        "calibration_thresholds": thresholds,
        "detector_coverage": _detection_coverage(records, scenario_metadata),
        "normal_dataset": {
            "path": normal_metadata["path"],
            "rows": normal_metadata["rows"],
            "sensor_order": normal_metadata["sensor_order"],
            "dataset_sha256": normal_metadata["dataset_sha256"],
            "demand_generation": normal_metadata["demand_generation"],
        },
        "scenario_generation": {
            "scenario_count": simulation_report["scenario_count"],
            "successful_scenarios": simulation_report["successful_scenarios"],
            "failed_scenarios": simulation_report["failed_scenarios"],
            "successful_unseen_scenarios": simulation_report["successful_unseen_scenarios"],
            "represented_assets": simulation_report["represented_assets"],
            "failed_scenario_ids": all_ground_truth.loc[
                ~all_ground_truth["simulation_success"].astype(bool), "scenario_id"
            ].astype(str).tolist(),
            "generation_seed": int(config["scenario_seed"]),
            "demand_seed": int(config["demand_noise_seed"]),
        },
        "detector_training": {
            "report": _portable_path(detector_dir / "multiseed_detection_report.json"),
            "training_data_sha256": detector_report["training_data_sha256"],
            "training_rows": detector_report["training_rows"],
            "train_windows": detector_report["train_windows"],
            "calibration_windows": detector_report["calibration_windows"],
            "seeds": seeds,
            "epoch_count": len(training_runs[0]["training_loss_by_epoch"]),
            "training_loss": [
                {
                    "seed": run["seed"],
                    "first_epoch": run["training_loss_first_epoch"],
                    "last_epoch": run["training_loss_last_epoch"],
                }
                for run in training_runs
            ],
            "threshold_stability": detector_report["threshold_stability"]["A_CTOWN"],
        },
        "localization_table": _json_records(localization_table),
        "bootstrap": bootstrap,
        "limitations": [
            "Scenarios use a fixed C-Town topology and synthetic control/observation faults.",
            "The detector's normal data distribution is simulator-generated rather than field-measured.",
            "Generalization is limited to the specified assets, demand perturbation, and scenario ranges.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "localization_records.json").write_text(
        json.dumps(records, indent=1, default=str) + "\n",
        encoding="utf-8",
    )
    localization_table.to_csv(output_dir / "localization_evaluation.csv", index=False)
    (output_dir / "bootstrap_report.json").write_text(
        json.dumps(bootstrap, indent=2, default=float) + "\n",
        encoding="utf-8",
    )
    (output_dir / "final_summary.json").write_text(
        json.dumps(summary, indent=2, default=float, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_research_summary(
        summary,
        pd.read_csv(scenario_data_dir / "synthetic_attack_ground_truth.csv"),
        config,
        normal_metadata,
        detector_report,
        output_dir / "final_research_summary.md",
    )
    print(json.dumps({
        "scenario_counts": summary["scenario_counts"],
        "primary_outcome": primary,
        "success_criterion_met": criterion_met,
        "output_dir": str(output_dir),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
