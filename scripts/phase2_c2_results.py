"""Run the preregistered Phase II C2 simulate-and-match localization study."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import wntr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detection.dataset_loader import BATADALDatasetLoader  # noqa: E402
from src.detection.rule_check import assert_test_unlocked  # noqa: E402
from src.evaluation.method_e_generalization import (  # noqa: E402
    apply_seeded_demand_variability,
    paired_scenario_bootstrap,
)
from src.root_cause.simulate_match import (  # noqa: E402
    OBSERVATION_BEFORE_HOURS,
    OBSERVATION_AFTER_HOURS,
    simulate_and_rank,
    simulate_no_fault,
)
from src.root_cause.sensitivity_signatures import candidate_asset_labels  # noqa: E402

DATASET03_PATH = ROOT / "data" / "raw" / "BATADAL_dataset03.csv"
DATASET04_PATH = ROOT / "data" / "raw" / "BATADAL_dataset04.csv"
CTOWN_PATH = ROOT / "data" / "raw" / "CTOWN.INP"
GROUND_TRUTH_PATH = ROOT / "data" / "ground_truth_attacks.csv"
SYNTHETIC_TRUTH_PATH = ROOT / "results" / "method_e_generalization" / "synthetic_attack_ground_truth.csv"
SYNTHETIC_RECORDS_PATH = ROOT / "results" / "method_e_generalization" / "localization_records.json"
SYNTHETIC_SCENARIO_DIR = ROOT / "results" / "method_e_generalization" / "scenarios"
OUTPUT_DIR = ROOT / "results" / "phase2" / "C2"
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261206
SYNTHETIC_DEMAND_SEED = 20261205


def _load_sensor_frame(path: Path, sensors: list[str]) -> pd.DataFrame:
    assert_test_unlocked(path)
    loader = BATADALDatasetLoader(sensor_cols=sensors)
    frame, loaded_sensors, _ = loader.load_csv(path)
    if loaded_sensors != sensors:
        raise ValueError(f"Sensor order differs in {path}.")
    frame = frame[["DATETIME", *sensors]].copy()
    frame[sensors] = frame[sensors].astype(float)
    return frame


def _load_synthetic_frame(path: Path, sensors: list[str]) -> pd.DataFrame:
    assert_test_unlocked(path)
    frame = pd.read_csv(path)
    frame.columns = frame.columns.astype(str).str.strip()
    frame["DATETIME"] = pd.to_datetime(frame["DATETIME"], format="%d/%m/%y %H")
    missing = sorted(set(sensors) - set(frame.columns))
    if missing:
        raise ValueError(f"Synthetic observation is missing sensors: {missing}.")
    frame[sensors] = frame[sensors].astype(float)
    return frame[["DATETIME", *sensors]]


def _simulation_network(*, seeded_demand: bool) -> Any:
    network = wntr.network.WaterNetworkModel(str(CTOWN_PATH))
    if seeded_demand:
        apply_seeded_demand_variability(network, seed=SYNTHETIC_DEMAND_SEED)
    return network


def _target_asset(row: pd.Series) -> str:
    if "asset_id" in row and pd.notna(row["asset_id"]):
        return str(row["asset_id"])
    return f"{row['component_type']} {row['target_component']}"


def _window_start(frame: pd.DataFrame, attack_start: pd.Timestamp) -> int:
    matches = np.flatnonzero(frame["DATETIME"].to_numpy() == np.datetime64(attack_start))
    if len(matches) != 1:
        raise ValueError(f"Expected one observation at attack start {attack_start}, found {len(matches)}.")
    return int(matches[0])


def _output_preflight() -> None:
    intended = [
        OUTPUT_DIR / "README.md",
        OUTPUT_DIR / "summary.json",
        OUTPUT_DIR / "per_scenario.csv",
        OUTPUT_DIR / "candidate_rankings.csv",
        OUTPUT_DIR / "simulation_failures.csv",
    ]
    existing = [path for path in intended if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing C2 artifacts: "
            + ", ".join(str(path) for path in existing)
        )


def _evaluate_case(
    *,
    dataset: str,
    scenario_id: str,
    target: str,
    frame: pd.DataFrame,
    start_position: int,
    pattern_start_hour: int,
    sigma: np.ndarray,
    sensors: list[str],
    seeded_demand: bool,
    timing: str,
    seed: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, str]]]:
    started = time.perf_counter()
    result = simulate_and_rank(
        _simulation_network(seeded_demand=seeded_demand),
        frame,
        sensors,
        sigma,
        window_start_position=start_position,
        pattern_start_hour=pattern_start_hour,
    )
    ranking = result["ranking"]
    target_ranks = [
        index + 1 for index, row in enumerate(ranking) if row["asset"] == target
    ]
    if len(target_ranks) != 1:
        raise ValueError(f"Ground-truth asset {target!r} is not a unique candidate.")
    target_rank = target_ranks[0]
    target_score = ranking[target_rank - 1]["score"]
    no_fault_score = result["no_fault_score"]
    case = {
        "dataset": dataset,
        "scenario_id": scenario_id,
        "seed": seed,
        "timing": timing,
        "target_asset": target,
        "window_start": str(frame.iloc[start_position]["DATETIME"]),
        "window_end": str(frame.iloc[start_position + 18]["DATETIME"]),
        "no_fault_normalized_rmse": no_fault_score,
        "target_normalized_rmse": target_score,
        "target_improvement_vs_no_fault": (
            no_fault_score - target_score
            if no_fault_score is not None and target_score is not None
            else None
        ),
        "target_rank": target_rank,
        "strict_top1": target_rank == 1,
        "strict_top3": target_rank <= 3,
        "simulation_count": result["simulation_count"],
        "failed_simulations": len(result["failures"]),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    candidates = [
        {
            "dataset": dataset,
            "scenario_id": scenario_id,
            "seed": seed,
            "timing": timing,
            "target_asset": target,
            "rank": index + 1,
            "candidate_asset": row["asset"],
            "score": row["score"],
            "no_fault_score": result["no_fault_score"],
            "improvement_vs_no_fault": (
                result["no_fault_score"] - row["score"]
                if result["no_fault_score"] is not None and row["score"] is not None
                else None
            ),
            "improvement_pct_vs_no_fault": (
                100.0 * (result["no_fault_score"] - row["score"]) / result["no_fault_score"]
                if result["no_fault_score"] is not None
                and row["score"] is not None
                and result["no_fault_score"] > 0.0
                else None
            ),
            "is_target": row["asset"] == target,
            "strict_top3": row["asset"] == target and index < 3,
            "mode_scores_json": json.dumps(row["mode_scores"], sort_keys=True),
        }
        for index, row in enumerate(ranking)
    ]
    failures = [
        {"dataset": dataset, "scenario_id": scenario_id, **failure}
        for failure in result["failures"]
    ]
    return case, candidates, failures


def _bootstrap_comparison(
    synthetic_cases: list[dict[str, Any]],
    records: list[dict[str, Any]],
    timing: str,
) -> dict[str, Any]:
    cases_by_id = {
        (
            row["scenario_id"],
            row["seed"] if timing == "detector" else None,
        ): row
        for row in synthetic_cases
        if row["timing"] == timing
    }
    paired = []
    for record in records:
        scenario_id = record.get("scenario_id")
        case = cases_by_id.get((
            scenario_id,
            record["seed"] if timing == "detector" else None,
        ))
        if (
            record.get("family_variant") != "unseen"
            or record.get("timing") != timing
            or case is None
        ):
            continue
        paired.append({
            "scenario_id": scenario_id,
            "seed": record["seed"],
            "timing": timing,
            "G_simulate_match_top3": bool(case["strict_top3"]),
            "B_shap_direct_no_graph_top3": bool(
                record["B_shap_direct_no_graph_top3"]
            ),
        })
    if not paired:
        raise ValueError("No paired oracle-timing Method B records were found.")
    return paired_scenario_bootstrap(
        paired,
        "G_simulate_match",
        "B_shap_direct_no_graph",
        metric="top3",
        timing=timing,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )


def _write_report(
    *,
    summary: dict[str, Any],
    cases: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    failures: list[dict[str, str]],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cases).to_csv(OUTPUT_DIR / "per_scenario.csv", index=False)
    pd.DataFrame(candidates).to_csv(OUTPUT_DIR / "candidate_rankings.csv", index=False)
    pd.DataFrame(
        failures,
        columns=("dataset", "scenario_id", "candidate", "mode", "error"),
    ).to_csv(OUTPUT_DIR / "simulation_failures.csv", index=False)
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n",
        encoding="utf-8",
    )
    dataset04_success = sum(
        bool(row["strict_top3"]) for row in cases if row["dataset"] == "Dataset04"
    )
    synthetic_success = sum(
        bool(row["strict_top3"]) for row in cases if row["dataset"] == "Synthetic unseen"
    )
    readme = f"""# C2 — Simulate-and-match localization

## Protocol

Command: `.\\.venv\\Scripts\\python.exe scripts\\phase2_c2_results.py`

Commit at run: `{summary["commit"]}`  
Run date: {summary["run_date"]}  
Normal-period no-fault normalized RMSE: {summary["normal_period"]["normalized_rmse"]:.4f} over {summary["normal_period"]["scored_sensor_count"]} sensors.  
One full Dataset04 candidate set: {summary["cost_check"]["dataset04_first_alert_seconds"]:.3f} seconds.  
One full synthetic candidate set: {summary["cost_check"]["synthetic_first_alert_seconds"]:.3f} seconds; observed 73-scenario oracle total {summary["cost_check"]["measured_total_seconds_for_73_oracle_scenarios"]:.3f} seconds ({summary["cost_check"]["measured_total_seconds_for_73_oracle_scenarios"] / 60:.2f} minutes; {summary["cost_check"]["mean_seconds_per_oracle_scenario"]:.3f} seconds/scenario). The first-case estimate was {summary["cost_check"]["estimated_minutes_for_73_synthetic_alerts"]:.2f} minutes.  
Dataset04 strict Top-3: {dataset04_success}/{summary["dataset04"]["scenario_count"]}.  
Synthetic unseen strict Top-3: {synthetic_success}/{summary["synthetic_unseen"]["scenario_count"]}.  
Synthetic unseen paired-bootstrap difference (G minus B): {summary["synthetic_unseen"]["paired_bootstrap"]["point_difference_pct"]:.2f} percentage points; 95% CI [{summary["synthetic_unseen"]["paired_bootstrap"]["ci95_lower_pct"]:.2f}, {summary["synthetic_unseen"]["paired_bootstrap"]["ci95_upper_pct"]:.2f}].
Preregistered success criterion met: {summary["synthetic_unseen"]["success_criterion_met"]}.  
Target fit improved over no-fault (positive no-fault minus target RMSE): Dataset04 {summary["target_fit_improvement"]["Dataset04"]["improved_scenarios"]}/{summary["target_fit_improvement"]["Dataset04"]["scenario_count"]}, mean/median RMSE improvement {summary["target_fit_improvement"]["Dataset04"]["mean_normalized_rmse_improvement"]:.4f}/{summary["target_fit_improvement"]["Dataset04"]["median_normalized_rmse_improvement"]:.4f}; synthetic unseen {summary["target_fit_improvement"]["Synthetic unseen"]["improved_scenarios"]}/{summary["target_fit_improvement"]["Synthetic unseen"]["scenario_count"]}, mean/median {summary["target_fit_improvement"]["Synthetic unseen"]["mean_normalized_rmse_improvement"]:.4f}/{summary["target_fit_improvement"]["Synthetic unseen"]["median_normalized_rmse_improvement"]:.4f}.  
Earlier pilot mean/median (0.6772/0.6817) could not be reconciled to this single-window no-fault score because its underlying rows and calculation were unavailable; do not treat them as directly comparable.  

## Method

For each alert, the observation spans 6 hours before and 12 hours after alert time, inclusive. The network is initialized from observed tank levels at the start of that window. The no-fault candidate and two fixed modes for each of the 22 assets are simulated with WNTR/EPANET. Tank threshold modes shift applicable rule thresholds by 1.0 m, clipped to tank bounds; tanks without a matching rule use the declared initial-level fallback. Each tank also has a sensor-concealment mode, scored using the no-fault simulation with that tank-level channel excluded.

Candidate scores are the mean per-sensor RMSE divided by the Dataset03 standard deviation; channels with zero/non-finite standard deviation are excluded and listed in `summary.json`. The asset rank is determined by its minimum valid mode score. Failed or invalid simulations are retained in `simulation_failures.csv`; they are not silently dropped. No test-set file is loaded.

The primary comparison is strict Top-3 on all successful synthetic unseen scenarios at oracle timing. Method B outcomes come from the saved five-seed localization records. The paired bootstrap resamples scenario IDs after seed outcomes are averaged within each scenario. Dataset04 results are reported separately. The GNN detector coverage and reference ranking rates are included in `summary.json`.

Per-scenario and per-candidate details are in `per_scenario.csv` and `candidate_rankings.csv`.
"""
    (OUTPUT_DIR / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    _output_preflight()
    for path in (DATASET03_PATH, DATASET04_PATH, CTOWN_PATH, GROUND_TRUTH_PATH,
                 SYNTHETIC_TRUTH_PATH, SYNTHETIC_RECORDS_PATH):
        assert_test_unlocked(path)

    seed_loader = BATADALDatasetLoader()
    dataset03, sensors, _ = seed_loader.load_csv(DATASET03_PATH)
    dataset03[sensors] = dataset03[sensors].astype(float)
    sigma = dataset03[sensors].std(ddof=0).to_numpy(dtype=float)
    zero_scale_sensors = [
        sensor for sensor, value in zip(sensors, sigma) if not np.isfinite(value) or value <= 0
    ]
    if len(sensors) != 43:
        raise ValueError(f"Expected 43 BATADAL sensors, found {len(sensors)}.")

    dataset04 = _load_sensor_frame(DATASET04_PATH, sensors)
    if len(dataset04) < 19:
        raise ValueError("Dataset04 is too short for the normal-period feasibility check.")
    normal = simulate_no_fault(
        _simulation_network(seeded_demand=False),
        dataset04,
        sensors,
        sigma,
        window_start_position=0,
        pattern_start_hour=0,
    )
    print(json.dumps({
        "normal_period": {
            "start": str(dataset04.iloc[0]["DATETIME"]),
            "end": str(dataset04.iloc[18]["DATETIME"]),
            "normalized_rmse": normal["score"],
            "scored_sensor_count": int(np.count_nonzero(np.isfinite(sigma) & (sigma > 0))),
            "zero_scale_sensors": zero_scale_sensors,
        },
    }, indent=2), flush=True)

    cases: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    dataset04_truth = pd.read_csv(GROUND_TRUTH_PATH)
    dataset04_truth = dataset04_truth[dataset04_truth["dataset"] == "Dataset04"]
    if len(dataset04_truth) != 7:
        raise ValueError(f"Expected seven Dataset04 attacks, found {len(dataset04_truth)}.")
    first_alert_seconds = None
    first_alert_simulations = None

    for attack in dataset04_truth.itertuples(index=False):
        attack_start = pd.Timestamp(attack.start_time)
        start_position = _window_start(dataset04, attack_start)
        case, rows, case_failures = _evaluate_case(
            dataset="Dataset04",
            scenario_id=f"attack-{attack.attack_id}",
            target=f"{attack.component_type} {attack.target_component}",
            frame=dataset04,
            start_position=start_position,
            pattern_start_hour=start_position,
            sigma=sigma,
            sensors=sensors,
            seeded_demand=False,
            timing="oracle",
        )
        cases.append(case)
        candidates.extend(rows)
        failures.extend(case_failures)
        if first_alert_seconds is None:
            first_alert_seconds = case["elapsed_seconds"]
            first_alert_simulations = case["simulation_count"]
            print(json.dumps({
                "cost_check": {
                    "scenario_id": case["scenario_id"],
                    "seconds": first_alert_seconds,
                    "simulations": first_alert_simulations,
                    "estimated_synthetic_minutes": round(
                        first_alert_seconds * 73 / 60, 2
                    ),
                },
            }), flush=True)

    synthetic_truth = pd.read_csv(SYNTHETIC_TRUTH_PATH)
    synthetic_truth = synthetic_truth[
        (synthetic_truth["family_variant"] == "unseen")
        & synthetic_truth["simulation_success"].astype(bool)
    ].copy()
    if len(synthetic_truth) != 73:
        raise ValueError(
            f"Expected 73 successful synthetic unseen scenarios, found {len(synthetic_truth)}."
        )
    for scenario in synthetic_truth.itertuples(index=False):
        frame = _load_synthetic_frame(
            SYNTHETIC_SCENARIO_DIR / f"{scenario.scenario_id}.csv",
            sensors,
        )
        start_position = int(scenario.start_hour)
        case, rows, case_failures = _evaluate_case(
            dataset="Synthetic unseen",
            scenario_id=str(scenario.scenario_id),
            target=str(scenario.asset_id),
            frame=frame,
            start_position=start_position,
            pattern_start_hour=start_position,
            sigma=sigma,
            sensors=sensors,
            seeded_demand=True,
            timing="oracle",
        )
        cases.append(case)
        candidates.extend(rows)
        failures.extend(case_failures)

    records = json.loads(SYNTHETIC_RECORDS_PATH.read_text(encoding="utf-8"))
    synthetic_oracle_cases = [
        row for row in cases if row["dataset"] == "Synthetic unseen"
    ]
    detector_cases = []
    scenario_frames = {}
    synthetic_index = synthetic_truth.set_index("scenario_id")
    for record in records:
        if record.get("family_variant") != "unseen" or record.get("timing") != "detector":
            continue
        scenario_id = str(record["scenario_id"])
        if record.get("detected") and record.get("evidence_start"):
            scenario = synthetic_index.loc[scenario_id]
            frame = scenario_frames.get(scenario_id)
            if frame is None:
                frame = _load_synthetic_frame(
                    SYNTHETIC_SCENARIO_DIR / f"{scenario_id}.csv",
                    sensors,
                )
                scenario_frames[scenario_id] = frame
            alert_position = _window_start(
                frame,
                pd.Timestamp(record["evidence_start"]),
            )
            start_position = alert_position - OBSERVATION_BEFORE_HOURS
            if start_position < 0:
                raise ValueError(
                    f"Detector alert for {scenario_id} lacks the preregistered "
                    f"{OBSERVATION_BEFORE_HOURS}-hour pre-alert window."
                )
            case, rows, case_failures = _evaluate_case(
                dataset="Synthetic unseen detector",
                scenario_id=scenario_id,
                target=str(scenario["asset_id"]),
                frame=frame,
                start_position=start_position,
                pattern_start_hour=start_position,
                sigma=sigma,
                sensors=sensors,
                seeded_demand=True,
                timing="detector",
                seed=int(record["seed"]),
            )
            detector_cases.append(case)
            candidates.extend(rows)
            failures.extend(case_failures)
        else:
            case = {
                "dataset": "Synthetic unseen detector",
                "scenario_id": scenario_id,
                "seed": int(record["seed"]),
                "timing": "detector",
                "target_asset": str(record["target"]),
                "window_start": None,
                "window_end": None,
                "no_fault_normalized_rmse": None,
                "target_rank": None,
                "strict_top1": False,
                "strict_top3": False,
                "simulation_count": 0,
                "failed_simulations": 0,
                "elapsed_seconds": 0.0,
                "detected": False,
            }
            detector_cases.append(case)
    for case in detector_cases:
        case["detected"] = case["target_rank"] is not None
    cases.extend(detector_cases)

    paired_bootstrap = _bootstrap_comparison(
        synthetic_oracle_cases,
        records,
        timing="oracle",
    )
    detector_bootstrap = _bootstrap_comparison(
        detector_cases,
        records,
        timing="detector",
    )
    method_references = {}
    for method in ("A_raw_residual", "B_shap_direct_no_graph"):
        values = [
            bool(record[f"{method}_top3"])
            for record in records
            if record.get("family_variant") == "unseen"
            and record.get("timing") == "oracle"
        ]
        method_references[method] = {
            "strict_top3_pct": 100.0 * float(np.mean(values)),
            "n_seed_scenario_rows": len(values),
        }
    method_references["G_simulate_match"] = {
        "strict_top3_pct": 100.0
        * sum(bool(row["strict_top3"]) for row in synthetic_oracle_cases)
        / len(synthetic_oracle_cases),
        "n_scenarios": len(synthetic_oracle_cases),
    }
    detector_scenarios = {
        record["scenario_id"]
        for record in records
        if record.get("family_variant") == "unseen"
        and record.get("timing") == "detector"
        and record.get("detected")
    }
    method_references["Current GNN detection coverage"] = {
        "scenarios_detected": len(detector_scenarios),
        "scenario_count": 73,
        "coverage_pct": 100.0 * len(detector_scenarios) / 73,
    }
    method_references["Random strict Top-3"] = {
        "strict_top3_pct": 100.0 * 3 / len(candidate_asset_labels(
            wntr.network.WaterNetworkModel(str(CTOWN_PATH))
        )),
        "assumption": "uniform random ranking among 22 candidate assets",
    }
    target_fit_improvement = {}
    for dataset_name in ("Dataset04", "Synthetic unseen"):
        improvements = [
            float(row["target_improvement_vs_no_fault"])
            for row in cases
            if row["dataset"] == dataset_name
            and row["timing"] == "oracle"
            and row["target_improvement_vs_no_fault"] is not None
        ]
        target_fit_improvement[dataset_name] = {
            "scenario_count": len(improvements),
            "improved_scenarios": sum(value > 0.0 for value in improvements),
            "mean_normalized_rmse_improvement": float(np.mean(improvements)),
            "median_normalized_rmse_improvement": float(np.median(improvements)),
            "definition": "no-fault normalized RMSE minus target-asset normalized RMSE; positive is better target fit",
        }
    summary = {
        "experiment": "Phase II C2 WNTR simulate-and-match localization",
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "run_date": date.today().isoformat(),
        "protocol": {
            "observation_before_hours": OBSERVATION_BEFORE_HOURS,
            "observation_after_hours": OBSERVATION_AFTER_HOURS,
            "window_rows_inclusive": OBSERVATION_BEFORE_HOURS + OBSERVATION_AFTER_HOURS + 1,
            "asset_count": len(candidate_asset_labels(wntr.network.WaterNetworkModel(str(CTOWN_PATH)))),
            "modes_per_asset": 2,
            "tank_threshold_shift_m": 1.0,
            "score": "mean over sensors of RMSE(simulated, observed) / Dataset03 standard deviation",
            "zero_scale_sensors_excluded": zero_scale_sensors,
        },
        "normal_period": {
            "dataset": "Dataset04",
            "start": str(dataset04.iloc[0]["DATETIME"]),
            "end": str(dataset04.iloc[18]["DATETIME"]),
            "normalized_rmse": normal["score"],
            "scored_sensor_count": int(np.count_nonzero(np.isfinite(sigma) & (sigma > 0))),
        },
        "normal_period_comparison": {
            "prior_pilot_reported_mean": 0.6772,
            "prior_pilot_reported_median": 0.6817,
            "status": "unresolved",
            "note": "The prior pilot rows and calculation were unavailable; its mean/median are not directly comparable to this single-window no-fault score.",
        },
        "cost_check": {
            "dataset04_first_alert_seconds": first_alert_seconds,
            "dataset04_first_alert_simulations": first_alert_simulations,
            "synthetic_first_alert_seconds": synthetic_oracle_cases[0]["elapsed_seconds"],
            "synthetic_first_alert_simulations": synthetic_oracle_cases[0]["simulation_count"],
            "measured_total_seconds_for_73_oracle_scenarios": round(
                sum(float(row["elapsed_seconds"]) for row in synthetic_oracle_cases), 3
            ),
            "mean_seconds_per_oracle_scenario": round(
                float(np.mean([row["elapsed_seconds"] for row in synthetic_oracle_cases])),
                3,
            ),
            "estimated_minutes_for_73_synthetic_alerts": round(
                float(synthetic_oracle_cases[0]["elapsed_seconds"]) * 73 / 60, 2
            ),
        },
        "target_fit_improvement": target_fit_improvement,
        "dataset04": {
            "scenario_count": 7,
            "strict_top1": sum(bool(row["strict_top1"]) for row in cases if row["dataset"] == "Dataset04"),
            "strict_top3": sum(bool(row["strict_top3"]) for row in cases if row["dataset"] == "Dataset04"),
            "failed_simulations": sum(row["failed_simulations"] for row in cases if row["dataset"] == "Dataset04"),
        },
        "synthetic_unseen": {
            "scenario_count": len(synthetic_oracle_cases),
            "strict_top1": sum(bool(row["strict_top1"]) for row in synthetic_oracle_cases),
            "strict_top3": sum(bool(row["strict_top3"]) for row in synthetic_oracle_cases),
            "failed_simulations": sum(row["failed_simulations"] for row in synthetic_oracle_cases),
            "paired_bootstrap": paired_bootstrap,
            "success_criterion": (
                "Strict Top-3 improves over Method B with paired scenario-bootstrap "
                "95% CI lower bound greater than zero."
            ),
            "success_criterion_met": paired_bootstrap["ci95_lower_pct"] > 0.0,
            "reference_rankings": method_references,
            "gnn_detector_coverage": {
                "scenario_count": len(detector_scenarios),
                "of": 73,
                "percent": 100.0 * len(detector_scenarios) / 73,
            },
            "random_guess_strict_top3_pct": 100.0 * 3 / len(candidate_asset_labels(
                wntr.network.WaterNetworkModel(str(CTOWN_PATH))
            )),
        },
        "simulation_failures": {
            "count": len(failures),
            "reported_in": "simulation_failures.csv",
        },
        "synthetic_unseen_detector": {
            "scenario_seed_pairs": len(detector_cases),
            "detected_scenario_seed_pairs": sum(
                row["detected"] for row in detector_cases
            ),
            "strict_top1": sum(bool(row["strict_top1"]) for row in detector_cases),
            "strict_top3": sum(bool(row["strict_top3"]) for row in detector_cases),
            "paired_bootstrap": detector_bootstrap,
        },
        "test_set_loaded": False,
    }
    _write_report(summary=summary, cases=cases, candidates=candidates, failures=failures)
    print(json.dumps({
        "output_dir": str(OUTPUT_DIR),
        "dataset04_strict_top3": summary["dataset04"]["strict_top3"],
        "synthetic_unseen_strict_top3": summary["synthetic_unseen"]["strict_top3"],
        "paired_bootstrap": paired_bootstrap,
        "simulation_failures": len(failures),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
