"""Apply the preregistered A2 rule to saved CPIS per-zone results."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.impact.cpis import (
    CPIS_FACTOR_NAMES,
    DEFAULT_IMPACT_CONFIG,
    _weight_sensitivity,
    calculate_cpis,
    read_affected_zone_fraction,
    zone_is_affected,
)


INPUT_REPORT = ROOT / "results" / "cpis_simulation_report.json"
OUTPUT_DIR = ROOT / "results" / "phase2" / "A2"


def _legacy_weights(weights: dict[str, Any]) -> dict[str, float]:
    return {
        "pressure_impact": float(weights.get("pressure_impact", 0.30)),
        "flow_impact": float(weights.get("flow_impact", 0.30)),
        "service_disruption": float(weights.get("service_disruption", 0.25)),
        "affected_zone_fraction": float(
            read_affected_zone_fraction(weights)
            if read_affected_zone_fraction(weights) is not None
            else 0.15
        ),
    }


def _assign_ranks(rows: list[dict[str, Any]], score_key: str, rank_key: str) -> None:
    ranked = [
        row for row in rows
        if row.get("simulation_status") == "simulated" and row.get(score_key) is not None
    ]
    ranked.sort(key=lambda row: float(row[score_key]), reverse=True)
    previous_score: float | None = None
    current_rank = 0
    for position, row in enumerate(ranked, start=1):
        score = float(row[score_key])
        if previous_score is None or score != previous_score:
            current_rank = position
        row[rank_key] = current_rank
        previous_score = score


def transform_report(
    source_report: dict[str, Any],
    impact_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-score saved attack rows without reading raw test data or rerunning WNTR."""
    report = copy.deepcopy(source_report)
    rows = report.get("table_r5")
    if not isinstance(rows, list):
        raise ValueError("Saved CPIS report must contain a table_r5 list.")

    source_weights = _legacy_weights(report.get("default_weights", {}))
    config = dict(impact_config or {})
    config["weights"] = source_weights
    config.setdefault("severity_thresholds", DEFAULT_IMPACT_CONFIG["severity_thresholds"])
    min_pressure_hours = float(config.get("min_zone_pressure_violation_junction_hours", 1.0))
    min_unmet_demand_m3 = float(config.get("min_zone_unmet_demand_m3", 1.0))

    zone_counts: set[int] = set()
    for row in rows:
        mechanism = row.get("simulation_mechanism")
        is_not_simulated = (
            row.get("simulation_status") == "not_simulated"
            or mechanism == "original_controls_no_observed_actuator_status"
        )
        if is_not_simulated:
            row["simulation_status"] = "not_simulated"
            row["simulation_success"] = False
            row["simulation_failure_stage"] = None
            row["simulation_failure_reason"] = (
                "No observed actuator-status readings were available, so no attack "
                "was applied to the original controls."
            )
            row["impact_factors"] = None
            row["impacted_dma_zones"] = []
            row["cpis_score_before_rule"] = None
            row["cpis_score_after_rule"] = None
            row["rank_before_rule"] = None
            row["rank_after_rule"] = None
            row["cpis_score"] = None
            row["cpis_severity"] = "not simulated"
            for factor_name in CPIS_FACTOR_NAMES:
                row.pop(f"cpis_{factor_name}", None)
            row.pop("cpis_infrastructure_criticality", None)
            continue

        if not row.get("simulation_success"):
            row["simulation_status"] = "failed"
            row["cpis_score_before_rule"] = None
            row["cpis_score_after_rule"] = None
            row["rank_before_rule"] = None
            row["rank_after_rule"] = None
            continue

        row["simulation_status"] = "simulated"
        previous_score = row.get("cpis_score")
        row["cpis_score_before_rule"] = (
            float(previous_score) if previous_score is not None else None
        )
        row["rank_before_rule"] = None
        dma_impacts = row.get("dma_impacts")
        if not isinstance(dma_impacts, dict) or not dma_impacts:
            raise ValueError(
                f"Successful attack {row.get('attack_id')} is missing saved per-zone impact values."
            )
        zone_counts.add(len(dma_impacts))
        old_impacted_zones = row.get("impacted_dma_zones") or []
        row["impacted_dma_zones_before_rule"] = list(old_impacted_zones)

        factors = row.get("impact_factors")
        if not isinstance(factors, dict):
            raise ValueError(
                f"Successful attack {row.get('attack_id')} is missing saved impact factors."
            )
        old_zone_fraction = read_affected_zone_fraction(factors)
        if old_zone_fraction is None:
            raise ValueError(
                f"Successful attack {row.get('attack_id')} is missing its saved zone factor."
            )
        row["affected_zone_fraction_before_rule"] = float(old_zone_fraction)

        impacted_zones = []
        for zone_id, impact in dma_impacts.items():
            if not isinstance(impact, dict):
                raise ValueError(
                    f"Invalid saved zone impact for attack {row.get('attack_id')}, zone {zone_id}."
                )
            is_affected = zone_is_affected(
                float(impact["new_pressure_violation_hours"]),
                float(impact["new_unmet_demand_m3"]),
                min_pressure_hours,
                min_unmet_demand_m3,
            )
            impact["impacted_before_rule"] = bool(impact.get("impacted", False))
            impact["impacted"] = is_affected
            if is_affected:
                impacted_zones.append(int(zone_id))
        impacted_zones.sort()
        new_factors = {
            "pressure_impact": float(factors["pressure_impact"]),
            "flow_impact": float(factors["flow_impact"]),
            "service_disruption": float(factors["service_disruption"]),
            "affected_zone_fraction": len(impacted_zones) / len(dma_impacts),
        }
        row["impact_factors"] = new_factors
        row["impacted_dma_zones_before_rule"] = list(old_impacted_zones)
        row["impacted_dma_zones"] = impacted_zones
        row.update(calculate_cpis(new_factors, config))
        row.pop("cpis_infrastructure_criticality", None)
        row["cpis_score_after_rule"] = row["cpis_score"]

    if len(zone_counts) > 1:
        raise ValueError(f"Saved attacks have inconsistent DMA counts: {sorted(zone_counts)}.")

    _assign_ranks(rows, "cpis_score_before_rule", "rank_before_rule")
    _assign_ranks(rows, "cpis_score_after_rule", "rank_after_rule")
    report["default_weights"] = source_weights
    report["weight_sensitivity"] = _weight_sensitivity(
        rows,
        source_weights,
        int(report.get("weight_sensitivity", {}).get("sample_count", 1000)),
        int(report.get("weight_sensitivity", {}).get("random_seed", 42)),
    )
    simulation = report.setdefault("simulation", {})
    simulation["successful_attack_count"] = sum(
        row.get("simulation_status") == "simulated" for row in rows
    )
    simulation["failed_attack_count"] = sum(
        row.get("simulation_status") == "failed" for row in rows
    )
    simulation["not_simulated_attack_count"] = sum(
        row.get("simulation_status") == "not_simulated" for row in rows
    )
    simulation["min_zone_pressure_violation_junction_hours"] = min_pressure_hours
    simulation["min_zone_unmet_demand_m3"] = min_unmet_demand_m3
    simulation["dma_impact_definition"] = (
        "A DMA is affected when new pressure-violation junction-hours reach "
        f"{min_pressure_hours:g} or new unmet demand reaches {min_unmet_demand_m3:g} m^3."
    )
    report["phase2_a2"] = {
        "source": "Saved per-zone values; no WNTR simulation was rerun.",
        "not_simulated_attack_ids": [
            row["attack_id"]
            for row in rows
            if row.get("simulation_status") == "not_simulated"
        ],
    }
    return report


def _table_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    output = []
    for row in report["table_r5"]:
        factors = row.get("impact_factors") or {}
        before = row.get("cpis_score_before_rule")
        after = row.get("cpis_score_after_rule")
        output.append({
            "attack_id": row.get("attack_id"),
            "dataset": row.get("dataset"),
            "target": row.get("target"),
            "simulation_status": row.get("simulation_status"),
            "impacted_dma_zones_before_rule": ";".join(
                map(str, row.get("impacted_dma_zones_before_rule", []))
            ),
            "impacted_dma_zones_after_rule": ";".join(
                map(str, row.get("impacted_dma_zones", []))
            ),
            "pressure_impact": factors.get("pressure_impact"),
            "flow_impact": factors.get("flow_impact"),
            "service_disruption": factors.get("service_disruption"),
            "affected_zone_fraction_before_rule": row.get(
                "affected_zone_fraction_before_rule"
            ),
            "affected_zone_fraction_after_rule": factors.get("affected_zone_fraction"),
            "cpis_score_before_rule": before,
            "cpis_score_after_rule": after,
            "rank_before_rule": row.get("rank_before_rule"),
            "rank_after_rule": row.get("rank_after_rule"),
        })
    return output


def main() -> None:
    config_path = ROOT / "configs" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")).get("impact", {})
    source = json.loads(INPUT_REPORT.read_text(encoding="utf-8"))
    report = transform_report(source, config)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "cpis_simulation_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(_table_rows(report)).to_csv(
        OUTPUT_DIR / "per_attack_table.csv",
        index=False,
    )

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    simulation = report["simulation"]
    readme = f"""# Phase II A2 - CPIS minimum-size DMA rule

## Command

`python scripts/phase2_a2_results.py`

## Date and source revision

- Generated: {date.today().isoformat()}
- Source repository commit: `{commit}`
- Input: `results/cpis_simulation_report.json` and the saved per-zone impact values in each row.
- No raw BATADAL test-set file was opened and no WNTR simulations were rerun.

## Fixed rule

A zone counts only when its new pressure-violation junction-hours are at least
{simulation['min_zone_pressure_violation_junction_hours']:g}, or its new unmet demand is at least
{simulation['min_zone_unmet_demand_m3']:g} m³. These are the preregistered defaults.

## Results

- Simulated attacks: {simulation['successful_attack_count']}.
- Failed simulations: {simulation['failed_attack_count']}.
- Not simulated: {simulation['not_simulated_attack_count']} (attack 1; no observed actuator-status readings).
- Attack 1 has no CPIS score or rank and is excluded from weight-sensitivity calculations.
- Per-attack factors, scores, impacted zones, and ranks before/after are in `per_attack_table.csv`.
- Weight-sensitivity analysis uses only simulated attacks.

The result report is an A2-specific artifact; the Stage 1/2 result files were not overwritten.
"""
    (OUTPUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(
        f"Wrote A2 results for {len(report['table_r5'])} attacks to "
        f"{OUTPUT_DIR}; simulated={simulation['successful_attack_count']}, "
        f"not_simulated={simulation['not_simulated_attack_count']}."
    )


if __name__ == "__main__":
    main()
