from __future__ import annotations

from scripts.phase2_a2_results import transform_report


def _zone(pressure_hours: float = 0.0, unmet_m3: float = 0.0, impacted: bool = False) -> dict:
    return {
        "new_pressure_violation_hours": pressure_hours,
        "new_unmet_demand_m3": unmet_m3,
        "impacted": impacted,
    }


def _simulated_row(
    attack_id: int,
    score: float,
    factor: float,
    include_threshold_zone: bool = True,
) -> dict:
    dma_impacts = {
        "1": _zone(pressure_hours=0.25, impacted=True),
        "2": _zone(unmet_m3=1.0 if include_threshold_zone else 0.0, impacted=True),
        "3": _zone(),
        "4": _zone(),
        "5": _zone(),
    }
    return {
        "attack_id": attack_id,
        "dataset": "Dataset04",
        "simulation_mechanism": "observed_actuator_status_replay",
        "simulation_success": True,
        "cpis_score": score,
        "impact_factors": {
            "pressure_impact": 0.2,
            "flow_impact": 0.1,
            "service_disruption": 0.3,
            "infrastructure_criticality": factor,
        },
        "dma_impacts": dma_impacts,
        "impacted_dma_zones": [1, 2],
    }


def test_a2_recomputes_zone_fraction_and_excludes_unsimulated_attack_from_ranks_and_sensitivity():
    report = transform_report({
        "default_weights": {
            "pressure_impact": 0.30,
            "flow_impact": 0.30,
            "service_disruption": 0.25,
            "infrastructure_criticality": 0.15,
        },
        "weight_sensitivity": {"sample_count": 20, "random_seed": 42},
        "simulation": {"attack_count": 3},
        "table_r5": [
            {
                "attack_id": 1,
                "dataset": "Dataset04",
                "simulation_mechanism": "original_controls_no_observed_actuator_status",
                "simulation_success": True,
                "cpis_score": 0.0,
                "impact_factors": {
                    "pressure_impact": 0.0,
                    "flow_impact": 0.0,
                    "service_disruption": 0.0,
                    "infrastructure_criticality": 0.0,
                },
            },
            _simulated_row(2, 0.3, 0.4),
            _simulated_row(3, 0.2, 0.4, include_threshold_zone=False),
        ],
    })

    unsimulated, first, second = report["table_r5"]
    assert unsimulated["simulation_status"] == "not_simulated"
    assert unsimulated["cpis_score"] is None
    assert unsimulated["cpis_severity"] == "not simulated"
    assert unsimulated["rank_before_rule"] is None
    assert unsimulated["rank_after_rule"] is None

    assert first["impacted_dma_zones"] == [2]
    assert first["impact_factors"]["affected_zone_fraction"] == 0.2
    assert first["cpis_score_before_rule"] == 0.3
    assert first["rank_before_rule"] == 1
    assert first["rank_after_rule"] == 1
    assert second["rank_before_rule"] == 2
    assert second["rank_after_rule"] == 2
    assert report["weight_sensitivity"]["successful_attack_count"] == 2
    assert report["simulation"]["not_simulated_attack_count"] == 1
