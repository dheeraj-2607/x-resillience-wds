from __future__ import annotations

import numpy as np
import pytest
import wntr

from scripts import phase2_c2_results
from src.root_cause.simulate_match import (
    _apply_tank_threshold_mode,
    normalized_rmse,
)


def test_normalized_rmse_excludes_zero_scale_and_explicitly_masked_sensors():
    simulated = np.zeros((2, 3), dtype=float)
    observed = np.asarray([[2.0, 500.0, 4.0], [2.0, 500.0, 4.0]])
    sigma = np.asarray([2.0, 0.0, 2.0])

    assert normalized_rmse(simulated, observed, sigma) == pytest.approx(1.5)
    assert normalized_rmse(
        simulated,
        observed,
        sigma,
        excluded_indices={2},
    ) == pytest.approx(1.0)


def test_normalized_rmse_rejects_when_no_valid_sensor_scale_remains():
    with pytest.raises(ValueError, match="No finite, positive calibration scales"):
        normalized_rmse(
            np.zeros((2, 2)),
            np.ones((2, 2)),
            np.asarray([0.0, np.nan]),
        )


def test_tank_threshold_candidate_uses_fixed_shift_clipped_to_tank_bounds():
    network = wntr.network.WaterNetworkModel("data/raw/CTOWN.INP")
    tank = network.get_node("T1")
    matching = None
    for name in network.control_name_list:
        control = network.get_control(name)
        condition = getattr(control, "_condition", None)
        source = getattr(condition, "_source_obj", None)
        relation = getattr(getattr(condition, "_relation", None), "name", "")
        if getattr(source, "name", None) == "T1" and relation in {"lt", "le"}:
            matching = condition
            break
    assert matching is not None
    before = float(matching._threshold)

    _apply_tank_threshold_mode(network, "T1", "raise_low_thresholds")

    assert float(matching._threshold) == pytest.approx(
        min(float(tank.max_level), before + 1.0)
    )


def test_c2_bootstrap_pairs_method_g_with_saved_method_b_by_scenario(monkeypatch):
    monkeypatch.setattr(phase2_c2_results, "BOOTSTRAP_RESAMPLES", 200)
    cases = [
        {"scenario_id": "S1", "timing": "oracle", "strict_top3": True},
        {"scenario_id": "S2", "timing": "oracle", "strict_top3": True},
    ]
    records = [
        {
            "scenario_id": scenario_id,
            "seed": seed,
            "family_variant": "unseen",
            "timing": "oracle",
            "B_shap_direct_no_graph_top3": False,
        }
        for scenario_id in ("S1", "S2")
        for seed in (42, 123)
    ]

    result = phase2_c2_results._bootstrap_comparison(
        cases,
        records,
        timing="oracle",
    )

    assert result["point_difference_pct"] == pytest.approx(100.0)
    assert result["ci95_lower_pct"] == pytest.approx(100.0)
    assert result["n_scenarios"] == 2
    assert result["n_paired_runs"] == 4
