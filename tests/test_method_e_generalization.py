from __future__ import annotations

import pytest
import wntr

from src.evaluation.method_e_generalization import (
    START_OFFSETS_HOURS,
    apply_scenario_fault,
    apply_seeded_demand_variability,
    generate_scenario_specs,
    paired_scenario_bootstrap,
    verify_frozen_signatures,
)


def test_scenario_design_covers_assets_and_unseen_fault_ranges():
    network = wntr.network.WaterNetworkModel("data/raw/CTOWN.INP")
    specs = generate_scenario_specs(network, seed=20261204)
    assets = {
        *(f"Tank {name}" for name in network.tank_name_list),
        *(f"Pump {name}" for name in network.pump_name_list),
        *(f"Valve {name}" for name in network.valve_name_list),
    }

    assert len(specs) == 117
    assert {spec["asset_id"] for spec in specs} == assets
    assert sum(spec["family_variant"] == "seen" for spec in specs) == 44
    unseen = [spec for spec in specs if spec["family_variant"] == "unseen"]
    assert len(unseen) >= 50
    assert all(spec["start_hour"] not in START_OFFSETS_HOURS for spec in unseen)
    assert all(6 <= spec["duration_hours"] <= 72 for spec in unseen)
    assert all(spec["start_hour"] + spec["duration_hours"] <= 168 for spec in unseen)
    assert {spec["fault_family"] for spec in unseen} >= {
        "pump_speed_reduction",
        "intermittent_pump_operation",
        "partial_valve_throttling",
        "tank_threshold_offset",
        "sensor_concealment",
    }
    for spec in unseen:
        params = spec["fault_parameters"]
        if spec["fault_family"] == "pump_speed_reduction":
            assert 0.60 <= params["speed_fraction"] <= 0.80
        elif spec["fault_family"] == "intermittent_pump_operation":
            assert 2 <= params["period_hours"] <= 4
        elif spec["fault_family"] == "partial_valve_throttling":
            assert 0.30 <= params["setting_fraction"] <= 0.70

    assert generate_scenario_specs(network, seed=20261204) == specs


def test_paired_scenario_bootstrap_resamples_scenarios_after_seed_averaging():
    records = [
        {
            "scenario_id": "S1",
            "seed": 42,
            "timing": "oracle",
            "E_hydraulic_signature_top3": True,
            "B_shap_direct_no_graph_top3": False,
        },
        {
            "scenario_id": "S1",
            "seed": 123,
            "timing": "oracle",
            "E_hydraulic_signature_top3": False,
            "B_shap_direct_no_graph_top3": False,
        },
        {
            "scenario_id": "S2",
            "seed": 42,
            "timing": "oracle",
            "E_hydraulic_signature_top3": False,
            "B_shap_direct_no_graph_top3": False,
        },
        {
            "scenario_id": "S2",
            "seed": 123,
            "timing": "oracle",
            "E_hydraulic_signature_top3": False,
            "B_shap_direct_no_graph_top3": False,
        },
    ]

    result = paired_scenario_bootstrap(
        records,
        "E_hydraulic_signature",
        "B_shap_direct_no_graph",
        metric="top3",
        timing="oracle",
        n_resamples=500,
        seed=7,
    )

    assert result["point_difference_pct"] == pytest.approx(25.0)
    assert result["ci95_lower_pct"] <= result["ci95_upper_pct"]
    assert result["n_attacks"] == 2
    assert result["n_seeds"] == 2
    assert result["n_paired_runs"] == 4
    assert result["a_only"] == 1
    assert result["b_only"] == 0
    assert result["unit"].startswith("scenario_id")


def test_unseen_valve_tank_and_pump_faults_use_the_declared_wntr_inputs():
    network = wntr.network.WaterNetworkModel("data/raw/CTOWN.INP")
    specs = generate_scenario_specs(network, seed=20261204)

    valve_spec = next(
        spec for spec in specs
        if spec["fault_family"] == "partial_valve_throttling"
        and spec["target_component"] == "V2"
    )
    valve = network.get_link("V2")
    original_setting = float(valve.initial_setting)
    valve_details = apply_scenario_fault(network, valve_spec)
    assert float(valve.initial_setting) == pytest.approx(
        original_setting * valve_spec["fault_parameters"]["setting_fraction"]
    )
    assert valve_details["valve_type"] == "FCV"

    tank_network = wntr.network.WaterNetworkModel("data/raw/CTOWN.INP")
    tank_spec = next(
        spec for spec in specs
        if spec["fault_family"] == "tank_threshold_offset"
        and spec["target_component"] == "T1"
    )
    thresholds_before = {
        name: float(tank_network.get_control(name)._condition._threshold)
        for name in tank_network.control_name_list
        if getattr(
            getattr(tank_network.get_control(name)._condition, "_source_obj", None),
            "name",
            None,
        ) == "T1"
    }
    tank_details = apply_scenario_fault(tank_network, tank_spec)
    thresholds_after = {
        name: float(tank_network.get_control(name)._condition._threshold)
        for name in tank_network.control_name_list
        if getattr(
            getattr(tank_network.get_control(name)._condition, "_source_obj", None),
            "name",
            None,
        ) == "T1"
    }
    changed = [name for name in thresholds_before if thresholds_before[name] != thresholds_after[name]]
    assert changed == [tank_spec["fault_parameters"]["control_name"]]
    assert tank_details["actual_offset_m"] > 0

    intermittent_network = wntr.network.WaterNetworkModel("data/raw/CTOWN.INP")
    intermittent_spec = next(
        spec for spec in specs
        if spec["fault_family"] == "intermittent_pump_operation"
        and spec["target_component"] == "PU1"
    )
    details = apply_scenario_fault(intermittent_network, intermittent_spec)
    assert len(details["controls"]) > 0
    assert all(name in intermittent_network.control_name_list for name in details["controls"])


def test_seeded_demand_variability_is_reproducible_and_year_long():
    first = wntr.network.WaterNetworkModel("data/raw/CTOWN.INP")
    second = wntr.network.WaterNetworkModel("data/raw/CTOWN.INP")
    first_metadata = apply_seeded_demand_variability(first, seed=91)
    second_metadata = apply_seeded_demand_variability(second, seed=91)

    assert first_metadata == second_metadata
    for generated in first_metadata["patterns"]:
        values_first = first.get_pattern(generated["generated_pattern"]).multipliers
        values_second = second.get_pattern(generated["generated_pattern"]).multipliers
        assert len(values_first) == 8760
        assert list(values_first) == list(values_second)
        assert generated["noise_min_abs_pct"] >= 5.0
        assert generated["noise_max_abs_pct"] <= 10.0


def test_frozen_signature_hash_validation(tmp_path):
    signature_file = tmp_path / "signatures.npz"
    signature_file.write_bytes(b"frozen test fixture")
    import hashlib

    expected = hashlib.sha256(signature_file.read_bytes()).hexdigest()
    assert verify_frozen_signatures(signature_file, expected) == expected
    with pytest.raises(ValueError, match="has changed"):
        verify_frozen_signatures(signature_file, "0" * 64)
