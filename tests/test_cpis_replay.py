from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import wntr

from src.impact.cpis import (
    CPIS_FACTOR_NAMES,
    _apply_spoofed_plc_replay,
    _attack_simulation_status,
    _control_mapping_rows,
    _dma_impact_metrics,
    _initialize_paired_initial_state,
    _junction_hydraulic_arrays,
    _pda_physical_metrics,
    _prepare_attack_network,
    _weight_sensitivity,
    _write_pda_report,
    calculate_cpis,
    read_affected_zone_fraction,
    zone_is_affected,
)

ROOT = Path(__file__).resolve().parents[1]
INP_PATH = ROOT / "data" / "raw" / "CTOWN.INP"


def _attack(attack_id: int) -> SimpleNamespace:
    attacks = pd.read_csv(ROOT / "data" / "ground_truth_attacks.csv")
    row = attacks.loc[attacks["attack_id"] == attack_id].iloc[0].to_dict()
    return SimpleNamespace(**row)


def _attack_frame(attack: SimpleNamespace) -> pd.DataFrame:
    dataset = (
        "BATADAL_dataset04.csv"
        if attack.dataset == "Dataset04"
        else "BATADAL_test_dataset.csv"
    )
    frame = pd.read_csv(ROOT / "data" / "raw" / dataset)
    frame.columns = frame.columns.astype(str).str.strip()
    frame["DATETIME"] = pd.to_datetime(frame["DATETIME"], format="%d/%m/%y %H")
    return frame


def test_attack_without_observed_actuator_status_is_not_simulated():
    attack = _attack(1)
    frame = _attack_frame(attack)
    start = pd.Timestamp(attack.start_time)
    end = pd.Timestamp(attack.end_time)

    _, _, replay_info, _ = _prepare_attack_network(
        INP_PATH, attack, frame, start, end, True, 15
    )

    assert replay_info["simulation_mechanism"] == "original_controls_no_observed_actuator_status"
    assert _attack_simulation_status(replay_info) == "not_simulated"


def _hydraulic_arrays(
    pressure: list[list[float]],
    unmet: list[list[float]],
    junctions: list[str],
    step_hours: list[float],
) -> dict:
    step = np.asarray(step_hours, dtype=float)
    return {
        "junctions": junctions,
        "time_seconds": np.cumsum(np.r_[0.0, step[:-1] * 3600.0]),
        "step_hours": step,
        "step_seconds": step * 3600.0,
        "pressure": np.asarray(pressure, dtype=float),
        "unmet_rate": np.asarray(unmet, dtype=float),
    }


@pytest.mark.parametrize(
    ("pressure_hours", "unmet_demand_m3", "expected"),
    [
        (0.25, 0.0, False),
        (1.0, 0.0, True),
        (0.0, 1.0, True),
        (0.99, 0.99, False),
    ],
)
def test_zone_is_affected_uses_minimum_size_thresholds(
    pressure_hours: float,
    unmet_demand_m3: float,
    expected: bool,
):
    assert zone_is_affected(pressure_hours, unmet_demand_m3) is expected


def test_zone_is_affected_respects_custom_thresholds():
    assert zone_is_affected(0.25, 0.5, 0.25, 0.75) is True
    assert zone_is_affected(0.24, 0.74, 0.25, 0.75) is False


def test_affected_zone_fraction_reader_prefers_new_key_and_falls_back():
    assert read_affected_zone_fraction(
        {"affected_zone_fraction": 0.25, "infrastructure_criticality": 0.75}
    ) == 0.25
    assert read_affected_zone_fraction(
        {"infrastructure_criticality": 0.75}
    ) == 0.75
    assert read_affected_zone_fraction(
        {"cpis_infrastructure_criticality": 0.5},
        key_prefix="cpis_",
    ) == 0.5


def test_concealment_mapping_matches_ctown_rules_for_each_attack():
    expected = {
        3: {"PU1", "PU2"},
        4: {"PU1", "PU2"},
        8: {"PU4", "PU5"},
        9: {"V2"},
        12: {"V2"},
        14: {"PU6", "PU7"},
    }
    network = wntr.network.WaterNetworkModel(str(INP_PATH))

    for attack_id, actuators in expected.items():
        rows = _control_mapping_rows(network, _attack(attack_id))
        assert {row["actuator_id"] for row in rows if row["mapping_status"] == "mapped"} == actuators
        assert all(row["rule_name"] and row["affected_network_component"] for row in rows if row["mapping_status"] == "mapped")
        if attack_id == 14:
            assert any(
                row["attacked_sensor"] == "L_T6"
                and row["mapping_status"] == "no CTOWN control reads this tank level"
                for row in rows
            )


def test_spoofed_readings_drive_plc_and_do_not_replace_physical_tank_state():
    attack = _attack(3)
    frame = _attack_frame(attack)
    start = pd.Timestamp(attack.start_time)
    end = start + pd.Timedelta(hours=1)

    baseline, _, _, baseline_state = _prepare_attack_network(
        INP_PATH, attack, frame, start, end, False, 15
    )
    incident, _, replay, incident_state = _prepare_attack_network(
        INP_PATH, attack, frame, start, end, True, 15
    )
    repeated, _, replay_again, repeated_state = _prepare_attack_network(
        INP_PATH, attack, frame, start, end, True, 15
    )

    assert baseline_state == incident_state == repeated_state
    assert replay == replay_again
    assert replay["simulation_mechanism"] == "spoofed_sensor_drives_original_plc_rules"
    assert replay["concealment_plc_replay"]["actuator_ids_replayed"] == ["PU1", "PU2"]

    source_value = float(frame.loc[frame["DATETIME"] == start, "L_T1"].iloc[0])
    initial_physical_level = incident.get_node("T1").init_level
    assert initial_physical_level == pytest.approx(baseline.get_node("T1").init_level)
    assert initial_physical_level != pytest.approx(source_value)
    pu2 = next(
        entry
        for entry in replay["concealment_plc_replay"]["actuator_decisions"]
        if entry["actuator_id"] == "PU2"
    )
    assert "control 4" in pu2["hourly_decisions"][0]["triggered_rules"]
    assert pu2["hourly_decisions"][0]["actuator_status"] == "CLOSED"

    remaining_targets = {
        getattr(getattr(action, "_target_obj", None), "name", None)
        for name in incident.control_name_list
        for action in (
            list(getattr(incident.get_control(name), "_then_actions", ()))
            + list(getattr(incident.get_control(name), "_else_actions", ()))
        )
    }
    baseline_targets = {
        getattr(getattr(action, "_target_obj", None), "name", None)
        for name in baseline.control_name_list
        for action in list(getattr(baseline.get_control(name), "_then_actions", ()))
    }
    assert "PU1" not in remaining_targets and "PU2" not in remaining_targets
    assert "PU1" in baseline_targets and "PU2" in baseline_targets

    results = wntr.sim.EpanetSimulator(incident).run_sim()
    physical_levels = results.node["head"]["T1"] - incident.get_node("T1").elevation
    assert physical_levels.iloc[0] == pytest.approx(initial_physical_level, abs=1e-3)
    assert physical_levels.iloc[-1] != pytest.approx(source_value, abs=1e-2)
    assert physical_levels.iloc[-1] != pytest.approx(physical_levels.iloc[0], abs=1e-2)


def test_spoofed_plc_replay_can_resume_after_detection_from_original_rules():
    attack = _attack(3)
    frame = _attack_frame(attack)
    start = pd.Timestamp(attack.start_time)
    end = pd.Timestamp(attack.end_time)
    detection_time = start + pd.Timedelta(hours=1)

    incident, _, _, _ = _prepare_attack_network(
        INP_PATH, attack, frame, start, end, True, 15
    )
    for control_name in list(incident.control_name_list):
        if control_name.startswith("spoofed_plc_"):
            incident.remove_control(control_name)

    replay = _apply_spoofed_plc_replay(
        incident,
        attack,
        frame,
        detection_time,
        end,
        control_source_network=wntr.network.WaterNetworkModel(str(INP_PATH)),
    )

    assert replay["actuator_ids_replayed"] == ["PU1", "PU2"]
    assert all(
        item["hourly_decisions"][0]["timestamp"] == detection_time.isoformat()
        for item in replay["actuator_decisions"]
    )
    assert all(item["removed_original_control_rules"] for item in replay["actuator_decisions"])


def test_paired_state_uses_only_pre_attack_tank_and_status_readings():
    attack = _attack(3)
    frame = _attack_frame(attack)
    start = pd.Timestamp(attack.start_time)
    network = wntr.network.WaterNetworkModel(str(INP_PATH))

    state = _initialize_paired_initial_state(network, attack, frame, start)
    before = frame.loc[frame["DATETIME"] < start].iloc[-1]

    assert state["tank_levels"]["T1"]["initial_level_m"] == pytest.approx(before["L_T1"])
    assert state["actuator_statuses"]["PU1"]["initial_status"] == (
        "OPEN" if before["S_PU1"] >= 0.5 else "CLOSED"
    )


def test_observed_actuator_status_replay_is_deterministic():
    attack = _attack(2)
    frame = _attack_frame(attack)
    start = pd.Timestamp(attack.start_time)
    end = start + pd.Timedelta(hours=2)

    _, _, first, _ = _prepare_attack_network(INP_PATH, attack, frame, start, end, True, 15)
    _, _, second, _ = _prepare_attack_network(INP_PATH, attack, frame, start, end, True, 15)

    assert first == second
    assert first["simulation_mechanism"] == "observed_actuator_status_replay"
    assert first["actuator_status_sensors_replayed"] == ["S_PU10", "S_PU11"]


def test_dma_impact_requires_new_pressure_or_unmet_demand_condition():
    junctions = ["J1", "J2", "J3", "J4"]
    baseline = _hydraulic_arrays(
        [[19.0, 21.0, 20.5, 20.0], [19.0, 21.0, 20.5, 20.0]],
        [[2e-6, 0.0, 0.0, 0.0], [2e-6, 0.0, 0.0, 0.0]],
        junctions,
        [0.5, 0.5],
    )
    incident = _hydraulic_arrays(
        [[18.0, 19.9, 20.01, 20.0], [18.0, 19.9, 20.01, 20.0]],
        [[4e-6, 0.0, 5e-10, 2e-6], [4e-6, 0.0, 5e-10, 2e-6]],
        junctions,
        [0.5, 0.5],
    )

    dma = _dma_impact_metrics(
        baseline,
        incident,
        {"J1": 1, "J2": 1, "J3": 2, "J4": 2},
        required_pressure_m=20.0,
    )

    assert dma[1]["impacted"] is True
    assert dma[1]["affected_junction_count"] == 1
    assert dma[1]["affected_junction_hours"] == pytest.approx(1.0)
    assert dma[1]["new_pressure_violation_hours"] == pytest.approx(1.0)
    assert dma[1]["new_unmet_demand_junction_hours"] == 0.0
    assert dma[2]["impacted"] is False
    assert dma[2]["impacted_any_new_condition"] is True
    assert dma[2]["new_pressure_violation_hours"] == 0.0
    assert dma[2]["new_unmet_demand_junction_hours"] == pytest.approx(1.0)
    assert dma[2]["new_unmet_demand_m3"] == pytest.approx(2e-6 * 3600.0)


def test_dma_impact_does_not_count_existing_violations_or_subthreshold_noise():
    junctions = ["J1", "J2"]
    baseline = _hydraulic_arrays(
        [[19.0, 20.5], [19.0, 20.5]],
        [[1e-6, 0.0], [1e-6, 0.0]],
        junctions,
        [0.5, 0.5],
    )
    incident = _hydraulic_arrays(
        [[18.0, 20.01], [18.0, 20.01]],
        [[5e-6, 5e-10], [5e-6, 5e-10]],
        junctions,
        [0.5, 0.5],
    )

    dma = _dma_impact_metrics(baseline, incident, {"J1": 1, "J2": 1})

    assert dma[1]["impacted"] is False
    assert dma[1]["affected_junction_count"] == 0
    assert dma[1]["affected_junction_hours"] == 0.0


def test_dma_impact_rejects_misaligned_normal_and_incident_timelines():
    baseline = _hydraulic_arrays([[21.0]], [[0.0]], ["J1"], [1.0])
    incident = _hydraulic_arrays([[19.0]], [[0.0]], ["J1"], [0.5])

    with pytest.raises(ValueError, match="timestamps are not aligned|time steps are not aligned"):
        _dma_impact_metrics(baseline, incident, {"J1": 1})


def test_hydraulic_metrics_reject_missing_or_invalid_junction_readings():
    network = wntr.network.WaterNetworkModel()
    network.add_junction("J1", base_demand=0.01, elevation=0.0)
    pressure = pd.DataFrame({"J1": [float("nan")]}, index=[0.0])
    demand = pd.DataFrame({"J1": [0.0]}, index=[0.0])
    results = SimpleNamespace(node={"pressure": pressure, "demand": demand})

    with pytest.raises(ValueError, match="non-finite junction pressure"):
        _junction_hydraulic_arrays(network, results)


def test_zero_impact_remains_zero_and_cpis_factors_keep_the_existing_weights():
    zero = {name: 0.0 for name in CPIS_FACTOR_NAMES}
    assert calculate_cpis(zero)["cpis_score"] == 0.0

    factors = {
        "pressure_impact": 0.2,
        "flow_impact": 0.4,
        "service_disruption": 0.6,
        "affected_zone_fraction": 0.8,
    }
    assert calculate_cpis(factors)["cpis_score"] == pytest.approx(0.45)


def test_weight_sensitivity_preserves_ties_and_reports_constant_unmet_demand():
    factor_names = list(CPIS_FACTOR_NAMES)
    rows = []
    for attack_id, score in enumerate((0.2, 0.2, 0.6), start=1):
        factors = {name: 0.0 for name in factor_names}
        factors["pressure_impact"] = score
        rows.append({
            "attack_id": attack_id,
            "simulation_success": True,
            "cpis_score": score,
            "impact_factors": factors,
            "excess_unmet_demand_volume_m3": 0.0,
        })

    first = _weight_sensitivity(rows, {name: 1.0 for name in factor_names}, 100, 19)
    second = _weight_sensitivity(rows, {name: 1.0 for name in factor_names}, 100, 19)

    assert first == second
    assert first["distinct_cpis_value_count"] == 2
    assert first["tied_cpis_value_group_count"] == 1
    assert first["attacks_in_tied_groups"] == 2
    assert first["tied_attack_pair_count"] == 1
    assert "no attack-index tie-break" in first["tie_handling"]
    assert first["spearman_cpis_vs_excess_unmet_demand"]["status"] == "unavailable"
    assert "constant" in first["spearman_cpis_vs_excess_unmet_demand"]["reason"]


def test_report_writer_keeps_test_outputs_inside_tmp_path(tmp_path):
    row = {
        "attack_id": 1,
        "attack_category": "test",
        "simulation_mechanism": "test",
        "simulation_success": True,
        "impact_factors": {name: 0.0 for name in CPIS_FACTOR_NAMES},
        "cpis_score": 0.0,
        "cpis_severity": "Low",
        "pda_baseline": {},
        "pda_incident": {},
        "impacted_dma_zones": [],
        "dma_impacts": {},
    }
    report = {"table_r5": [row], "concealment_control_mapping": []}

    json_path, table_path, mapping_path, timeseries_path = _write_pda_report(
        report,
        tmp_path / "report.json",
    )

    assert (
        json_path.parent
        == table_path.parent
        == mapping_path.parent
        == timeseries_path.parent
        == tmp_path
    )
    assert json.loads(json_path.read_text())["table_r5"][0]["attack_id"] == 1
    assert table_path.is_file()
    assert mapping_path.is_file()
    assert timeseries_path.is_file()
