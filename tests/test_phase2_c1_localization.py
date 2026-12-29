import numpy as np

from src.evaluation.fair_localization import _rank_method_f


def test_method_f_prioritizes_assets_named_by_physics_alarms():
    sensor_scores = np.array([
        [0.1, 0.8, 0.2],
        [0.2, 0.7, 0.3],
        [0.3, 0.6, 0.4],
    ])
    assets = ["Tank T1", "Pump PU1", "Valve V2"]
    physics_flags = np.array([
        [True, True, False],
        [True, False, False],
        [False, True, False],
    ])

    raw, fused = _rank_method_f(
        sensor_scores,
        ["L_T1", "F_PU1", "F_V2"],
        assets,
        physics_flags,
    )

    assert raw[0] == "Pump PU1"
    assert set(fused[:2]) == {"Tank T1", "Pump PU1"}
    assert set(fused) == set(assets)


def test_method_f_falls_back_to_raw_residual_when_no_asset_alarm_fires():
    scores = np.array([[0.1, 0.8, 0.2], [0.2, 0.7, 0.3]])
    assets = ["Tank T1", "Pump PU1", "Valve V2"]

    raw, fused = _rank_method_f(
        scores,
        ["L_T1", "F_PU1", "F_V2"],
        assets,
        np.zeros((2, len(assets)), dtype=bool),
    )

    assert fused == raw
