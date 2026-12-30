from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.detection.tank_balance import (
    TANKS,
    TankBalanceModel,
    build_feature_matrix,
    fit_tank_balance,
    load_dataset,
    predict_tank_alarms,
)


def test_loader_parses_hand_made_frame_and_feature_shape(tmp_path):
    source = tmp_path / "small_dataset.csv"
    pd.DataFrame(
        {
            " DATETIME ": ["01/01/16 00", "01/01/16 01"],
            " F_PU1 ": [1.25, 2.5],
            " S_PU1 ": [0, 1],
            " L_T1 ": [2.0, 2.25],
        }
    ).to_csv(source, index=False)

    df = load_dataset(source)
    features = build_feature_matrix(df, ["F_PU1"], ["S_PU1"])

    assert list(df.columns) == ["DATETIME", "F_PU1", "S_PU1", "L_T1"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.tolist() == [
        pd.Timestamp("2016-01-01 00:00:00"),
        pd.Timestamp("2016-01-01 01:00:00"),
    ]
    assert features.shape == (2, 5)
    np.testing.assert_array_equal(features[:, :2], [[1.25, 0], [2.5, 1]])
    np.testing.assert_array_equal(features[:, 2:4].sum(axis=1), [1.0, 1.0])
    np.testing.assert_array_equal(features[:, 4], [1.0, 1.0])

    lagged_features = build_feature_matrix(
        df,
        ["F_PU1"],
        ["S_PU1"],
        lags=(1, 2),
    )
    assert lagged_features.shape == (2, 9)
    np.testing.assert_array_equal(lagged_features[1, 2:4], [1.25, 0])
    assert np.isnan(lagged_features[0, 2:6]).all()


def test_default_fit_matches_pre_lag_baseline_on_hand_made_frame():
    row_count = 48
    step = np.arange(row_count, dtype=float)
    frame = pd.DataFrame(
        {
            "F_PU1": step % 7,
            "S_PU1": (step % 3 == 0).astype(float),
        },
        index=pd.date_range("2016-01-01", periods=row_count, freq="h"),
    )
    for tank_number, tank in enumerate(TANKS, start=1):
        changes = ((step + tank_number) % 5 - 2) * 0.1
        frame[f"L_{tank}"] = 10 + np.cumsum(changes)

    rounded = frame.round(2)
    flows = [column for column in rounded.columns if column.startswith("F_")]
    statuses = [column for column in rounded.columns if column.startswith("S_")]
    hours = pd.get_dummies(rounded.index.hour).astype(float).values
    features = np.hstack(
        [
            rounded[flows].values,
            rounded[statuses].values,
            hours,
            np.ones((len(rounded), 1)),
        ]
    )
    split = int(0.8 * len(rounded))
    expected = {}
    for tank in TANKS:
        changes = rounded[f"L_{tank}"].diff().values
        train_x = features[1:split]
        train_y = changes[1:split]
        weights = np.linalg.solve(
            train_x.T @ train_x + np.eye(train_x.shape[1]),
            train_x.T @ train_y,
        )
        calibration_residual = changes[split:] - features[split:] @ weights
        expected[tank] = (
            weights,
            np.quantile(np.abs(calibration_residual), 0.998),
            1
            - np.var(calibration_residual)
            / np.var(changes[split:]),
        )

    actual = fit_tank_balance(frame)

    for tank in TANKS:
        np.testing.assert_allclose(actual[tank].weights, expected[tank][0])
        assert actual[tank].threshold == pytest.approx(expected[tank][1])
        assert actual[tank].calibration_r2 == pytest.approx(expected[tank][2])


def test_alarm_options_preserve_defaults_and_apply_gate_then_persistence():
    index = pd.to_datetime(
        [
            "2016-01-01 00:00",
            "2016-01-01 01:00",
            "2016-01-01 02:00",
            "2016-01-01 04:00",
            "2016-01-01 05:00",
            "2016-01-01 07:00",
            "2016-01-01 08:00",
            "2016-01-01 09:00",
        ]
    )
    changes = np.array([0, 1, 1, 1, 0, 1, 0, 1], dtype=float)
    frame = pd.DataFrame({"L_T1": np.cumsum(changes)}, index=index)
    model = TankBalanceModel(
        tank="T1",
        weights=np.zeros(9),
        threshold=0.5,
        calibration_r2=0.5,
        flow_columns=(),
        status_columns=(),
        lags=(),
    )
    models = {"T1": model}

    default_alarms = predict_tank_alarms(frame, models)
    assert default_alarms["T1"].tolist() == [
        False,
        True,
        True,
        True,
        False,
        True,
        False,
        True,
    ]

    gated_alarms = predict_tank_alarms(
        frame,
        models,
        minimum_calibration_r2=0.6,
    )
    assert not gated_alarms["T1"].any()

    persistent_alarms = predict_tank_alarms(
        frame,
        {"T1": replace(model, calibration_r2=0.9)},
        minimum_calibration_r2=0.6,
        minimum_consecutive_hours=2,
    )
    assert persistent_alarms["T1"].tolist() == [
        False,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
    ]


def test_locked_test_dataset_path_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("XR_FINAL_EVAL", raising=False)
    locked_path = tmp_path / "BATADAL_test_dataset.csv"

    with pytest.raises(RuntimeError, match="Test set is locked until Phase F"):
        load_dataset(locked_path)
