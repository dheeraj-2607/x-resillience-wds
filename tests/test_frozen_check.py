from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.detection.frozen_check import (
    SensorThreshold,
    fit_sensor_thresholds,
    load_hourly_dataset,
    predict_sensor_alarms,
    sensor_alarm_episodes,
)


def test_frozen_alarm_uses_longest_run_plus_one_hour():
    index = pd.date_range("2020-01-01", periods=6, freq="h")
    frame = pd.DataFrame({"L_T1": [2.0] * 6}, index=index)

    alarms = predict_sensor_alarms(
        frame,
        {"L_T1": SensorThreshold(frozen_limit_hours=4, replay_max_correlation=1.0)},
    )

    assert alarms["L_T1__frozen"].tolist() == [False, False, False, False, True, True]
    episodes = sensor_alarm_episodes(alarms)
    assert len(episodes) == 1
    assert episodes[0]["sensor"] == "L_T1"
    assert episodes[0]["check"] == "frozen"
    assert "identical value" in episodes[0]["reason"]


def test_replay_alarm_detects_matching_24_hour_block():
    rng = np.random.default_rng(42)
    values = rng.normal(size=220)
    values[196:220] = values[172:196]
    index = pd.date_range("2020-01-01", periods=len(values), freq="h")
    frame = pd.DataFrame({"P_J1": values}, index=index)

    alarms = predict_sensor_alarms(
        frame,
        {"P_J1": SensorThreshold(frozen_limit_hours=1000, replay_max_correlation=0.9999)},
    )

    assert alarms["P_J1__replay"].iloc[-1]
    assert not alarms["P_J1__frozen"].any()
    assert any(episode["check"] == "replay" for episode in sensor_alarm_episodes(alarms))


def test_fit_uses_non_status_sensors_and_locked_loader_guard(tmp_path):
    rng = np.random.default_rng(3)
    length = 300
    frame = pd.DataFrame(
        {
            "P_J1": rng.normal(size=length),
            "L_T1": rng.normal(size=length),
            "S_PU1": np.ones(length),
        },
        index=pd.date_range("2020-01-01", periods=length, freq="h"),
    )

    thresholds = fit_sensor_thresholds(frame)
    assert set(thresholds) == {"P_J1", "L_T1"}
    assert all(value.frozen_limit_hours >= 2 for value in thresholds.values())
    assert all(
        value.replay_max_correlation is not None
        and -1.0 <= value.replay_max_correlation <= 1.0
        for value in thresholds.values()
    )

    locked_path = tmp_path / "BATADAL_test_dataset.csv"
    with pytest.raises(RuntimeError, match="Test set is locked"):
        load_hourly_dataset(locked_path)
