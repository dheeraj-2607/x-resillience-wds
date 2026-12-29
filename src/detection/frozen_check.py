"""Detect unusually long constant runs and repeated sensor blocks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from src.detection.rule_check import assert_test_unlocked

WINDOW_HOURS = 24
MAX_REPLAY_LAG_HOURS = 168
TRAIN_FRACTION = 0.8


@dataclass(frozen=True)
class SensorThreshold:
    """Dataset03-derived frozen and replay limits for one sensor."""

    frozen_limit_hours: int
    replay_max_correlation: float | None


def load_hourly_dataset(path: str | Path) -> pd.DataFrame:
    """Load a BATADAL-format hourly dataset, refusing the locked test set."""
    path = Path(path)
    assert_test_unlocked(path)
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    if "DATETIME" not in frame.columns:
        raise ValueError(f"Dataset has no DATETIME column: {path}")
    frame.index = pd.to_datetime(frame["DATETIME"], format="%d/%m/%y %H")
    return frame


def sensor_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    """Return non-status pressure, tank, and flow sensor columns."""
    return tuple(
        column
        for column in frame.columns
        if column.startswith(("P_", "L_", "F_"))
    )


def _validate_hourly_index(frame: pd.DataFrame) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Hourly sensor data must use a DatetimeIndex.")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Hourly sensor timestamps must be unique and increasing.")
    if len(frame) > 1 and not (frame.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("Frozen/replay checks require regularly spaced hourly data.")


def _longest_constant_run(values: np.ndarray) -> int:
    longest = 0
    current = 0
    previous = np.nan
    for value in values:
        if not np.isfinite(value):
            current = 0
        elif current and value == previous:
            current += 1
        else:
            current = 1
        previous = value
        longest = max(longest, current)
    if longest == 0:
        raise ValueError("Cannot learn a frozen threshold without finite sensor values.")
    return longest


def _replay_correlations(values: np.ndarray) -> np.ndarray:
    """Return each 24-hour block's max correlation to prior blocks 24-168 h back."""
    scores = np.full(len(values), np.nan, dtype=float)
    if len(values) < WINDOW_HOURS + MAX_REPLAY_LAG_HOURS:
        return scores
    windows = np.lib.stride_tricks.sliding_window_view(values, WINDOW_HOURS)
    for lag in range(WINDOW_HOURS, MAX_REPLAY_LAG_HOURS + 1):
        current = windows[lag:]
        earlier = windows[:-lag]
        valid = np.isfinite(current).all(axis=1) & np.isfinite(earlier).all(axis=1)
        current_centered = current - current.mean(axis=1, keepdims=True)
        earlier_centered = earlier - earlier.mean(axis=1, keepdims=True)
        current_norm = np.linalg.norm(current_centered, axis=1)
        earlier_norm = np.linalg.norm(earlier_centered, axis=1)
        denominator = current_norm * earlier_norm
        valid &= denominator > 0.0
        correlations = np.full(len(current), np.nan, dtype=float)
        correlations[valid] = (
            np.sum(current_centered[valid] * earlier_centered[valid], axis=1)
            / denominator[valid]
        )
        first_end = lag + WINDOW_HOURS - 1
        scores[first_end:] = np.fmax(scores[first_end:], correlations)
    return scores


def fit_sensor_thresholds(
    dataset03: pd.DataFrame,
    *,
    train_fraction: float = TRAIN_FRACTION,
) -> dict[str, SensorThreshold]:
    """Learn each non-status sensor's frozen and replay limits from Dataset03."""
    _validate_hourly_index(dataset03)
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1.")
    columns = sensor_columns(dataset03)
    if not columns:
        raise ValueError("Dataset has no pressure, tank, or flow sensor columns.")

    train_end = int(len(dataset03) * train_fraction)
    if train_end <= WINDOW_HOURS - 1 + MAX_REPLAY_LAG_HOURS:
        raise ValueError(
            "Dataset03 training partition is too short for the 7-day replay window."
        )

    thresholds: dict[str, SensorThreshold] = {}
    for sensor in columns:
        values = pd.to_numeric(dataset03[sensor], errors="coerce").to_numpy(dtype=float)
        training_values = values[:train_end]
        longest_run = _longest_constant_run(training_values)
        correlations = _replay_correlations(training_values)
        finite_correlations = correlations[np.isfinite(correlations)]
        thresholds[sensor] = SensorThreshold(
            frozen_limit_hours=longest_run + 1,
            replay_max_correlation=(
                float(np.max(finite_correlations))
                if len(finite_correlations)
                else None
            ),
        )
    return thresholds


def predict_sensor_alarms(
    frame: pd.DataFrame,
    thresholds: Mapping[str, SensorThreshold],
) -> pd.DataFrame:
    """Return per-sensor frozen/replay alarm flags without status channels."""
    _validate_hourly_index(frame)
    missing = [sensor for sensor in thresholds if sensor not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing thresholded sensor columns: {missing}")

    alarms = pd.DataFrame(index=frame.index)
    for sensor, threshold in thresholds.items():
        values = pd.to_numeric(frame[sensor], errors="coerce").to_numpy(dtype=float)
        frozen = np.zeros(len(frame), dtype=bool)
        run = 0
        previous = np.nan
        for index, value in enumerate(values):
            if not np.isfinite(value):
                run = 0
            elif run and value == previous:
                run += 1
            else:
                run = 1
            if run > threshold.frozen_limit_hours:
                frozen[index] = True
            previous = value
        replay_scores = _replay_correlations(values)
        alarms[f"{sensor}__frozen"] = frozen
        alarms[f"{sensor}__replay"] = False
        if threshold.replay_max_correlation is not None:
            alarms[f"{sensor}__replay"] = (
                np.isfinite(replay_scores)
                & (replay_scores > threshold.replay_max_correlation)
            )
    alarms.attrs["sensor_thresholds"] = dict(thresholds)
    return alarms


def sensor_alarm_episodes(alarms: pd.DataFrame) -> list[dict]:
    """Convert alarm flags to B1-compatible episodes with readable reasons."""
    thresholds: Mapping[str, SensorThreshold] = alarms.attrs.get(
        "sensor_thresholds", {}
    )
    episodes: list[dict] = []
    for column in alarms.columns:
        sensor, check = column.rsplit("__", 1)
        active = alarms.index[alarms[column].fillna(False).to_numpy()]
        if not len(active):
            continue
        runs: list[list[pd.Timestamp]] = [[active[0]]]
        for timestamp in active[1:]:
            if timestamp - runs[-1][-1] == pd.Timedelta(hours=1):
                runs[-1].append(timestamp)
            else:
                runs.append([timestamp])
        threshold = thresholds.get(sensor)
        for run in runs:
            if check == "frozen":
                limit = threshold.frozen_limit_hours if threshold else "unknown"
                reason = (
                    f"{sensor} held an identical value for {len(run)} consecutive "
                    f"hours (limit {limit} h)"
                )
            elif check == "replay":
                maximum = (
                    f"{threshold.replay_max_correlation:.4f}"
                    if threshold and threshold.replay_max_correlation is not None
                    else "unavailable (no variable training pairs)"
                )
                reason = (
                    f"{sensor} 24-hour replay correlation exceeded its Dataset03 "
                    f"maximum ({maximum})"
                )
            else:
                raise ValueError(f"Unknown sensor alarm check: {check!r}")
            episodes.append(
                {
                    "start": run[0],
                    "end": run[-1],
                    "asset": sensor,
                    "tank": sensor[2:] if sensor.startswith("L_") else None,
                    "sensor": sensor,
                    "check": check,
                    "hours": len(run),
                    "reason": reason,
                }
            )
    return episodes
