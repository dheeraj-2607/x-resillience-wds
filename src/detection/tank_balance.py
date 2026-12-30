"""Baseline learned tank-balance checks matching the supplied probe."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.detection.rule_check import assert_test_unlocked

TANKS = ("T1", "T2", "T3", "T4", "T5", "T6", "T7")
RIDGE_LAMBDA = 1.0
CALIBRATION_QUANTILE = 0.998


@dataclass(frozen=True)
class TankBalanceModel:
    """Fitted ridge model and calibration values for one tank."""

    tank: str
    weights: np.ndarray
    threshold: float
    calibration_r2: float
    flow_columns: tuple[str, ...]
    status_columns: tuple[str, ...]
    lags: tuple[int, ...]


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a BATADAL dataset, refusing the locked test dataset."""
    assert_test_unlocked(path)
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df.index = pd.to_datetime(df["DATETIME"], format="%d/%m/%y %H")
    return df


def build_feature_matrix(
    df: pd.DataFrame,
    flow_columns: Sequence[str] | None = None,
    status_columns: Sequence[str] | None = None,
    lags: Sequence[int] = (),
) -> np.ndarray:
    """Build flow, status, optional lag, hour-of-day, and intercept features."""
    if flow_columns is None:
        flow_columns = [column for column in df.columns if column.startswith("F_")]
    if status_columns is None:
        status_columns = [column for column in df.columns if column.startswith("S_")]

    lag_values = tuple(lags)
    if any(lag < 1 for lag in lag_values):
        raise ValueError("Feature lags must be positive integers")

    feature_blocks = [
        df[list(flow_columns)].values,
        df[list(status_columns)].values,
    ]
    for lag in lag_values:
        feature_blocks.extend(
            [
                df[list(flow_columns)].shift(lag).values,
                df[list(status_columns)].shift(lag).values,
            ]
        )
    hour_dummies = pd.get_dummies(df.index.hour).astype(float).values
    feature_blocks.extend(
        [
            hour_dummies,
            np.ones((len(df), 1)),
        ]
    )
    return np.hstack(feature_blocks)


def fit_tank_balance(
    dataset03: pd.DataFrame,
    lags: Sequence[int] = (),
) -> dict[str, TankBalanceModel]:
    """Fit the probe's per-tank ridge regressions and Dataset03 thresholds."""
    d3 = dataset03.round(2)
    flow_columns = tuple(column for column in d3.columns if column.startswith("F_"))
    status_columns = tuple(column for column in d3.columns if column.startswith("S_"))
    lag_values = tuple(lags)
    x3 = build_feature_matrix(d3, flow_columns, status_columns, lag_values)

    n = len(d3)
    train_slice = slice(1, int(0.8 * n))
    calibration_slice = slice(int(0.8 * n), n)
    models: dict[str, TankBalanceModel] = {}

    for tank in TANKS:
        y3 = d3[f"L_{tank}"].diff().values
        train_x = x3[train_slice]
        train_y = y3[train_slice]
        if lag_values:
            valid_rows = np.isfinite(train_x).all(axis=1) & np.isfinite(train_y)
            train_x = train_x[valid_rows]
            train_y = train_y[valid_rows]
        weights = np.linalg.solve(
            train_x.T @ train_x + RIDGE_LAMBDA * np.eye(train_x.shape[1]),
            train_x.T @ train_y,
        )

        calibration_residual = (
            y3[calibration_slice] - x3[calibration_slice] @ weights
        )
        threshold = float(
            np.quantile(np.abs(calibration_residual), CALIBRATION_QUANTILE)
        )
        calibration_r2 = float(
            1
            - np.var(calibration_residual)
            / np.var(y3[calibration_slice])
        )
        models[tank] = TankBalanceModel(
            tank=tank,
            weights=weights,
            threshold=threshold,
            calibration_r2=calibration_r2,
            flow_columns=flow_columns,
            status_columns=status_columns,
            lags=lag_values,
        )

    return models


def predict_tank_alarms(
    df: pd.DataFrame,
    models: dict[str, TankBalanceModel],
    *,
    minimum_calibration_r2: float | None = None,
    minimum_consecutive_hours: int = 1,
) -> pd.DataFrame:
    """Return per-tank residual alarms, optionally gated and persisted."""
    if minimum_consecutive_hours < 1:
        raise ValueError("minimum_consecutive_hours must be at least 1")

    alarms = pd.DataFrame(index=df.index)
    for tank, model in models.items():
        if (
            minimum_calibration_r2 is not None
            and not model.calibration_r2 >= minimum_calibration_r2
        ):
            alarms[tank] = False
            continue

        features = build_feature_matrix(
            df,
            model.flow_columns,
            model.status_columns,
            model.lags,
        )
        residual = np.abs(
            df[f"L_{tank}"].diff().values - features @ model.weights
        )
        alarms[tank] = np.nan_to_num(residual) > model.threshold

    if minimum_consecutive_hours == 1:
        return alarms
    if not isinstance(alarms.index, pd.DatetimeIndex):
        raise ValueError(
            "DatetimeIndex is required when minimum_consecutive_hours exceeds 1"
        )

    persisted = pd.DataFrame(False, index=alarms.index, columns=alarms.columns)
    for tank in alarms.columns:
        active = alarms[tank].to_numpy(dtype=bool)
        retained = np.zeros(len(active), dtype=bool)
        start = 0
        while start < len(active):
            if not active[start]:
                start += 1
                continue

            end = start + 1
            while (
                end < len(active)
                and active[end]
                and alarms.index[end] - alarms.index[end - 1]
                == pd.Timedelta(hours=1)
            ):
                end += 1
            if end - start >= minimum_consecutive_hours:
                retained[start:end] = True
            start = end
        persisted[tank] = retained

    return persisted


def main(repo_root: str | Path | None = None) -> None:
    """Run the baseline on Dataset03 and Dataset04 and print probe-style results."""
    root = (
        Path(repo_root)
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    raw_dir = root / "data" / "raw"
    dataset03 = load_dataset(raw_dir / "BATADAL_dataset03.csv").round(2)
    dataset04 = load_dataset(raw_dir / "BATADAL_dataset04.csv")
    models = fit_tank_balance(dataset03)
    alarms = predict_tank_alarms(dataset04, models)

    ground_truth_path = root / "data" / "ground_truth_attacks.csv"
    assert_test_unlocked(ground_truth_path)
    ground_truth = pd.read_csv(ground_truth_path)
    attacks = ground_truth[ground_truth["dataset"] == "Dataset04"].copy()
    attacks["start_time"] = pd.to_datetime(
        attacks["start_time"], format="%Y-%m-%d %H:%M"
    )
    attacks["end_time"] = pd.to_datetime(
        attacks["end_time"], format="%Y-%m-%d %H:%M"
    )

    labeled = pd.Series(False, index=dataset04.index)
    attack_masks: list[tuple[object, pd.Series]] = []
    for attack in attacks.itertuples(index=False):
        mask = (
            (dataset04.index >= attack.start_time)
            & (dataset04.index <= attack.end_time)
        )
        labeled |= mask
        attack_masks.append((attack, mask))

    for tank, model in models.items():
        print(
            f"{tank}: R2(cal)={model.calibration_r2:.2f} "
            f"thr={model.threshold:.3f} DS04 alarm hours: "
            f"attack {int(alarms[tank][labeled].sum())}, "
            f"normal {int(alarms[tank][~labeled].sum())}"
        )

    any_alarm = alarms.any(axis=1)
    print(
        "any-tank: normal-hour false alarms",
        int(any_alarm[~labeled].sum()),
        "of",
        int((~labeled).sum()),
    )
    for attack, mask in attack_masks:
        per_tank = alarms.loc[mask].sum()
        per_tank = per_tank[per_tank > 0].to_dict()
        print(
            f"A{attack.attack_id} [{attack.target_component}] "
            f"{int(any_alarm[mask].sum())}/{int(mask.sum())} {per_tank}"
        )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
