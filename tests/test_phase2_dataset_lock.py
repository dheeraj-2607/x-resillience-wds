from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import src.evaluation.data_prep as data_prep
from src.impact.cpis import run_pda_attack_replays
from src.recovery.optimizer import run_dynamic_recovery_benchmark


def _write_runner_inputs(root: Path) -> None:
    data_dir = root / "data"
    raw_dir = data_dir / "raw"
    results_dir = root / "results"
    raw_dir.mkdir(parents=True)
    results_dir.mkdir()
    (data_dir / "ground_truth_attacks.csv").write_text(
        "attack_id,dataset,attack_type,component_type,target_component,"
        "start_time,end_time,dma_zone\n",
        encoding="utf-8",
    )
    (results_dir / "multiseed_detection_report.json").write_text(
        json.dumps({"runs": []}),
        encoding="utf-8",
    )
    (results_dir / "fair_localization_records.json").write_text("[]", encoding="utf-8")


def _deny_test_csv_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    original_read_csv = pd.read_csv

    def read_csv_without_test(path: str | Path, *args: object, **kwargs: object) -> pd.DataFrame:
        path = Path(path)
        if path.name == "BATADAL_test_dataset.csv":
            pytest.fail("The locked test dataset must be rejected before pd.read_csv.")
        if path.name == "BATADAL_dataset04.csv":
            return pd.DataFrame({"DATETIME": pd.Series(dtype="datetime64[ns]")})
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", read_csv_without_test)


def _synthetic_loader(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    loaded_paths: list[str] = []

    class SyntheticLoader:
        def load_csv(self, path: str | Path):
            loaded_paths.append(Path(path).name)
            frame = pd.DataFrame({
                "DATETIME": pd.date_range("2016-01-01", periods=100, freq="h"),
                "L_T1": range(100),
            })
            return frame, ["L_T1"], None

    monkeypatch.setattr(data_prep, "BATADALDatasetLoader", SyntheticLoader)
    return loaded_paths


def test_data_splits_omit_test_dataset_before_final_eval(tmp_path, monkeypatch):
    monkeypatch.delenv("XR_FINAL_EVAL", raising=False)
    loaded_paths = _synthetic_loader(monkeypatch)

    splits = data_prep.build_splits(tmp_path, pd.DataFrame({"dataset": []}))

    assert "BATADAL_test_dataset.csv" not in loaded_paths
    assert set(splits.evaluation) == {"Dataset04"}


def test_data_splits_include_test_only_when_final_eval_is_unlocked(tmp_path, monkeypatch):
    monkeypatch.setenv("XR_FINAL_EVAL", "1")
    loaded_paths = _synthetic_loader(monkeypatch)

    splits = data_prep.build_splits(tmp_path, pd.DataFrame({"dataset": []}))

    assert "BATADAL_test_dataset.csv" in loaded_paths
    assert set(splits.evaluation) == {"Dataset04", "Test Dataset"}


def test_cpis_runner_rejects_locked_test_csv_before_reading(tmp_path, monkeypatch):
    _write_runner_inputs(tmp_path)
    monkeypatch.delenv("XR_FINAL_EVAL", raising=False)
    _deny_test_csv_reads(monkeypatch)

    with pytest.raises(RuntimeError, match="Test set is locked until Phase F"):
        run_pda_attack_replays(tmp_path)


def test_recovery_runner_rejects_locked_test_csv_before_reading(tmp_path, monkeypatch):
    _write_runner_inputs(tmp_path)
    monkeypatch.delenv("XR_FINAL_EVAL", raising=False)
    _deny_test_csv_reads(monkeypatch)

    with pytest.raises(RuntimeError, match="Test set is locked until Phase F"):
        run_dynamic_recovery_benchmark(tmp_path)
