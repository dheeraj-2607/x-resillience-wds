from pathlib import Path

import pytest

from scripts.generate_method_e_generalization_data import (
    preflight_step4_outputs,
    resolve_step4_paths,
)
from scratch.run_fair_localization import resolve_signature_path
from scratch.run_method_e_generalization import _portable_path


ROOT = Path(__file__).resolve().parents[1]


def _step4_paths(tmp_path: Path) -> dict[str, Path]:
    return resolve_step4_paths(
        output_dir=tmp_path / "generalization",
        normal_dataset=tmp_path / "normal.csv",
    )


def test_step4_refused_overwrite_leaves_existing_targets_unchanged(tmp_path: Path) -> None:
    paths = _step4_paths(tmp_path)
    paths["config"].parent.mkdir(parents=True)
    paths["config"].write_text("keep-me", encoding="utf-8")
    before = paths["config"].read_bytes()

    with pytest.raises(FileExistsError, match="Pass --force"):
        preflight_step4_outputs(paths, force=False)

    assert paths["config"].read_bytes() == before


def test_step4_fresh_output_directory_and_authorized_overwrite(tmp_path: Path) -> None:
    paths = _step4_paths(tmp_path)
    preflight_step4_outputs(paths, force=False)

    paths["config"].parent.mkdir(parents=True)
    paths["config"].write_text("old", encoding="utf-8")
    preflight_step4_outputs(paths, force=True)
    assert paths["config"].read_text(encoding="utf-8") == "old"


def test_step4_partial_output_directory_is_detected(tmp_path: Path) -> None:
    paths = _step4_paths(tmp_path)
    paths["scenarios_dir"].mkdir(parents=True)
    (paths["scenarios_dir"] / "partial.csv").write_text("partial", encoding="utf-8")

    with pytest.raises(FileExistsError):
        preflight_step4_outputs(paths, force=False)


def test_step4_manifest_writes_after_successful_generation() -> None:
    generator = (
        ROOT / "scripts" / "generate_method_e_generalization_data.py"
    ).read_text(encoding="utf-8")
    normal_write = generator.index("normal_metadata = generate_normal_year")
    manifest_write = generator.index('(output_dir / "frozen_signature_manifest.json")')
    scenario_write = generator.index("_, scenario_report = generate_scenarios")
    assert scenario_write > normal_write
    assert manifest_write > generator.index("(output_dir / \"scenario_simulation_summary.json\")")


def test_r4_default_signature_path() -> None:
    resolved = resolve_signature_path(None)
    assert resolved == (ROOT / "results" / "sensitivity_signatures.npz").resolve()
    assert resolved.is_file()


def test_r4_absolute_and_repository_relative_signature_paths(tmp_path: Path) -> None:
    absolute = ROOT / "results" / "sensitivity_signatures.npz"
    assert resolve_signature_path(absolute) == absolute.resolve()
    assert resolve_signature_path(Path("results") / "sensitivity_signatures.npz") == absolute.resolve()


def test_r4_nonexistent_signature_path_is_reported(tmp_path: Path) -> None:
    missing = tmp_path / "missing-signatures.npz"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        resolve_signature_path(missing)


def test_r4_signature_path_outside_repository_is_supported(tmp_path: Path) -> None:
    outside = tmp_path / "outside-signatures.npz"
    outside.touch()
    assert resolve_signature_path(outside) == outside.resolve()


def test_step4_external_output_path_remains_absolute(tmp_path: Path) -> None:
    external = tmp_path / "detector" / "multiseed_detection_report.json"
    assert _portable_path(external) == str(external.resolve())


def test_f7_uses_visible_green_red_outcome_legend() -> None:
    generator = (ROOT / "scratch" / "generate_stage2_artifacts.py").read_text(encoding="utf-8")
    assert 'color="#228833"' in generator
    assert 'color="#cc3311"' in generator
    assert "outcome_handles" in generator
    assert "Green: simulated reduction" in generator
    assert "Red: simulated increase" in generator


@pytest.mark.parametrize(
    "path",
    [
        ROOT / "src" / "explainability" / "evaluate_explanations.py",
        ROOT / "results" / "STAGE2_RESULTS.md",
        ROOT / "results" / "historical" / "pre_stage2" / "production_readiness" / "FINAL_PUBLICATION_READINESS.md",
        ROOT / "results" / "final_figures" / "README.md",
        ROOT / "dashboard" / "app.py",
    ],
)
def test_explanation_scope_is_consistent_in_implementation_and_docs(path: Path) -> None:
    text = path.read_text(encoding="utf-8").lower()
    assert "interval-conditioned" in text
    assert "evaluation-only" in text
