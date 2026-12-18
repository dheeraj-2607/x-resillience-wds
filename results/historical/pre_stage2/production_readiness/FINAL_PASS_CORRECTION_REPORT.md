# Final Pass Correction Report

## Original issues

The independent audit found four release-readiness issues:

1. Step 4 documentation did not place detector checkpoints and evaluator reports in matching directories.
2. R4 did not consistently normalize repository-relative signature paths.
3. F7 did not explain the green/red recovery outcome colors.
4. Explanation-quality methodology did not consistently state that it is interval-conditioned and evaluation-only.

## Root causes

The detector command defaulted to `results/`, while the generalization evaluator expected `results/method_e_generalization/detector/`. The R4 CLI passed signature arguments directly to `relative_to(ROOT_DIR)`. F7 plotted outcome colors without legends. The explanation evaluator and reports described test attacks without explicitly separating interval-conditioned evaluation from unlabeled or detector-timed performance.

The data generator also wrote its configuration and manifest before checking every intended existing target. It could therefore leave partial metadata even before overwrite authorization was evaluated.

## Implementation

- Added explicit Step 4 path resolution and overwrite preflight checks in `scripts/generate_method_e_generalization_data.py`.
- Moved configuration and frozen-manifest writes until normal and scenario generation succeeds.
- Added external temporary-directory support and matching detector/evaluator path handling in `scratch/run_method_e_generalization.py`.
- Added repository-root-relative, absolute, outside-repository, and nonexistent signature-path handling in `scratch/run_fair_localization.py`.
- Added a visible F7 legend for green improvement and red worse-outcome bars.
- Added interval-conditioned, evaluation-only explanation scope to source documentation, reports, dashboard text, and figure descriptions.

## Tests

The suite now contains 151 tests. Added tests cover generator overwrite refusal, authorized overwrite, fresh output directories, partial directories, R4 default/absolute/relative/nonexistent/outside-repository paths, F7 legend semantics, and explanation-scope wording.

## Execution evidence

- Fresh Step 4 output directory: `%TEMP%\wds-step4-final-pass-20261205`
- 117 scenarios generated; 112 successful; 73 successful unseen scenarios.
- Frozen signature SHA-256 remained `df7286be503d30ee28295d2c85e4138790c6904a48e77cf98c2f9bae8f700501`.
- Five detector checkpoints and `detector/multiseed_detection_report.json` were written to the isolated detector directory.
- Generalization evaluation wrote 1,120 localization records and all expected summary/bootstrap files outside `results/`.
- Unseen detector-timed E-vs-B Top-3 difference remained `0.00 pp`, 95% CI `[0.00, 0.00]`; the preregistered criterion remained not met.
- F7 PNG: 3270 x 1521, 139093 bytes. F7 PDF and PNG were the only existing publication figure files regenerated.
- Full suite: 151 passed, 20 WNTR warnings.
- Tests did not change any file under `results/`.
- Ten protected experimental artifacts remained byte-identical to the pre-correction release.

## Remaining limitations

The preregistered Step 4 success criterion is not met and must not be reported as achieved. CPIS, recovery, and explanation findings remain simulation-based and are not field-validated. External reproduction may be influenced by environment-specific WNTR behavior, although the frozen signature and deterministic protocol remain recorded.
