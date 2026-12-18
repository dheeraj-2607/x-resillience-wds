# A1 — Archive stale result files

- **Branch:** `phase-b/a1-archive-stale-results`
- **Baseline commit:** `411e07f0`
- **Date:** 2026-12-18
- **Command:** `git mv` for the superseded artifacts; `git grep -n -E '0\.6578|3\.013382|file:///c:' -- '*.md' '*.py'`.
- **Decision:** Complete. Superseded reports and their dependent outputs are kept under `results/historical/pre_stage2/`; current Stage 1/2 reports remain unchanged.

## Archived

- Final summary Markdown/JSON and the old calibrated-threshold file
- October audit and production-readiness records
- Corrected and earlier held-out test-inference outputs
- Standalone scripts that generated or audited those superseded artifacts

The dashboard now sources its default threshold from the per-seed calibration associated with the selected checkpoint, and does not present the archived test-inference artifacts as current.

## Verification

The stale-value scan returned 52 hits across 16 files, all under
`results/historical/pre_stage2/`. The Markdown-only scan for `file:///c:`
returned no hits. No current-source matches were found for the stale
“test labels unavailable” text or readers of the old calibration file.

- Tests: `pytest tests\test_dashboard.py tests\test_reporting_integrity.py -q` —
  **24 passed**, with 2 existing WNTR curve warnings.
- Syntax check: `py_compile` passed for all six changed Python files.
- Model evaluation: not run; no new model metrics were produced or Stage 1/2
  result values changed.
- **Criterion:** stale F1/threshold values and machine-local links may remain
  only in the historical archive; passed.
- **Implementation commit:** `678091d2`.
