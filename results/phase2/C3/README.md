# Phase II C3 — PageRank alpha re-test

## Status and decision

**The single preregistered alpha=0.85 re-test is complete. The success criterion failed; C/D are disabled in the active localization pipeline and removed from the dashboard.**

This re-test used the five newly reconstructed Dataset03-trained A3 checkpoints after user authorization to create missing checkpoints. It is not a re-test of the unavailable original checkpoints. The held-out test data and attacks 8–14 were not loaded. Only alpha 0.85 was evaluated, using 50 antithetic permutation-SHAP samples per selected evidence window. Repository HEAD/base revision at run: `8c3de2a8b7f31e3085e33d722649095e9ba40481` (task changes uncommitted at run time).

The decision rule, clarified before the run, requires the same method (C or D) to differ from B in at least 30% of runs and have a positive paired strict Top-3 95% CI on both Dataset04 and synthetic unseen, in detector timing. Oracle results are reported but do not determine the keep/remove decision.

## Detector-timed results

| Set | Method | Top-3 difference vs B | Paired 95% CI | Top-3 ranking differs from B | Criterion |
|---|---|---:|---:|---:|---|
| Dataset04 (7 attacks) | C — PPR only | −5.71 pp | [−17.14, 0.00] pp | 68.57% of all runs | Fail |
| Dataset04 (7 attacks) | D — PPR + SHAP | −2.86 pp | [−8.57, 0.00] pp | 40.00% of all runs | Fail |
| Synthetic unseen (73 scenarios) | C — PPR only | −0.82 pp | [−3.01, +1.64] pp | 25.48% of all runs | Fail |
| Synthetic unseen (73 scenarios) | D — PPR + SHAP | −0.27 pp | [−1.37, +0.55] pp | 12.88% of all runs | Fail |

Neither method improves strict Top-3 with a confidence interval excluding zero on both required evaluation sets. Neither reaches the ranking-change threshold on synthetic unseen scenarios. C/D therefore do not satisfy the preregistered rule and are excluded from the normal fair-localization pipeline and dashboard. Their one-time re-test implementation and evidence remain available for provenance.

## Oracle timing

Oracle comparisons are included in `c3_report.json` and `c3_comparisons.csv`. Several oracle ranking-change fractions exceed 30%, but the Top-3 confidence intervals do not exclude zero; oracle performance cannot override the detector-timed keep/remove decision.

## Evidence

- `localization_records.json`: complete five-seed C/D/B rankings and evidence-window metadata for Dataset04 and all 112 successful synthetic scenarios.
- `c3_comparisons.csv`: per-dataset, per-timing paired Top-3 differences, confidence intervals, and ranking-change fractions.
- `c3_report.json`: fixed alpha, run protocol, test-lock status, comparisons, and decision.
