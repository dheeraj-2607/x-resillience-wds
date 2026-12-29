# Phase II C1 — Physics-assisted localization (Method F)

## Status and protocol

**Evaluation completed; the preregistered success criterion was not met on synthetic unseen scenarios.**

C1 uses the five newly reconstructed A3 checkpoints and B4 fusion alerts after user authorization to create missing checkpoints and inference data. This is a declared protocol deviation and is not a reproduction of the unavailable original checkpoints. The held-out test file and attacks 8–14 were not loaded.

Runner: `.\.venv\Scripts\python.exe scripts\phase2_c1_localization.py`
Repository HEAD/base revision at run: `8c3de2a8b7f31e3085e33d722649095e9ba40481` (task changes uncommitted at run time).

Method F uses the same three highest GNN mean-residual evidence windows as Method A, within either the oracle attack interval or the detector-matched B4 fusion episode. The candidate universe is the same 22 controllable assets from the frozen sensitivity-signature manifest. Method A ranks assets by summed per-asset maximum normalized sensor residual. If a selected window contains a B1 rule alarm, F prioritizes the named pump/valve. If it contains a B2 tank alarm, F prioritizes that tank and the pumps controlled by it. B1/B2-prioritized assets are ordered by alarm-hour count, with ties resolved by Method A rank; all other candidates retain Method A order. If no B1/B2 asset alarm fires, F falls back to Method A. B3-only alerts do not name a controllable asset under the work-plan rule and also use that fallback. Ranking does not receive attack target metadata.

The paired bootstrap resamples attack/scenario IDs after averaging seed outcomes, with 10,000 resamples and seed 20261203. The synthetic primary set is the 73 successful unseen scenarios; 8 have no target timestamp after the H=12 warm-up and remain in the denominator with both rankings unsuccessful.

## Detector-timed strict Top-3

| Evaluation set | Method A raw residual (mean ± s.d.; median) | Method F physics-assisted (mean ± s.d.; median) | Paired F − A difference | Paired 95% CI | Result |
|---|---:|---:|---:|---:|---|
| Dataset04 (7 attacks) | 17.14% ± 11.95%; 14.29% | 40.00% ± 11.95%; 42.86% | +22.86 pp | [+2.86, +48.57] pp | Criterion met |
| Synthetic unseen (73 scenarios) | 26.03% ± 2.74%; 24.66% | 26.58% ± 2.67%; 27.40% | +0.55 pp | [−3.29, +3.84] pp | Criterion not met |

All 7 Dataset04 attacks had a matched B4 detector episode for each seed. On synthetic unseen, 63 of 73 scenarios had a matched episode per seed; unmatched events score as misses for both methods. Although F improves the Dataset04 paired result, its synthetic confidence interval includes zero, so the combined C1 success criterion fails.

Oracle-timed metrics, per-seed detector/oracle rankings, target ranks, and selected evidence indices are also retained in the record file.

## Evidence

- `method_f_records.csv`: per-seed A/F rankings, exact Top-1/Top-3 and lenient metrics, timing, matched event, and evidence indices.
- `method_f_summary.csv`: per-seed strict Top-3 results by evaluation set and timing.
- `method_f_bootstrap.json`: paired detector-timed confidence intervals.
- `method_f_report.json`: protocol, data counts, candidate universe, and success-criterion result.
