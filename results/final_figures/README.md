# Publication Figures

The current Stage 2 figures are reproducibly generated from the saved benchmark JSON/CSV
artifacts by `scratch/generate_stage2_artifacts.py`. PNG files are exported at 300 DPI;
matching PDF files are provided for publication layout.

| Figure | Source and contents | Interpretation |
|---|---|---|
| `F4_r4_localization` | `fair_localization_report.json`; strict Top-1 and Top-3 for Methods A, B, D, E, and E2 with oracle and detector timing. | Error bars are seed standard deviations, not confidence intervals. Oracle timing is an evaluation-only upper bound. |
| `F5_method_e_generalization` | Paired seen/unseen Top-3 scenario-bootstrap effects for E vs B and E2 vs B, with oracle and detector timing. | Error bars are 95% confidence intervals; scenarios are the independent resampling units. The unseen detector-timed E-vs-B interval is [0, 0] pp, so the preregistered criterion is not met. |
| `F6_r5_cpis` | Per-attack CPIS from `cpis_simulation_table.csv`. | CPIS is a dimensionless prioritization score, not a probability. Category colors distinguish actuator manipulation from sensor spoofing/concealment. |
| `F7_r6_recovery` | Optimizer response outcomes from `recovery_benchmark_report.json`. | Positive values indicate simulated reduction relative to no action; negative values indicate worse outcomes. Undetected attacks are excluded from post-detection response values and counted in the title. |
| `F8_explanation_quality` | Interval-conditioned, evaluation-only masking fidelity, cross-seed stability, and SHAP/LIME agreement from `explanation_quality_report.json`. Ground-truth attack intervals select candidate windows. | Error bars show reported standard deviations, not confidence intervals. This is not unlabeled or detector-timed explanation performance. Sensor attribution is not causal proof. |

`F1_stage1_pipeline`, `F2_test_attack_timeline`, `F3_fair_localization`, and the
`fig1_...` through `fig6_...` files are retained historical figures. Their reports,
protocols, and values are not interchangeable with the current Stage 2 artifacts.
