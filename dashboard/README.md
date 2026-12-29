# X-Resilience-WDS research dashboard

The Streamlit dashboard presents saved BATADAL/C-Town inference and benchmark artifacts,
plus a separately labeled in-memory what-if demonstration. It is a research interface,
not a live monitoring service or field-validated operational alert system.

## Launch

From the repository root on Windows:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py --server.port 8501
```

## Views

1. **Executive Overview** — saved test-inference counts, calibrated threshold, and the
   five-seed labeled validation metrics.
2. **Anomaly Timeline** — saved test-set anomaly scores and threshold, plus a separate
   Dataset04 physics-check episode timeline with alarm source and plain-language reason.
   The Dataset04 events are not overlaid on test-set scores.
3. **Episode Explorer & Severity** — saved contiguous episodes with derived severity and
   residual-based CPIS estimates.
4. **Sensor Attribution & PU3 Warning** — saved sensor attribution, including limitations
   around inactive actuator channels.
5. **Topology & Region Mapping** — network-associated sensors and zones; a mapping is not
   proof of physical cause.
6. **Ground-Truth Validation** — the labeled Dataset04 detection benchmark, kept separate
   from unlabeled test inference and root-cause rankings.
7. **R4–R6 Research Results** — saved fair-localization reports, paired bootstrap results,
   independent seen/unseen Method E metrics, CPIS replay results, recovery comparisons,
   and interval-conditioned, evaluation-only explanation-quality metrics. Ground-truth
   attack intervals select candidate windows and are not used for unlabeled or detector-timed
   explanation evaluation. Detector-time rankings are loaded from saved
   inference records; target labels appear only in a clearly separated post-hoc scoring
   expander. A single-checkpoint, oracle-interval-conditioned Dataset04 residual-share/SHAP
   diagnostic is available under `results/phase2/E1/`; a multi-seed, detector-timed
   evaluation remains unavailable pending the original five-seed checkpoints and aligned
   inference evidence.
8. **Live Demonstration / What-If Simulation** — an explicitly synthetic, in-memory
   presentation demo. Exact normalized-residual score shares are the primary explanation;
   SHAP/LIME are shown separately as forecast-input explanations. User-selected simulated
   changes are not ground-truth attack labels from the evaluation data and do not modify
   saved artifacts.

## Data and interpretation

The main views load the archived pre-Stage-2 inference files under
`results/historical/pre_stage2/test_inference_corrected/` and per-seed calibration
thresholds from checkpoint sidecars when available, falling back to the saved
multiseed report when sidecars are absent. The fallback source is shown in the
dashboard. The R4–R6 view reads current reports under `results/` plus the final Phase F / D1
evaluation tables under `results/phase2/F1/` (detection, localization, Method G,
corrected CPIS, and recovery for all 14 attacks); see
`results/STAGE2_RESULTS.md` and `results/PHASE2_RESULTS.md` for exact sources and
measured findings.
The physics timeline reads `results/phase2/E1/physics_alarm_episodes.csv`, generated from
Dataset03/04 only; missing evidence is reported rather than inferred from test-set data.

If the threshold or required test artifacts are unavailable, the dashboard displays an
error instead of substituting a hard-coded threshold or fabricated episode values. A
missing optional benchmark report is reported as unavailable. All physical impact and
recovery results are WNTR simulations. CPIS is a prioritization score, and model
attribution/localization is not causal or malicious-intent confirmation.
