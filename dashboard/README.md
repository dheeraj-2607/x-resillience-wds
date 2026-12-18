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

1. **Development Overview** — five-seed labeled Dataset04 validation metrics and the
   selected checkpoint's normal-only calibration threshold.
2. **Final Anomaly Timeline** — test-set anomaly scores, available only after Phase F.
3. **Final Episode Explorer & Severity** — final-evaluation episodes, available only after
   Phase F.
4. **Sensor Attribution & PU3 Warning** — final-evaluation attribution, including
   limitations around inactive actuator channels.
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
   expander.
8. **Live Demonstration / What-If Simulation** — an explicitly synthetic, in-memory
   presentation demo. User-selected simulated changes are not ground-truth attack labels
   from the evaluation data and do not modify saved artifacts.

## Data and interpretation

Before Phase F, all previous held-out inference outputs are archived under
`results/historical/pre_stage2/` and are not loaded by the dashboard. The dashboard reads
the default threshold from the selected seed's calibration sidecar alongside its
checkpoint, falling back to the matching per-seed record in
`results/multiseed_detection_report.json` when no sidecar is present. Final test inference
must be written to `results/test_inference/final/`. The R4–R6 view reads the current
reports under `results/`; see `results/STAGE2_RESULTS.md` for exact sources and measured
findings.

Until final inference files exist, the dashboard reports the archived test timeline as
unavailable and shows the five-seed Dataset04 development evidence instead. A missing
optional benchmark report is reported as unavailable. All physical impact and recovery
results are WNTR simulations. CPIS is a prioritization score, and model
attribution/localization is not causal or malicious-intent confirmation.
