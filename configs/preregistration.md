# Preregistration

## B1 - Control-rule check module

- Owner: Amal
- Date: 2026-12-13
- Hypothesis: The state-consistency control-rule check detects Dataset04 attacks while producing no false alarms on normal Dataset03 and Dataset04 hours.
- Data: Dataset03 normal data and Dataset04 validation data.
- Exact metric: Per-attack hours flagged and hour-level precision, recall, and F1.
- Success criterion: The module reproduces the prototype rule_check.py results on the same data: Dataset03 false-alarm hours equal the prototype; Dataset04 normal-hour false alarms equal the prototype; per-attack hours flagged equal the prototype; hour-level precision, recall, and F1 equal the prototype.
