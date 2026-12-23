# Wave 3 captain decision log

- 2026-12-22: D0 confirmed B: sealed holdout 2025-12-20T00:00Z..2026-12-20T00:00Z; train on earlier Bybit governed-lake history; three windows are holdout-only reporting slices.
- 2026-12-22: D1 accepted: deterministic decay weights on non-holdout training samples only; validation/OOS/holdout metrics unweighted; formula frozen in selection_rule.
- 2026-12-22: D5 credential rotation owned by user after research; not a research blocker.
- 2026-12-22: D3 scheme uses existing credal.py as canonical reviewer; paper CAM is not reproduced; add Beta/Dirichlet vacuity + abstention/OOD mapping; details in spec/wave3/credal_review_v2.md.
- 2026-12-22: D1 accepted: selection rule frozen at spec/wave3/selection_rule.md (half-life 180d, floor 0.25, train-only mean-1).
- 2026-12-22: D3 accepted: credal v0.2.1 implements Beta vacuity and advisory feature_drift; no CAM training.
- 2026-12-22: W2 workers dispatched: yuka-ml-pipeline, yuka-strategy-ports, yuka-nautilus-adapter.
- 2026-12-22: Matrix execution plan written at spec/wave3/matrix_execution.md.
