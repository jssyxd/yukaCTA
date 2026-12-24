# Playbook: New Strategy Port

1. Capture source folder + `meta.json` (license, sha256, access evidence).
2. Fill `templates/strategy-card.md`.
3. Split indicators from execution state.
4. Implement pure `compute_signals` and causal `run`.
5. Add prefix-invariance, HTF, next-open and state-machine tests.
6. Run smoke slice on one liquid asset, latest pre-holdout window:
   ```bash
   python tools/run_wave4_rolling.py --symbols BTCUSDT --strategies <slug> --skip-ml \
     --out-dir /tmp/port-smoke --records-dir /tmp/port-smoke/rounds
   ```
7. Check reconciliation and cost ladder on the smoke slice.
8. Only then add the strategy to the registry and full matrix.
