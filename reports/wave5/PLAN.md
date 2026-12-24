# Wave 5 research plan (2026-12-24)

Goal: improve the transfer of the pre-trained China-futures student model (yukaCTA F0-F59) to crypto perpetuals by expanding governed Bybit data and assets, running longer/more rolling folds across 1h and 4h, using NautilusTrader for actual rolling backtests, RD-Agent for rolling factor mining, and Kaggle CLI for LightGBM training. Every candidate is cost-stressed, monthly-cluster bootstrap LCB checked, and Credal-reviewed.

Operator corrections applied in this wave:
- "bybit 1m kline" was a typo / not for this project. Do not fetch 1m klines.
- "SMC primary + triple-barrier net R meta-label" belongs to another project. Do not implement SMC or triple-barrier here. Keep yukaCTA F0-F59 / ported TV strategies / LightGBM / RD-Agent factors.

Holdout:
- Sealed: `[2025-12-20T00:00:00Z, 2026-12-20T00:00:00Z)`.
- No worker may read rows at/after the holdout start. Data outputs physically exclude it. Holdout remains untouched until the promotion gate explicitly opens it.

Three independent model workers (Herdr):
- `w5-data` (pi / minimax-cn/DeepSeek-Flash): Bybit public 1h/4h/1d governance, more assets, funding/OI continuity, 4h/1d roll-up checks, Nautilus boundary/parity checks.
- `w5-rdagent` (pi / minimax-cn/MiniMax-M4): fix RD-Agent feedback failure, run rolling factor mining on pre-holdout Bybit 1h, record trials + Credal verdicts.
- `w5-matrix` (pi / minimax-cn/MiniMax-M3.1-Flash): longer/more folds for 1h and 4h, Kaggle CLI rolling LightGBM fits, Nautilus rolling backtests, cost ladder, monthly-cluster bootstrap 95% LCB, trial ledger, Credal verdicts.

Stage gates:
1. Data contract passes; holdout absent; no timestamp/geometry/roll-up failures.
2. Nautilus `ts_event=open`, `ts_init=close`; slice boundaries mark-to-market; reconciliation passes.
3. Kaggle CLI kernel completes with rolling predictions (or exact blocker recorded, no fabricated success).
4. RD-Agent completes real iterations and writes round records/trials.
5. Matrix stage table, cost ladder, LCB and Credal verdicts are complete; failures/blowups stay visible.
6. Cross-model review of artifacts by a model other than the author before any next-step recommendation.

Decision rule: report research leads only. No promotion or live use until holdout protocol is opened after all pre-holdout gates pass.
