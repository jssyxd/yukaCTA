# Master plan — yukaCTA → crypto CTA

## Goal

Reverse-engineer `yukaCTA.txt` (a TongDaXin formula: a 60-minute-bar CTA "student" indicator
for Chinese commodity futures) into an explicit, auditable quantitative model, port it to crypto,
and decide — with evidence — whether it is tradeable, in what form, and under what constraints.

Everything downstream (RD-Agent factor mining, AlphaGPT factor search, qlib workflow, Credal
review) exists to serve that decision. Nothing is optimised until the port is understood.

## The asset, in one paragraph

`yukaCTA.txt` is a 1366-tree gradient-boosted ensemble exported as flat nested `IFELSE` chains:
`TS0..TS942` (943 trees) sum into `TSSUM`, whose sign gives the direction; `TM0..TM422` (423
trees) sum into `TMSUM`, which is squashed through `EXP(MAX(-8,MIN(8,TMSUM)))` into a confidence
in `(0,1]`. The readout is `RAW = RSIDE*RCONF`, published on the **previous completed bar**. The
60 inputs are `F0..F59`: price momentum/reversion/channel/ATR/volatility features from the 60-min
bars, daily-close-derived vol-normalised momentum and efficiency ratios, open-interest and volume
ratios, the Chinese-futures **product id** (`F56 = PID`), **days-to-delivery** (`F57`), and
month-of-year seasonality (`F58/F59`).

The two heads matter: `F56` gates a large share of the tree mass, so the direction head is
substantially **product-conditional**. A crypto port therefore has to answer a prior question:
is the export a *signal generator* to be transplanted, or a *feature-engineering template* whose
60 features we reuse under our own model? The forensics report decides that; the port then
follows the decision rather than the other way round.

## Workstreams and owners (wave 1)

| Job | Kind | Owns | Produces |
|---|---|---|---|
| `forensics` | analysis | `docs/00_forensics.md`, `spec/model_family_hypotheses.md`, `tools/probe_formula.py` | what the model is, training sample, PID/delivery dependence, port hazards |
| `tdx-parse` | impl | `src/yuka/parse.py`, `tools/build_spec.py`, `spec/yuka_model.json`, `docs/01_parse.md` | lossless machine-readable spec of the formula |
| `features` | impl | `src/yuka/features.py`, `trees.py`, `signal.py`, `spec/crypto_feature_map.md` | the Python port + feature-by-feature fidelity table |
| `data` | impl | `tools/fetch_crypto.py`, `src/yuka/data.py`, `data/` | crypto 1h bars with provenance and cross-source checks |
| `backtest` | impl | `src/yuka/backtest.py`, `validation.py`, `metrics.py`, `tools/run_backtest.py` | costs, walk-forward purge/embargo, IS/OOS, Monte Carlo, white-hat battery |
| `qlib` | impl | `qlib_workflow/` | qlib dataset + multi-round experiment recorder + round diffing |
| `rdagent` | impl | `rdagent/` | RD-Agent factor loop with per-iteration JSON records |
| `alphagpt` | impl | `alphagpt/` | AlphaGPT factor mining wired to our fitness function |
| `credal` | impl | `src/yuka/credal.py`, `tools/review_round.py`, `spec/credal_review_contract.md` | the anti-overfitting/anti-hallucination reviewer |

Every worker runs in its own git worktree (`herd/<job>`); the captain merges serially.

## The validation ladder (in order; each stage gates the next)

1. **Fidelity.** Does the Python port reproduce the TDX semantics? Hand-computed unit tests for
   `REF/MA/STD/VALUEWHEN/BARSLAST/INTPART`, exact float thresholds, exact scaling.
2. **Realism.** Does the harness charge costs honestly? Fee + slippage on traded notional,
   positions formed at bar `t` and filled at bar `t+1`'s open, no look-ahead anywhere.
3. **Robustness.** Walk-forward with purge + embargo, chronological IS/OOS, per-regime and
   per-sub-window stability, cost sensitivity sweep, Monte Carlo block bootstrap.
4. **Adversarial self-check.** White-hat battery: forward/backward shift, signal sign-flip
   baseline, feature permutation, turnover sanity, exposure concentration.
5. **Selection discipline.** The Credal reviewer judges every optimisation round on its credal
   bounds (not point estimates), the effective number of hypotheses, and the purged-split
   integrity. RD-Agent and AlphaGPT both emit the same round-record schema so one reviewer
   gates both.

A result is only reported as an edge if it survives all five. Otherwise the honest output is
"no edge demonstrated, here is why" — and the decision on how to use the export becomes
*feature template* rather than *signal generator*.

## Round record contract (shared by rdagent, alphagpt, backtest)

The Credal reviewer defines the authoritative schema in `spec/credal_review_contract.md`.
Minimum required fields per round:

```json
{
  "iteration": 0,
  "strategy_id": "yuka-port-pid-fixed",
  "dataset": {"symbol": "BTCUSDT", "timeframe": "1h", "start": "...", "end": "..."},
  "windows": {"train_start": "...", "train_end": "...", "test_start": "...", "test_end": "...",
              "purge_bars": 24, "embargo_bars": 24},
  "metrics": {"gross_sharpe": 0.0, "net_sharpe": 0.0, "max_drawdown": 0.0,
              "turnover": 0.0, "n_trades": 0, "hit_rate": 0.0, "cagr": 0.0},
  "costs": {"fee_bps": 5.0, "slippage_bps": 2.0, "base_cost_multiple": 1.0,
            "cost_sensitivity": {"0.5": 0.0, "1.0": 0.0, "2.0": 0.0, "5.0": 0.0}},
  "sub_window_profit_fraction": 0.0,
  "n_trials_so_far": 0,
  "improved_incumbent": false,
  "incumbent_metrics": {}
}
```

## Decision gates

- **Gate A (after forensics + parse + features):** is the export transplantable as a signal?
  If the `F56` product-gate share is high and the crypto `F56` mapping is arbitrary, the answer
  is no, and the port becomes a *feature library* feeding a crypto-native model.
- **Gate B (after data + backtest):** does the harness reproduce a known-good reference result
  and reject a look-ahead signal? Without this, no number is interpretable.
- **Gate C (after the first full round):** does the Credal reviewer accept or reject? A rejection
  with stated blocking reasons is a success of the process, not a failure of the work.

## Non-negotiables

- No result is reported from a run whose harness has not been validated.
- Every claimed metric is net of stated costs, and the cost assumptions are printed with it.
- Every optimisation round passes the Credal reviewer before it may become the incumbent.
- The number of hypotheses tried is always reported next to the Sharpe, because that is what
  decides whether the Sharpe is meaningful.
- If the edge does not survive, say so plainly, with the evidence.

## Environment notes (see `.field-guide/README.md`)

- Python: `/home/da/.cache/venvs/yuka/bin/python` (numpy/pandas/scipy/pyarrow).
  The repo mount does not support symlinks, so venvs live outside the repo.
- Worker CLI: `pi` with `--model xiaomi/mimo-v2.6-pro` (the `minimax-cn` key in the local pi
  auth store is rejected with 401; `codex` and `claude` are not logged in).
