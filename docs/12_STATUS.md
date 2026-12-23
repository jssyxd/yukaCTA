# Status — yukaCTA → crypto, wave 1 complete

Date: 2026-12-13. Repo: `/home/da/桌面/iflow/yukaCTA` (branch `master`).

## What was asked

Reverse-engineer `yukaCTA.txt` (a 7.3 MB TongDaXin formula: a 60-minute-bar CTA for Chinese
commodity futures), port it to crypto, and validate it hard — walk-forward with purge/embargo,
sample-in/sample-out, Monte Carlo, white-hat tests, cost/slippage simulation, and a Credal-style
anti-overfitting / anti-hallucination review on every round.

## The answer, in one paragraph

**The port is exact; the model does not transfer.** The formula was parsed into a machine-readable
model (60 features, 1 366 boosted trees, zero unparsed constructs) and every tree was
cross-checked against the original source AST over random feature vectors, with missing features
to exercise the NULL paths. The feature layer was reproduced with TongDaXin operator semantics
and *proved* causal (features computed on a truncated series are bit-identical up to the
truncation). Measured on 63 652 real Binance BTCUSDT 1h bars, the model's gross Sharpe is +0.64
but its **net** Sharpe after 7 bps round-trip costs is **−0.03**, its market-neutral alpha Sharpe
is +0.20 with **p = 0.34** against a turnover-matched null, and the Credal reviewer **rejects**
the round on four independent grounds. The reason is structural, not a bug: 85–93 % of the
ensemble's leaf mass sits behind an `F56` *product-id* gate (which Chinese commodity to trade),
`F57` is a *days-to-delivery* feature with no crypto analogue, and the export is a **distillation
student** of an unexported Chinese-futures teacher.

## Deliverables

| area | artifact | state |
|---|---|---|
| parser | `src/yuka/parse.py`, `spec/yuka_model.json`, `docs/01_parse.md` | done, 10/10 tests |
| feature port | `src/yuka/features.py`, `spec/crypto_feature_map.md`, `docs/02_features.md` | done, 26/26 tests |
| ensemble + head | `src/yuka/trees.py`, `src/yuka/signal_builder.py` | done |
| data | `src/yuka/data.py`, `tools/fetch_crypto.py`, `data/MANIFEST.json`, `docs/03_data.md` | done, all checks pass |
| backtest harness | `src/yuka/backtest.py`, `src/yuka/metrics.py`, `src/yuka/validation.py`, `tools/run_backtest.py`, `docs/05_validation.md` | done, 24/24 tests |
| Credal reviewer | `src/yuka/credal.py`, `tools/review_round.py`, `spec/credal_review_contract.md`, `docs/08_credal.md` | done, 38/38 tests |
| round-record producer | `tools/build_round_record.py`, `spec/rounds/` | done |
| forensics | `docs/00_forensics.md`, `spec/model_family_hypotheses.md`, `tools/probe_formula.py` | done |
| qlib backbone | `qlib_workflow/`, `docs/04_qlib.md` | done, cross-checks to 1.4e-05 |
| AlphaGPT mining | `alphagpt/`, `docs/07_alphagpt.md` | done, 2 recorded runs |
| RD-Agent loop | `rdagent/`, `docs/06_rdagent.md` | done |
| RD-Agent crypto deployment | `rdagent-crypto/`, `docs/14_rdagent_layout.md` | done — doctor 23 checks, 0 FAIL |
| round reports | `docs/10_round1_crypto.md`, `docs/11_round2_edge_decomposition.md` | done |
| wave 2 (crypto-native) | `spec/selection_rule.md`, `tools/lookahead_guard.py`, `tools/trial_ledger.py`, `tools/wave2_search.py`, `spec/trials/`, `docs/13_wave2_crypto_native.md` | done |
| engine cross-check | `docs/13_engine_crossvalidation.md` | done |

**Checks green**: 10 parser + 26 feature + 24 backtest + 38 credal + data checks + the wave-2
look-ahead-guard and trial-ledger test files.

## The measured result

| | gross Sharpe | net Sharpe (taker 5 bps + slip 2 bps) |
|---|---|---|
| BTCUSDT, `pid_mode=fixed, pid=0` (round 1's arbitrary choice) | +0.64 | −0.03 |
| BTCUSDT, `pid_mode=marginalize` (the honest product-agnostic setting) | +0.26 | −0.50 |
| ETHUSDT, marginalize | +0.62 | −0.04 |
| SOLUSDT, marginalize | +0.72 | +0.27 |

But the gross numbers are not what they look like:

- **The product id is a noise parameter for crypto.** Sweeping it over 14 values moves the gross
  Sharpe from +0.17 to +0.89 (mean +0.49, sd 0.19). Round 1's +0.64 was a lucky draw.
- **Part of the gross return is market beta.** BTC drifted +40 %/yr over the sample and the
  round-1 signal was net short 55 % of the time. The market-neutral alpha Sharpe is +0.42
  (round-1 config) / +0.20 (marginalize) — and against a turnover-matched null,
  **p = 0.18 / 0.31**.
- **The information coefficient is flat and tiny**: +0.0083 at t+0, +0.0070 at t+1, +0.0068 at
  t+2, +0.0074 at t+3. A model with skill peaks at one horizon.
- **The Credal gate rejects the round**: `deflated_sharpe`, `credal_sharpe_bounds`,
  `sample_size_adequacy` and `cost_sensitivity` all fail; S_worst = −2.68 against a point
  estimate of −0.39.

## Defects found and fixed during the project

Each was found by running the thing, not by reading it:

1. **`src/yuka/signal.py` shadowed the stdlib `signal` module** — broke `test_backtest.py` at
   import. Renamed to `signal_builder.py`.
2. **The look-ahead white-hat test was miscalibrated.** The model already carries the TDX
   `REF(x,1)` lag and the harness adds another bar, so shifting the signal "one bar into the
   future" was *correct live-trading timing*, not look-ahead. The test flagged it as a peeking
   feature layer. The probe now injects `signal_lag_bars + 1` bars of genuine look-ahead;
   measured, that injection **destroys** the strategy (net −0.03 → −0.46), so the feature layer
   does not peek.
3. **The sign-flip null was not turnover-matched.** Flipping signs per bar inflated the null's
   turnover ~20×, so the null paid far more costs than the baseline; the reported p = 0.0196
   measured the cost difference, not directional skill. The null now flips whole *runs*, and the
   honest p-value is 0.19–0.43.
4. **The closed-bar filter was a no-op.** pandas 3 changed the default datetime resolution to
   microseconds, so `index.asi8 // 1_000_000` yields *seconds* compared against *milliseconds* —
   always true. The still-forming bar was written into the dataset. Fixed with `as_unit("ms")`,
   and the loader now drops unclosed bars independently.
5. **The backtest never used the ported signal.** `build_signal(bars, spec_path)` needs two
   arguments; the loader called `fn(bars)`, so every "result" was on synthetic data. Fixed, and
   the bar-file discovery missed the per-symbol directory layout.
6. **The producer claimed a purge it did not apply** — the Credal reviewer's timestamp check
   caught it. Now a real purge + embargo gap.
7. **`yukaCTA.txt` was mis-parsed**: the set-form `F56` membership tests (13 291 of them) were
   unclassifiable. Fixed; `meta.unparsed` is now empty.

## Incident: the host rebooted

At 11:08 the machine rebooted and killed every worker pane. The dispatch script kept reporting
them `working` for ~1.5 h because the herdr pane state outlived the processes. Recovery: detect
via `uptime`, salvage each worktree with `git add -A` + `git commit`, re-dispatch. All work was
recovered except one partially-written output file, which was regenerated.

Earlier, the worker's LLM provider ran out of credit (HTTP 402) mid-run; the credential was
repaired (`omp token minimax-code-cn`), the pi key was missing its `sk-cp-` prefix, and all nine
workers were re-dispatched.

## Wave 2 — done, and it also found nothing

Wave 2 dropped the ported weights (they cannot transfer) and kept only the feature template and
the tooling, then ran a **pre-registered** crypto-native factor search. Full report:
[`docs/13_wave2_crypto_native.md`](13_wave2_crypto_native.md).

| deliverable | what it is | state |
|---|---|---|
| `spec/selection_rule.md` | the selection rule, committed **before** any candidate was evaluated; its JSON block is imported at runtime so the code cannot drift from the document | done |
| `tools/lookahead_guard.py` | mechanical look-ahead prover — recompute on a truncated series, require `np.array_equal` on the overlap. **Verified it fails**: injecting a future-reading column flips the verdict to `look_ahead_detected` and names the column | done, tests pass |
| `tools/trial_ledger.py` | append-only JSONL ledger; every trial recorded, passing or failing | done, tests pass |
| `tools/wave2_search.py`, `tools/wave2_build_record.py` | the 348-trial search and the record producer | done |
| `spec/trials/w2-btc.jsonl` | 348 trial rows + 1 promotion row | done |
| `spec/rounds/wave2_btc_native.{json,verdict.json,verdict.md}` | the round record and the Credal verdict | done |

The result:

| | |
|---|---|
| trials | 348 (58 features × 2 thresholds × 3 hold horizons), 128 eligible |
| incumbent | `f58` (= `sin(2π·UTC_month/12)` — a calendar-seasonality bet) at θ=0.5, H=24 |
| train net Sharpe | **+1.384** |
| **OOS net Sharpe** | **−1.484** |
| OOS sub-windows profitable | **1 of 8** |
| alpha vs turnover-matched null | +0.467, **p = 0.195** |
| transfer to ETHUSDT (frozen params) | net +0.146 — no edge |
| Credal verdict | **reject** — `deflated_sharpe`, `credal_sharpe_bounds`, `sample_size_adequacy`, `stability` all fail; deflated Sharpe probability **0.0**; adjusted p **1.0** |

The expected maximum Sharpe of 363 pure-noise trials on these bars is **7.41**. The incumbent's
*train* Sharpe was 1.38. **The entire family is inside the noise band** — not just the
incumbent.

Two things worth keeping from this round:

- The **look-ahead guard has a negative test**. A guard that cannot fail proves nothing; the
  injected-leak test confirms it can fail, and names the culprit.
- Pre-registration changed *how confidently the answer could be stated*, not the answer:
  "highest train Sharpe" would have promoted the same candidate and taken the same OOS loss.

## The two engines agree

An independent cross-check of the harness (`docs/13_engine_crossvalidation.md`): running the
**same signal** through our engine and qlib's CTA engine — different code, different authors —
gives gross Sharpe **+0.026881** vs **+0.026997**. Agreement to 4.5e-05. The qlib long-only
projection agrees as well (−9.5713 % vs −9.5475 %).

That check also located the composition of the apparent edge:

| sizing | gross Sharpe | net Sharpe |
|---|---|---|
| unit notional (pure direction) | +0.0269 | −0.5932 |
| side × confidence | +0.0282 | −0.5952 |
| **vol-target (default)** | **+0.2200** | −0.5266 |

**~90 % of the gross "edge" is the volatility-targeting overlay**, not the model's directional
call. The overlay is itself causally clean (verified by truncation). Net is negative under every
sizing.

## What to do next

1. **Fetch full OI and funding history** before drawing any conclusion about `f28`, `f29`,
   `f31`, `f50`, `f51` — they are NaN for 83 %/87 % of the bar history, so they were *untested*,
   not *useless*.
2. **Widen the candidate space** — the grid was single-feature with fixed thresholds, no fitted
   weights, no cross-sectional inputs. The negative result bounds *that grid*, not the space.
3. **Hold out a truly untouched final window.** The Credal gate's own advice: do not reuse the
   same bars for selection across rounds without counting each round in the hypothesis budget.
4. **Check the `READY` gate on the original platform** (see the risk below) before spending more
   on the port.

## Open risks that need a human

- **The `READY` gate may never fire on the original platform.** The formula gates on
  `BARTYPE=1 AND BARINTERVAL=60` (or `BARTYPE=2 AND BARINTERVAL=1`); under the standard
  TongDaXin `BARTYPE` enumeration neither branch matches, and the whole indicator would output
  `NULL` on every bar. The author may have used a different class convention. **This needs
  someone with the TDX client to open the formula on a 60-minute chart of e.g. `CU2106` and
  confirm that `SCORE`/`SIDE`/`CONF` produce numbers.** If they do not, the source is inert and
  the port's premise is void.
- The export only works on ~1 696 hard-coded contract codes; it is a snapshot, not a maintained
  indicator.
- The upstream is confirmed to be a **GBDT over quantile-binned features** (leaf-wise growth,
  63 leaves per tree, a shared ≤255-bin equal-frequency grid) but the specific library is not
  confirmed by a fit-and-diff.
