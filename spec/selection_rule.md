# Wave 2 — pre-registered selection rule (crypto-native factor search)

**Status:** frozen. Written and committed **before any candidate was evaluated.**
**Round id:** `w2-btc` — trial ledger `spec/trials/w2-btc.jsonl`.
**Instrument:** `BTCUSDT`, 1h bars, Binance USDT-M perp (`data/BTCUSDT/1h.parquet`).

This file exists so that the choice of incumbent cannot be tuned to the answer
afterwards. Every number in it was fixed before the first backtest of the round
was run. The search implementation (`tools/wave2_search.py`) reads its
parameters from this document's machine-readable block (§10) — it does not
re-derive them.

---

## 1. Windows

The bar file is chronological and is **not** shuffled. All indices are positional
into that file.

| quantity | rule | resolved value on the current file |
|---|---|---|
| `N` | number of bars in `data/BTCUSDT/1h.parquet` | 63 660 |
| split point `S` | `S = int(0.70 * N)` | 44 562 |
| purge `P` | 24 bars (the label/holding horizon used by the harness) | 24 |
| embargo `E` | 24 bars | 24 |
| **train (IS)** | bars `[0, S - P)` | 2019-09-08T18:00Z → 2024-10-07T11:00Z, **44 538 bars** |
| **sealed OOS** | bars `[S + E, N)` | 2024-10-09T12:00Z → 2026-12-13T05:00Z, **19 074 bars** |

* The gap between `is_period.end` and `oos_period.start` is `P + E = 48` bars, so
  no label window straddles the boundary (`purged_embargo_integrity`).
* **The OOS window is sealed.** No candidate is scored on it, no filter is
  computed on it, and no parameter is chosen using it. It is read exactly once,
  after the incumbent is frozen, and the result goes into the round record.
* The train window is the *only* window the search may see.

---

## 2. Objective

> **Objective = annualised NET Sharpe on the train window, after the declared
> costs.**

Concretely, for a candidate signal frame `sig` restricted to the train bars:

```python
run_backtest(
    train_bars, sig,
    fee_bps=5.0, slippage_bps=2.0, cost_model="taker",
    target_vol=0.10, vol_window=720, max_leverage=1.0,
)["metrics"]["sharpe"]
```

* Annualisation factor: `PERIODS_PER_YEAR = 365 * 24 = 8760` (the harness
  default; crypto trades 24/7).
* **Declared costs:** `fee_bps = 5.0` + `slippage_bps = 2.0` = **7 bps per unit
  of traded notional, one way**. A full position flip therefore costs 14 bps.
  This is the *same* cost declaration the round-2 record used, so the two rounds
  are comparable.
* Sizing is the harness default (`vol_target`, 10 % p.a. target, 720-bar
  realised-vol window, leverage cap 1.0). The first 720 train bars are consumed
  by the volatility warm-up; this is accepted, not worked around.
* The objective is **net**, never gross. A candidate with a high gross Sharpe
  and a negative net Sharpe is not eligible.

The ledger also records `train_sharpe` (gross) for the same window, for
diagnostics only. It is **never** used for selection.

---

## 3. Candidate space (fixed, 348 candidates)

A candidate is a triple `(k, θ, H)`:

| knob | values | count |
|---|---|---|
| `k` — feature index | `f0 … f55`, `f58`, `f59` | 58 |
| `θ` — entry threshold (in rolling z units) | `0.0`, `0.5` | 2 |
| `H` — sample-and-hold horizon, bars | `1`, `6`, `24` | 3 |

**Total trials allowed in this round: `58 × 2 × 3 = 348`.** This is a hard cap
(§7).

**Excluded features.** `f56` (product id — a Chinese-futures membership gate
with no crypto meaning; the port marginalises it) and `f57` (days-to-delivery —
no crypto analogue). They are excluded *a priori* on structural grounds, before
any data was touched. Their exclusion is not a result.

### 3.1 Signal construction (mechanical, identical for every candidate)

1. `X = yuka.features.compute_features(bars, {"pid_mode": "marginalize"})`.
   The ported feature layer is used as-is; it is verified causal by
   `tools/lookahead_guard.py`.
2. Take column `f_k` as a float array over the **full** bar series.
3. Causal rolling z-score with window `W = 720` bars:
   `mu_t = mean(f[t-W+1 … t])`, `sd_t = sample_std(f[t-W+1 … t])`,
   `z_t = (f_t - mu_t) / sd_t`, `NaN` where fewer than `W` finite observations
   are available or `sd_t == 0`. Implemented with
   `pandas.Series.rolling(720, min_periods=720)` — **backward-looking only**.
4. `side_t = +1` if `z_t > θ`, `-1` if `z_t < -θ`, else `0`.
5. Sample-and-hold over `H` bars: `side_held[t] = side[t - (t mod H)]`. Only
   already-observed values are propagated forward.
6. `conf_t = 1.0` for every bar (no confidence weighting — declared, not tuned).
7. Signal frame = `DataFrame({"side": side_held.astype(int8), "conf": 1.0})`
   on `bars.index`.
8. **Lag.** `signal[t]` is computed from data up to and including bar `t`'s
   close. The harness forms the position for bar `t+1` from `signal[t]` and
   fills at `open[t+1]`. Therefore `signal_lag_bars = 0` and
   `execution_price = "next_open"` — no additional `REF(x,1)` is applied and
   none may be added.

No candidate may use any input other than the 60-feature frame. No fitted
weights, no regression, no per-candidate hyper-parameter outside `(k, θ, H)`.

---

## 4. Eligibility filters

All filters are measured **on the train window only**.

| id | filter | threshold |
|---|---|---|
| F1 | train length | `len(train_bars) >= 20000` |
| F2 | feature validity | finite `z_t` on `>= 90 %` of train bars |
| F3 | coverage | fraction of train bars with `side != 0` `>= 0.30` |
| F4 | non-flat bars | `count(side != 0)` in train `>= 5000` |
| F5 | turnover | harness `avg_turnover` on train `<= 0.15` |
| F6 | objective floor | **train net Sharpe `> 0`** |

F5 exists because the round-2 post-mortem showed that turnover, not signal, is
what kills this strategy family at 7 bps. F6 exists because a negative-net
candidate is not an edge and must never be promoted.

A candidate that fails **any** filter is recorded in the ledger with
`pass_filters: false` and `promoted: false`. **Failing candidates are still
trials** and still count towards `n_trials`.

---

## 5. Selection and tie-breaking

Among candidates passing F1–F6:

1. **Primary:** highest train net Sharpe.
2. **Tie-break 1:** if two candidates' train net Sharpes differ by `<= 1e-9`,
   prefer the one with the **lower** train `avg_turnover`.
3. **Tie-break 2:** then the **smaller** hold horizon `H`.
4. **Tie-break 3:** then the **smaller** feature index `k`.

The tie-break chain is total (feature index is unique), so the outcome is
deterministic and reproducible from the ledger alone.

The winner is the **incumbent**. It is frozen at that moment: no parameter of it
may change afterwards, and the OOS window is opened only after the freeze.

### 5.1 "No incumbent" is a legitimate outcome

If the eligible set is empty, the round reports **no incumbent**. The round may
end with "nothing survived" and that is a **successful** round.

For auditability a round record is still emitted so that a Credal verdict exists
for the round. That record is built from the **fallback candidate**, defined as:

> the candidate with the highest train net Sharpe among those passing F1–F5 —
> i.e. the candidate whose *only* failure is the objective floor F6.

If even F1–F5 admit nothing, the fallback is the candidate with the highest
train net Sharpe among those passing F1–F2, and if that is also empty, the
candidate with the highest finite train net Sharpe overall.

The fallback candidate is **never promoted**: its ledger row carries
`promoted: false`, the record's `notes` states `incumbent: none`, and the
report must say so. The Credal verdict on the fallback record is the round's
verdict, and it is reported verbatim. It is expected to be `reject`; if it is
not, that is reported as-is and is *not* a licence to promote the fallback.

---

## 6. OOS protocol

1. The incumbent is frozen using train-only information.
2. Only then is `run_backtest` called on the sealed OOS window, **once**.
3. The OOS numbers are written into the round record and are never used to
   revise the incumbent, the filters, the grid, or the trial count.
4. `hypothesis_search.selection_used_oos` is `false` and stays `false`. If any
   step ever required reading the OOS window before the freeze, the round is
   void and must be re-run under a new round id.

---

## 7. Trial budget and the deflated-Sharpe correction

**Budget for round `w2-btc`: exactly 348 candidate evaluations.** The search
stops at 348. It may stop earlier only by exhausting the declared grid (which is
the same thing).

The ledger (`spec/trials/w2-btc.jsonl`) records **every** evaluation, passing or
failing, in the order it was run. `n_trials` reported to the Credal reviewer is
taken from the ledger row count, never typed by hand.

**Exhaustion.** If the 348 trials are used up, the round is **over**. There is
no "one more try". Any further search on these bars must:

* open a **new round id** with a **new ledger file**;
* report `n_trials` as the **union of all trials on the same bars**, across all
  rounds — not just the new round's count;
* report `n_rounds_on_same_data` incremented, and
  `same_bars_reused_across_rounds = true`.

Because the reviewer computes

```
N_eff = max(n_trials, n_factor_expressions_tried * (1 + n_thresholds_tuned) * max(1, n_rounds_on_same_data))
```

under-reporting `n_trials` cannot make the deflation look better than the
declared search space.

**Declared values for this round's record:**

| field | value | why |
|---|---|---|
| `n_trials` | `348 + 14 = 362` | 348 trials of this round **plus** the 14 trials round 2 already ran on these same BTCUSDT bars (`spec/rounds/round2_btc_marginalize.json`). Trials on the same bars are counted together. |
| `n_factor_expressions_tried` | `58` | distinct feature expressions evaluated |
| `n_thresholds_tuned` | `1` | the `θ` knob |
| `n_rounds_on_same_data` | `2` | round 2 + wave 2 |
| `n_features_selected` | `60` | the ported feature frame the candidates draw from |
| `same_bars_reused_across_rounds` | `true` | true, and declared |
| `selection_used_oos` | `false` | OOS never read before the freeze |
| `preregistered` | `true` | this document, committed before the search |
| `trial_sharpes` | the 348 train net Sharpes of this round | see the caveat below |

**Caveat on `trial_sharpes`.** Round 2's 14 individual trial Sharpes were never
recorded as a distribution, so the list supplied here covers this round's 348
trials only. The **count** (`n_trials = 362`) is the honest union; the
**dispersion** is computed from the 348 recorded trials. The 14 missing values
are noted in the record's `notes` rather than silently omitted.

**ETHUSDT.** ETH is a *different* data set, so ETH evaluations do not enter this
round's selection. ETH is declared here as a **post-freeze transfer check**: it
is run only after the incumbent is frozen, it cannot change the incumbent, and
its result is reported separately. If it is run, `n_trials` in the record is
incremented by 1 and the increment is stated in `notes`.

---

## 8. What this rule forbids

* Choosing the incumbent by highest train Sharpe (gross). The objective is net.
* Re-running the search with a different grid, filter, or cost after seeing
  results.
* Dropping a failing trial from the ledger.
* Reading the OOS window before the freeze.
* Promoting the fallback candidate.
* Reporting `n_trials` as anything other than the ledger row count plus the
  declared prior trials on the same bars.

---

## 9. Round record

The round record is produced by `tools/wave2_build_record.py` in the
`yuka.credal.round-record/1` schema and reviewed by
`python tools/review_round.py <record.json> --out <verdict.json>`.

The record's `strategy.signal_lag_bars` is `0` and
`strategy.execution_price` is `"next_open"`, which is the only combination in
which a zero lag is not look-ahead.

`data.oos_returns` carries the OOS **period** returns (not P&L), so the reviewer
can recompute skew and kurtosis itself.

---

## 10. Machine-readable block

`tools/wave2_search.py` imports these constants directly; the search cannot
drift from this document.

```json
{
  "round_id": "w2-btc",
  "symbol": "BTCUSDT",
  "ledger": "spec/trials/w2-btc.jsonl",
  "split_ratio": 0.70,
  "purge_bars": 24,
  "embargo_bars": 24,
  "feature_indices": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,58,59],
  "thetas": [0.0, 0.5],
  "holds": [1, 6, 24],
  "z_window": 720,
  "fee_bps": 5.0,
  "slippage_bps": 2.0,
  "target_vol": 0.10,
  "vol_window": 720,
  "max_leverage": 1.0,
  "filters": {
    "min_train_bars": 20000,
    "min_valid_frac": 0.90,
    "min_coverage": 0.30,
    "min_nonflat_bars": 5000,
    "max_turnover_per_bar": 0.15,
    "min_train_net_sharpe_exclusive": 0.0
  },
  "tie_break": ["train_net_sharpe_desc", "turnover_asc", "hold_asc", "feature_asc"],
  "n_trials_this_round": 348,
  "prior_trials_same_bars": 14,
  "n_rounds_on_same_data": 2
}
```
