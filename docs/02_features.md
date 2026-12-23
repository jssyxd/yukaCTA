# 02 — Feature layer, tree ensemble and signal head (crypto port)

Port of the TongDaXin (通达信) formula `yukaCTA.txt` to Python for crypto
instruments.

| file | role |
|---|---|
| `src/yuka/features.py` | F0..F59 feature computation + the TDX operator semantics it is built on |
| `src/yuka/trees.py` | vectorised evaluator for the parsed 1366-tree ensemble |
| `src/yuka/signal.py` | head assembly (`TSSUM`/`TMSUM`/`SIDE`/`CONF`/`SCORE`) with the `REF(...,1)` lag and the READY gate |
| `src/yuka/test_features.py` | self-checking test suite (`python src/yuka/test_features.py`) |
| `spec/crypto_feature_map.md` | **feature-by-feature port table** (the intellectual core: what changed and why) |
| `spec/yuka_model.json` | the parsed model spec, produced by the `tdx-parse` worker |

Requirements: Python ≥ 3.10, `numpy`, `pandas` (the shared venv
`/home/da/.cache/venvs/yuka` already has them).

---

## 1. Quick start

```python
import sys
sys.path.insert(0, "src")

import pandas as pd
from yuka.signal import build_signal

bars = pd.read_parquet("data/BTCUSDT_1h.parquet")   # UTC DatetimeIndex
bars = bars[["open", "high", "low", "close", "volume", "oi"]]

sig = build_signal(
    bars,
    "spec/yuka_model.json",
    cfg={"pid_mode": "marginalize", "f57_mode": "month_end"},
)

print(sig[["tssum", "tmsum", "side", "conf", "score", "ready"]].tail())
```

`bars` must be **closed** 60-minute bars with a UTC `DatetimeIndex`
(sorted, no duplicates) and the columns `open, high, low, close, volume`;
`oi` (open interest) and `funding` are optional.

---

## 2. API

### 2.1 `yuka.features.compute_features(bars, cfg=None) -> pd.DataFrame`

Computes F0..F59.

* **input** — `bars`: UTC `DatetimeIndex`, one row per closed 1-hour bar;
  required columns `open, high, low, close, volume`; optional `oi`
  (open interest), `funding` (accepted, currently unused — no feature
  references it).
* **output** — same index, columns

  | column | type | meaning |
  |---|---|---|
  | `f0` … `f59` | float64 | the model features (NaN allowed) |
  | `pid` | float64 | the product id handed to F56 (constant, or NaN in `marginalize` mode) |
  | `fyear` | int64 | UTC year of the bar |
  | `fmon` | int64 | UTC month of the bar (1..12) |
  | `tday` | int64 | UTC day of month of the bar |
  | `ready` | bool | the READY gate evaluated on the current bar |

* **cfg** — optional, see §2.4.

### 2.2 `yuka.trees.evaluate_trees(spec, features, cfg=None) -> pd.DataFrame`

Evaluates the parsed ensemble over a feature frame.

* **input** — `spec`: the parsed spec dict (schema in §4);
  `features`: a frame with columns `f0..f59`.
* **output** — a frame aligned to `features.index` with the float64 columns
  `tssum` (sum of `TS0..TS942`) and `tmsum` (sum of `TM0..TM422`).
* **cfg** — optional extension: `{"pid_mode": "marginalize"}` collapses every
  F56-conditioned subtree to the mean of its leaf values (§5).

### 2.3 `yuka.signal.build_signal(bars, spec_path, cfg=None) -> pd.DataFrame`

Feature → ensemble → head, in one call.

* **input** — `bars` as above; `spec_path`: path to `spec/yuka_model.json`.
* **output** — index = `bars.index`; columns `f0..f59`, `tssum`, `tmsum`,
  `side` (int8 ∈ {-1,0,1}), `conf` (float), `score` (float), `ready` (bool).

  * `tssum`/`tmsum` are the **current bar's** ensemble sums (they are the
    model's internal state, not the published signal).
  * `side`/`conf`/`score` are the **published** values: they are lagged by
    exactly one closed bar (TDX `REF(x,1)`) and are NaN where `ready` is
    false. `side` is an integer, so it is `0` (not NaN) where the signal is
    not published.

### 2.4 `cfg` keys

| key | type | default | meaning |
|---|---|---|---|
| `pid_mode` | `"fixed"` \| `"marginalize"` | `"fixed"` | how F56 (Chinese-futures product id) is handled — §5.1 |
| `pid_value` | int | `0` | the constant F56 value in `fixed` mode; also the symbol→id map's value |
| `ready_min_bars` | int | `80` | `BARSCOUNT(C) >= ready_min_bars` in the READY gate (TDX uses 80) |
| `seasonal` | bool | `True` | when `False`, F58/F59 are NaN (the trees then take their `null_branch` on the seasonal tests) |
| `f57_mode` | `"month_end"` \| `"month_start"` \| `"quarter_end"` \| `"funding"` \| `"fixed"` | `"month_end"` | the crypto analogue of "days to delivery" — §5.2 |
| `f57_value` | float | `0.0` | the constant F57 value in `fixed` mode |

Unknown keys raise `ValueError` (typos fail loudly instead of silently
doing nothing).

---

## 3. TDX semantics: what was re-implemented and why

The TDX formula is not pandas. Every operator below was re-implemented on
numpy and is unit-tested in `src/yuka/test_features.py`.

| operator | implemented semantics | why pandas is wrong here |
|---|---|---|
| `REF(X,N)` | value of X exactly N bars ago (NaN for the first N bars) | — |
| `MA(X,N)` | mean of the **N most recent non-null** values; NaN until N valid values exist | `rolling(N).mean()` requires N *bars* to be valid and averages the valid ones in place — a different number |
| `SUM(X,N)` | sum over the last N **bars**, NULL bars contributing nothing; partial windows allowed | needed for `CVOL := SUM(VOL, BARSLAST(ND)+1)`, whose window varies |
| `STD(X,N)` | **sample** standard deviation (divisor `N-1`) of the N most recent non-null values | pandas `rolling.std()` defaults to `ddof=1` but has the pandas *window* rule; TDX `STD` is the sample std and the source's own `PSTD5/PSTD20` also use `n-1`, so the port is consistent with both |
| `HHV/LLV` | rolling max/min over the last N bars, NaN skipped, partial windows allowed | — |
| `MAX/MIN` | elementwise, **NaN propagates** | needed so a missing feature really is *missing* for the trees (every parsed node carries a `null_branch`); the source guards the risky call sites with explicit `ISNULL` |
| `VALUEWHEN(C,X)` | value of X at the most recent bar where C was true (current bar included); NULL if C never was | the daily-series roll `DC1 := VALUEWHEN(ND, REF(DC0,1))` |
| `BARSLAST(C)` | bars since C was last true (0 on a true bar); NaN if never | `CVOL`'s window |
| `BARSCOUNT(X)` | bars from the first non-null X through the current bar, inclusive | the READY gate |
| `INTPART(X)` | truncate toward zero | the F0..F27 scaling |
| `MOD`, `FLOOR` | TDX semantics (`MOD` is always non-negative for a positive modulus) | `TDAY := MOD(TDATE,100)` |

### 3.1 Scaling

* **F0..F27** — `IFELSE(HR >= 0, INTPART(HR*10000+0.5), -INTPART(-HR*10000+0.5))`
  with `HR = MAX(-20, MIN(20, expr))`: symmetric round-half-away-from-zero
  onto a 1e-4 grid, then truncation toward zero. `INTPART` truncates; the
  `+0.5` is what rounds. NaN propagates.
* **F28..F59** — **not** scaled. F28..F55 are raw floats, F56 an integer
  product id, F57 an integer day count, F58/F59 the source's exact
  `sin/cos` literals. Every one of them was checked individually against the
  source (see `spec/crypto_feature_map.md`).

### 3.2 The daily series

TDX rolls the daily series with `VALUEWHEN(ND, REF(DCx,1))`. The port builds
the daily frame from the hourly bars (UTC day boundary; open=first,
high=max, low=min, close=last, volume=sum, oi=last) and maps

```
TDX    DC0 = close of day D-1,  DC1 = close of day D-2, …, DC120 = day D-121
crypto dc[0] = close of D-1,   dc[1] = close of D-2,  …, dc[120] = D-121
```

so `dc[k] ≡ DCk` exactly, and therefore `CR := C/DC0-1` is today's return
and `DRk := DCk/DC(k+1)-1` is the return of day `D-1-k`. `DI*` and `DV*` are
the same construction on the daily open-interest and volume series.

`PV`/`QV` (20-day daily-return volatilities, `P` = completed days, `Q` =
including the current partial day) reproduce the source's hand-written
sum-of-squares formula with the `n-1` divisor and the 0.001 floor.

---

## 4. The spec schema (contract with the `tdx-parse` worker)

```jsonc
{
  "features": [{"id": "F0", "name": "momentum_1", "expr": "..."}],
  "head":    {"raw": "RSIDE*RCONF", "side": "...", "conf": "...", "ready": "..."},
  "meta":    {"n_trees": 1366, "n_ts": 943, "n_tm": 423, "unparsed": []},
  "trees":   [{"id": "TS0", "node": <node>}, ...]
}
```

A `<node>` is one of

```jsonc
{"type": "leaf",   "value": 0.5}
{"type": "cond",   "feature": "F36", "op": "<=", "threshold": 1.3864404642412975,
 "null_branch": "left", "left": <node>, "right": <node>}
{"type": "in_set", "feature": "F56", "values": [7, 13, 14],
 "null_branch": "right", "left": <node>, "right": <node>}
```

Semantics — exactly the source's `IFELSE` nest:

```
IFELSE(IFELSE(ISNULL(F36), 1, F36 <= 1.3864404642412975), LEFT, RIGHT)
```

* `left` is the *then* branch (condition true), `right` the *else* branch.
* `null_branch` = `"left"` when the source's `ISNULL(...)` default was `1`
  (the condition counts as true), `"right"` when it was `0`.
* `in_set` is the source's membership test `((((F56=7)+((F56=13)+(F56=14))))>0)`.

The evaluator reads `spec["trees"]`, groups the trees by their id prefix
(`TS*` → direction sum, `TM*` → confidence sum) and evaluates them
vectorised over the time axis.

---

## 5. The three Chinese-futures concepts that had to be re-invented

Full details (with the per-feature table) in **`spec/crypto_feature_map.md`**.

### 5.1 F56 — the product id

1303 of the 1366 trees (95 %) test F56; 87.5 % of all leaves sit under an
F56-conditioned subtree. Two strategies:

* **`pid_mode="fixed"`** — F56 = `cfg["pid_value"]`, a constant per symbol.
  Mechanically faithful, but the mapping from Chinese commodity ids to crypto
  instruments is arbitrary, and 95 % of the ensemble then evaluates a
  product branch trained on Chinese commodity dynamics.
* **`pid_mode="marginalize"`** — F56 is NaN and the *evaluator* replaces every
  F56-conditioned subtree by the mean of its leaf values. The ensemble
  becomes product-agnostic, which is the honest reading of "I do not know
  which product this is".

  Note that the naive alternative — letting F56 be NULL and using the parsed
  `null_branch` — is **not** equivalent: the F56 tests carry
  `ISNULL(F56) → 0`, so a NULL F56 always takes the *else* side and would
  discard the "true" side of 13 291 tests, biasing the ensemble hard.
  Marginalisation avoids that.

  The spec file is never modified by this; the mode lives in the evaluator.

### 5.2 F57 — days to delivery

The source counts down to the **first day of the delivery month**. Crypto has
no delivery date, so `cfg["f57_mode"]` selects the analogue:

| mode | value | range |
|---|---|---|
| `month_end` (default) | days to the last day of the current UTC month | 0…30 |
| `month_start` | days to the first day of the **next** UTC month | 1…31 |
| `quarter_end` | days to the last day of the current UTC quarter | 0…90 |
| `funding` | fractional days to the next 8 h funding boundary (00/08/16 UTC) | 0…1/3 |
| `fixed` | constant `cfg["f57_value"]` | — |

The default `month_end` keeps the *shape* of the original (a monotone
countdown that resets at a period boundary) while being defined for every
instrument; `month_start` is the closest analogue because its minimum falls
exactly on the boundary that starts a new period, like the original.

### 5.3 F58/F59 — month-of-year seasonality

The source's `FMON` is the **delivery month**; the port uses the **UTC
calendar month**. The mismatch is a pure phase rotation of the seasonal
clock by the delivery lag `L` months (30° per month). `cfg["seasonal"]=False`
turns F58/F59 into NaN, which makes the trees take their parsed
`null_branch` on the seasonal tests — a clean ablation.

---

## 6. Performance

Measured on this machine (numpy/pandas, single core):

| workload | time |
|---|---|
| `evaluate_trees`, 1366 trees × 2 000 bars | ≈ 2.8 s |
| `evaluate_trees`, 1366 trees × 50 000 bars | ≈ 10.5 s CPU (12.4 s wall, idle box) |
| `build_signal`, 3 000 bars (incl. loading the 34 MB spec) | ≈ 4.9 s |

The times are **CPU time** of a single process. On a shared machine the
wall-clock time can be several times larger — the box this was measured on
had a load average of 70–150 from parallel workers, which inflated the
50 000-bar wall time from ~12 s to as much as 460 s while the CPU time stayed
at ~10.5 s.

The spec JSON is ~34 MB and takes ~1.9 s to parse; `yuka.trees.load_spec`
caches it per (path, size, mtime), so repeated calls are free.

The evaluator is a recursive numpy implementation (tree depth ≤ ~8): each
node evaluates its condition on the subset of bars that reached it, so the
cost is `O(bars × depth)` per tree.

---

## 7. Known deviations and limitations

1. **F56 / F57 / F58-F59 have no exact crypto equivalent** — see §5 and
   `spec/crypto_feature_map.md`.
2. **Volume units differ** (futures turnover in contracts vs. crypto base or
   quote volume). F23–F27, F31, F52, F53 are internally consistent but not
   comparable across venues.
3. **No session gaps in crypto**: F22 (`gap_atr`) is a true bar-to-bar jump,
   never an overnight gap.
4. **Open interest may be missing**: F28, F29, F31, F50, F51 are then **NaN**
   (never silently 0) and the trees take their parsed `null_branch`. This is
   a deliberate deviation from "fill with 0", which would fabricate a signal.
5. **`STD` is implemented as the sample std (n-1)** — consistent with TDX and
   with the source's own `PSTD5/PSTD20`. Documented, not silently decided.
6. **`MAX`/`MIN` propagate NaN** — the source's `ISNULL` guards are reproduced
   at the call sites; where the source does *not* guard, a NULL input
   propagates exactly like the source's own `IFELSE(ISNULL(x),NULL,...)`
   pattern.
7. **The published signal is one bar stale by construction** (`REF(...,1)`):
   the value published on bar *t* was computed from data up to bar *t-1*.
8. **`side` is 0 (not NaN) when the signal is not published**, because it is
   an `int8` column; `conf`/`score` are NaN there.
9. **The READY gate** is `BARSCOUNT(C) >= ready_min_bars` (80) plus the
   calendar sanity checks (`FYEAR >= 2000`, `FMON ∈ [1,12]`) plus `PID >= 0`.
   In `marginalize` mode the `PID >= 0` term is skipped (PID is NaN by
   construction) — otherwise nothing would ever be ready.
10. **Gotcha — module name collision**: `src/yuka/signal.py` shadows the
    standard library's `signal` module for any interpreter whose `sys.path`
    contains `src/yuka` (this bites when a script inside `src/yuka` is run
    directly: `python src/yuka/test_features.py`). The test file removes its
    own directory from `sys.path` before importing pandas; do the same (or
    import as `yuka.signal`) in your own scripts.

---

## 8. Tests

```bash
python src/yuka/test_features.py      # 25 tests, no pytest needed
```

The suite covers: `REF`/`MA`/`SUM`/`STD`/`HHV`/`LLV`/`VALUEWHEN`/`BARSLAST`/
`BARSCOUNT`/`INTPART`/`MOD`/`FLOOR` semantics, a hand-computed F0 (both
signs), the F0..F27 scaling grid, the daily-series alignment, the 20-day
`PV` warm-up, the READY gate (including the `PID >= 0` term), the F57 modes,
the tree evaluator on a hand-checked 3-bar frame (including NaN features and
the `null_branch` fallback), the PID marginalisation, the one-bar lag of the
head and an end-to-end `build_signal` check.

The last test additionally smoke-tests the real `spec/yuka_model.json` when
it is available (`YUKA_SPEC_PATH=… python src/yuka/test_features.py`).

**Cross-validation.** The vectorised evaluator was checked against the
`tdx-parse` worker's independent scalar reference interpreter
(`yuka.parse.eval_node`) on random feature frames that deliberately contain
NULL features, non-integer and out-of-range F56 values: the maximum absolute
difference of `tssum`/`tmsum` was **0.0** over the sampled bars.
