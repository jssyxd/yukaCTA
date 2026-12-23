# Crypto feature map — yukaCTA (TDX formula) → Python / crypto instruments

Source of truth: `yukaCTA.txt` (TongDaXin formula, 1366-tree GBT ensemble).
Implementation: `src/yuka/features.py` (features), `src/yuka/trees.py`
(ensemble), `src/yuka/signal.py` (head).

Legend for the **fidelity** column:

| fidelity | meaning |
|---|---|
| `exact` | same formula, same inputs, same scale; only the *instrument universe* changed |
| `near` | same formula, but an input's *definition* changed in a way that is documented and quantifiable |
| `approx` | a Chinese-futures concept was replaced by an analogue; the statistical meaning is only loosely preserved |
| `not-applicable` | the concept does not exist in crypto; a documented strategy replaces it |

---

## 1. Global conventions

### 1.1 Bar / session conventions

| TDX | crypto port | note |
|---|---|---|
| `BARTYPE=1 AND BARINTERVAL=60` (60-minute futures bars) | hourly crypto bars, UTC | the `BARINTERVAL` check is dropped, the input is *assumed* to be 1h |
| `DATE1` (trading date) | UTC calendar date | crypto trades 24/7, so a "trading day" is a UTC day |
| `ND := DATE1 <> REF(DATE1,1)` (new day) | first bar of a UTC day | drives the `VALUEWHEN(ND, REF(x,1))` roll of the daily series |
| `DAY$1$CLOSE / OPI / VOL` (the contract's own cross-day series) | daily close / OI / volume aggregated from the hourly bars | daily bar = open=first, high=max, low=min, close=last, volume=sum, oi=last |
| `BARSCOUNT(C) >= 80` | identical | 80 hourly bars ≈ 3.3 days of history |

### 1.2 The daily series `DC0..DC120`, `DI0..DI5`, `DV0..DV19`

TDX builds them by rolling: `DC1 := VALUEWHEN(ND, REF(DC0,1))`, `DC2 := VALUEWHEN(ND, REF(DC1,1))`, …
Because `DAY$1$CLOSE` is "the close of the most recent *completed* day, relative
to now", the roll produces:

```
TDX    DC0 = close of day D-1      DC1 = close of day D-2   …  DC120 = close of day D-121
crypto dc[0] = close of day D-1    dc[1] = close of day D-2  …  dc[120] = close of day D-121
```

so `dc[k] ≡ DCk` **exactly**, and therefore

```
CR  := C/DC0-1                    → current bar vs. yesterday's close (today's return)
DRk := DCk/DC(k+1)-1              → return of day D-1-k
```

### 1.3 `PV` / `QV` (daily volatility)

The source hand-writes the sum of squares and divides by `n-1`:

```
PSTD20 = SQRT( MAX( (Σ DRk² − (Σ DRk)²/20) / 19 , 0 ) )     (k = 0..19)
QSTD20 = SQRT( MAX( (Σ CR,DR0..DR18 squares − (Σ)²/20) / 19 , 0 ) )
PV = IFELSE(ISNULL(PSTD20), NULL, MAX(PSTD20, 0.001))
QV = IFELSE(ISNULL(QSTD20), NULL, MAX(QSTD20, 0.001))
```

i.e. **sample** standard deviation over *daily returns*, `P` = completed days
only, `Q` = completed days **plus the current partial day**. The port
reproduces the formula literally (including the `n-1` divisor and the 0.001
floor). `PSTD5`/`QSTD5` are the 5-day versions (`/4` divisor).

### 1.4 TDX operator semantics that were re-implemented (not pandas defaults)

| operator | port semantics | why it matters |
|---|---|---|
| `MA(X,N)` | mean of the **N most recent non-null** values; NaN until N valid points exist | pandas `rolling(N).mean()` requires N *bars* valid and averages only the valid ones in place — different numbers |
| `SUM(X,N)` | sum of the valid values among the last N bars, partial windows allowed | `CVOL := SUM(VOL, BARSLAST(ND)+1)` needs a variable window |
| `STD(X,N)` | **sample** std (divisor N-1) of the N most recent non-null values | TDX `STD` is the sample std; the source's own `PSTD5/PSTD20` also use `n-1` → consistent choice, documented |
| `HHV/LLV` | rolling max/min, NaN skipped, partial windows allowed | — |
| `MAX/MIN` | elementwise, **NaN propagates** | needed so that a missing feature really is "missing" for the trees; the source guards the risky call sites with explicit `ISNULL` |
| `VALUEWHEN(C,X)` | value of X at the most recent bar where C was true (current bar included) | the daily-series roll |
| `BARSLAST(C)` | bars since C was last true (0 on a true bar) | `CVOL` window |
| `BARSCOUNT(X)` | count of bars since the first non-null X (inclusive) | the READY gate |
| `INTPART(X)` | truncate toward zero | F0..F27 scaling |
| `MOD`, `FLOOR` | TDX semantics (`MOD` always non-negative for positive modulus) | `TDAY := MOD(TDATE,100)` |

### 1.5 Scaling of F0..F27 vs F28+

F0..F27 are `IFELSE(HR >= 0, INTPART(HR*10000+0.5), -INTPART(-HR*10000+0.5))`
with `HR = MAX(-20, MIN(20, expr))`: a **symmetric round-half-away-from-zero
onto a 1e-4 grid**, then truncation toward zero. `INTPART` truncates, it does
not round — the `+0.5` before it is what performs the rounding.

F28..F59 are **not** scaled: they are raw floats (F56 an integer product id,
F57 an integer day count, F58/F59 raw sin/cos literals). Every one of them was
checked individually against the source.

---

## 2. Feature-by-feature table

| id | original name | original semantics | crypto interpretation | fidelity | notes |
|---|---|---|---|---|---|
| F0 | momentum_1 | `(C-REF(C,1)) / MAX(MA(TR,14)*1, 1e-8)`, clipped ±20, scaled ×1e4 | identical, hourly crypto bars | exact | TR = `MAX(H-L, MAX(ABS(H-REF(C,1)), ABS(L-REF(C,1))))` |
| F1 | momentum_2 | same with `REF(C,2)`, divisor ×1.41421356237309515 | identical | exact | divisor = sqrt(2) |
| F2 | momentum_4 | `REF(C,4)`, divisor ×2 | identical | exact | divisor = sqrt(4) |
| F3 | momentum_8 | `REF(C,8)`, divisor ×2.82842712474619029 | identical | exact | divisor = sqrt(8) |
| F4 | momentum_16 | `REF(C,16)`, divisor ×4 | identical | exact | divisor = sqrt(16) |
| F5 | momentum_32 | `REF(C,32)`, divisor ×5.65685424949238058 | identical | exact | divisor = sqrt(32) |
| F6 | momentum_64 | `REF(C,64)`, divisor ×8 | identical | exact | divisor = sqrt(64) |
| F7 | mean_reversion_4 | `(MA(C,4)-C) / MA(TR,14)` | identical | exact | — |
| F8 | mean_reversion_16 | `(MA(C,16)-C) / MA(TR,14)` | identical | exact | — |
| F9 | mean_reversion_64 | `(MA(C,64)-C) / MA(TR,14)` | identical | exact | — |
| F10 | channel_4 | `(C-LLV(L,4)) / MAX(HHV(H,4)-LLV(L,4), 1e-8)` | identical | exact | — |
| F11 | channel_16 | same with window 16 | identical | exact | — |
| F12 | channel_64 | same with window 64 | identical | exact | — |
| F13 | trend_fast_slow | `(MA(C,8)-MA(C,32)) / MA(TR,14)` | identical | exact | — |
| F14 | acceleration_4 | `((C-REF(C,1)) - MA(C-REF(C,1),4)) / MA(TR,14)` | identical | exact | — |
| F15 | efficiency_16 | `(C-REF(C,16)) / MAX(SUM(ABS(C-REF(C,1)),16), 1e-8)` | identical | exact | Kaufman efficiency on 1h closes |
| F16 | atr_ratio | `MA(TR,4) / MAX(MA(TR,32), 1e-8)` | identical | exact | — |
| F17 | atr_percent | `MA(TR,14) / MAX(C,1e-8) * 100` | identical | exact | scale-dependent by construction (also in the original) |
| F18 | range_atr | `(H-L) / MA(TR,14)` | identical | exact | — |
| F19 | body_atr | `(C-O) / MA(TR,14)` | identical | exact | — |
| F20 | upper_wick | `(H-MAX(C,O)) / MA(TR,14)` | identical | exact | — |
| F21 | lower_wick | `(MIN(C,O)-L) / MA(TR,14)` | identical | exact | — |
| F22 | gap_atr | `(O-REF(C,1)) / MA(TR,14)` | identical formula | near | crypto has no session gaps: the value is the true 1h open-vs-previous-close jump, never an overnight gap |
| F23 | relative_volume | `VOL / MAX(REF(MA(VOL,20),1), 1e-8)` | identical | near | "volume" is exchange turnover for futures, base/quote volume for perps — units differ per venue |
| F24 | volume_trend | `MA(VOL,4) / MAX(MA(VOL,32), 1e-8)` | identical | near | same volume-definition caveat as F23 |
| F25 | volume_pressure_4 | `SUM(((C-L)-(H-C))/MAX(H-L,1e-8) * VOL, 4) / MAX(SUM(VOL,4),1e-8)` | identical | near | same volume-definition caveat |
| F26 | volume_pressure_16 | same over 16 bars | identical | near | same volume-definition caveat |
| F27 | volume_impulse | `((C-REF(C,1))/MA(TR,14)) * (VOL/REF(MA(VOL,20),1))` | identical | near | same volume-definition caveat |
| F28 | local_oi4 | `OPI/MAX(REF(OPI,4),1)-1` | identical, from the `oi` column | near | **NaN when `oi` is absent** (never silently 0); trees then take their parsed `null_branch` |
| F29 | local_oi16 | `OPI/MAX(REF(OPI,16),1)-1` | identical, from the `oi` column | near | same NaN rule as F28 |
| F30 | local_hour_vol16 | `STD(C/REF(C,1)-1, 16)` | identical | exact | sample std (n-1) — see §1.4 |
| F31 | local_volume_oi | `VOL/MAX(OPI,1)` | identical formula | near | futures: contracts/contract; perp: contracts/coin — the ratio's scale is venue-specific, it is *not* comparable across instruments |
| F32 | prev_mom3 | `(DC0/DC3-1)/(PV*SQRT(3))`, clipped ±20 | identical | exact | `PV` = 20-day completed-day vol, see §1.3 |
| F33 | partial_mom3 | `(C/DC2-1)/(QV*SQRT(3))`, clipped ±20 | identical | exact | `QV` includes the current partial day |
| F34 | prev_mom5 | `(DC0/DC5-1)/(PV*SQRT(5))` | identical | exact | — |
| F35 | partial_mom5 | `(C/DC4-1)/(QV*SQRT(5))` | identical | exact | — |
| F36 | prev_mom20 | `(DC0/DC20-1)/(PV*SQRT(20))` | identical | exact | among the most-used features (2 056 condition nodes) |
| F37 | partial_mom20 | `(C/DC19-1)/(QV*SQRT(20))` | identical | exact | — |
| F38 | prev_mom60 | `(DC0/DC60-1)/(PV*SQRT(60))` | identical | exact | — |
| F39 | partial_mom60 | `(C/DC59-1)/(QV*SQRT(60))` | identical | exact | — |
| F40 | prev_mom120 | `(DC0/DC120-1)/(PV*SQRT(120))` | identical | exact | needs 121 daily bars of history |
| F41 | partial_mom120 | `(C/DC119-1)/(QV*SQRT(120))` | identical | exact | — |
| F42 | prev_eff5 | `(DC0-DC5) / MAX(ΣABS(ΔDC), 1e-4)` over DC0..DC5 | identical | exact | path uses completed daily closes only |
| F43 | partial_eff5 | `(C-DC4) / MAX(ΣABS(Δ), 1e-4)` over C, DC0..DC4 | identical | exact | path includes the current partial day |
| F44 | prev_eff20 | `(DC0-DC20) / MAX(ΣABS(ΔDC), 1e-4)` over DC0..DC20 | identical | exact | — |
| F45 | partial_eff20 | `(C-DC19) / MAX(ΣABS(Δ), 1e-4)` over C, DC0..DC19 | identical | exact | — |
| F46 | prev_vol20 | `PV` | identical | exact | — |
| F47 | partial_vol20 | `QV` | identical | exact | — |
| F48 | prev_vol_ratio | `PSTD5/PV` | identical | exact | — |
| F49 | partial_vol_ratio | `QSTD5/QV` | identical | exact | — |
| F50 | prev_oi5 | `DI0/MAX(DI5,1)-1` | identical, `DI` = daily OI series | near | NaN without `oi`; per-contract OI in crypto, so only meaningful for one instrument at a time |
| F51 | partial_oi5 | `OPI/MAX(DI4,1)-1` | identical | near | NaN without `oi` |
| F52 | prev_volume_ratio | `DV0/MAX((DV0+…+DV19)/20, 1)` | identical | near | crypto "daily volume" = 24 hourly bars, not one exchange session |
| F53 | partial_volume_ratio | `CVOL/MAX((CVOL+DV0+…+DV18)/20, 1)` | identical | near | `CVOL := SUM(VOL, BARSLAST(ND)+1)` = today's cumulative volume |
| F54 | prev_close_channel20 | `(DC0-MIN(DC0..DC19)) / MAX(MAX(DC0..DC19)-MIN(DC0..DC19), 1e-4)` | identical | exact | — |
| F55 | partial_close_channel20 | `(C-MIN(C,DC0..DC18)) / MAX(MAX-MIN, 1e-4)` | identical | exact | — |
| F56 | product_id | `PID` — integer id of the Chinese-futures *product* (0=AG, 1=AL, 2=AU, … 25=…), derived from `CODELIKE('AG')` etc. | **no crypto equivalent** — see §3 | not-applicable | 13 291 condition nodes in 1 303 of the 1 366 trees |
| F57 | local_delivery_days | `BDAYS-ADAYS` — days from today to the **first day of the delivery month** of the dominant contract | **no crypto equivalent** — see §4 | not-applicable | 5 011 condition nodes |
| F58 | local_delivery_sin | `sin(2π·FMON/12)` of the **delivery month**, exact float literals of the source | `sin(2π·m/12)` of the **UTC calendar month** (`cfg["seasonal"]`) | approx | the original's month is the *delivery* month (usually 1–3 months ahead); the port's is the *current* month → see §5 |
| F59 | local_delivery_cos | `cos(2π·FMON/12)` of the delivery month | `cos(2π·m/12)` of the UTC calendar month | approx | same caveat as F58; the literals are copied bit-for-bit from the source |

---

## 3. F56 (`PID`) — the product id

**Problem.** `PID` encodes *which Chinese commodity* the model trades
(0 = silver AG, 1 = aluminium AL, 2 = gold AU, …). The ensemble uses it
**pervasively**: 13 291 of the 84 692 internal nodes test F56, and **1 303 of
the 1 366 trees (95.4 %) contain at least one F56 test**; 87.5 % of all leaves
live under an F56-conditioned subtree. The tests are *set memberships*
(`((((F56=7)+((F56=13)+(F56=14))))>0)`) and are the reason the model can be
product-specific.

**Two implemented strategies** (`cfg["pid_mode"]`):

### (a) `pid_mode="fixed"` — F56 = a constant per instrument

`cfg["pid_value"]` (default `0`) is written into F56 for every bar. The
mapping table is the caller's responsibility (e.g. BTC-perp → 7, ETH-perp →
13, …); the port ships **no** opinion on it, because the Chinese product ids
have no defensible crypto counterpart.

* Faithful to the *mechanics* of the source (the trees see a hard product id).
* Requires an arbitrary, un-validated mapping: 95 % of the ensemble then
  evaluates a product branch that was trained on Chinese commodity dynamics
  (inventory, warehouse receipts, delivery squeezes) that do not exist in
  crypto.
* Deterministic and cheap; the signal changes discontinuously when the
  mapping changes.

### (b) `pid_mode="marginalize"` — product-agnostic ensemble (**default choice
for cross-asset use**)

F56 is set to **NaN** and, *in the evaluator* (never by editing the spec),
every subtree that is conditioned on F56 membership is **replaced by the mean
of its leaf values**:

```
node(F56 = in_set)  →  constant = mean(leaves(node.left) ∪ leaves(node.right))
```

* The ensemble output no longer depends on the product at all — the
  "product-conditional" part of every tree becomes its own expectation, which
  is the correct notion of "what this tree says when I do not know the
  product".
* Implemented in `src/yuka/trees.py` (`TreeEnsemble(marginalize_f56=True)`),
  so the spec file stays untouched and the two modes are strictly comparable.
* Cost: the product-specific non-linearity is replaced by its mean, which
  shrinks the ensemble's variance and biases TSSUM toward the "average
  product" — expected, and the honest price of product-agnosticism.
* Note: the plain "null_branch" fallback would *not* be equivalent — the F56
  tests carry `ISNULL(F56) → 0`, i.e. a NULL F56 always takes the *else*
  branch, which would silently discard the whole "true" side of 13 291 tests
  and bias the ensemble hard. Marginalisation avoids that.

**Recommendation.** Use `marginalize` when the model is applied to an
instrument with no Chinese-product identity (i.e. essentially all crypto),
and `fixed` only as a *diagnostic*: it lets one check how much of the
ensemble's output is product-driven by re-running with two different
`pid_value`s.

---

## 4. F57 (`BDAYS-ADAYS`) — days to delivery

**Original.** `ADAYS` = absolute day number of the current date,
`BDAYS` = absolute day number of the **first day of the delivery month** of
the dominant contract, so `F57` counts **down to the delivery-month
boundary** (0 on the 1st of the delivery month, negative afterwards if the
delivery month is the current one). It is a *low-frequency phase* feature:
it tells the trees how far the contract is from its delivery event.

**Crypto has no delivery date.** A perpetual swap has no expiry; the
analogous scheduled event is the **funding settlement** (every 8 h on most
venues) or the **calendar boundary** (month/quarter roll). Four strategies
are implemented (`cfg["f57_mode"]`):

| mode | definition | range | comment |
|---|---|---|---|
| `month_end` (**default**) | days from the bar's UTC date to the last day of the current UTC month | 0…30 | the monthly boundary is the universal low-frequency phase marker for perps; sawtooth that resets at month end |
| `month_start` | days from the bar's UTC date to the **first day of the next** UTC month | 1…31 | mirrors the original countdown most closely (it reaches its minimum exactly at the boundary that starts a new period) |
| `quarter_end` | days to the last day of the current UTC quarter | 0…90 | matches the quarterly delivery cycle of many Chinese products |
| `funding` | fractional days (0, 1/3] to the next 8 h funding boundary (00:00/08:00/16:00 UTC) | 0…0.333 | the closest *cash-flow* analogue of a delivery date; on an 1 h grid it degenerates to three levels |
| `fixed` | constant `cfg["f57_value"]` | — | ablation baseline |

**Choice and rationale.** The default is **`month_end`**: a crypto perp's
"expiry" is its monthly (or quarterly) roll, and a month-boundary countdown
preserves the *shape* of the original feature (a monotone countdown that
resets at a period boundary) while staying well defined for any instrument
and any venue. `month_start` is offered for users who want the countdown to
hit its minimum exactly at the boundary (like the original) instead of at the
end of the month.

**Caveat.** The trees were trained on a countdown to a *delivery event* whose
time-scale is 1–3 months and whose consequence (a physical delivery, a
settlement price, a squeeze) is unique to futures. The crypto substitute
therefore carries the *timing* but none of the *economic content*: F57 will
be interpreted by the trees as "how close am I to a big scheduled event",
which in crypto is at best a proxy for funding-cycle position.

---

## 5. F58 / F59 — month-of-year seasonality

The source's `FMON` is the **delivery month** of the dominant contract
(typically 1–3 months in the future, and for a given product it is *almost
constant over time*, only stepping once per contract month). The port uses
the **UTC calendar month** of the bar.

*Difference, quantified.* The original's `FMON` sequence for a single product
is a slow square wave (one step per month, then constant for a year);
the port's is the same square wave shifted by the delivery lag (1–3 months)
and *jittered* by the contract roll (the delivery month advances one month
per roll, so it is not perfectly periodic). Concretely, for a contract with
delivery lag `L` months, `sin(2π·FMON_original/12) = sin(2π·(m+L)/12)` while
the port uses `sin(2π·m/12)`; the two are identical only if `L ≡ 0 (mod 12)`.
Since the seasonal pair `(sin, cos)` is exactly a *phase-shifted clock*, the
mismatch is a pure rotation of the phase circle by `L` months (30° per month
of lag), i.e. the trees' learned "delivery-month seasonality" is applied to
the calendar month with a phase error of `L` months.

*Mitigation.* `cfg["seasonal"] = False` sets F58/F59 to NaN, which makes the
trees take their parsed `null_branch` on those tests — the ensemble then
ignores seasonality entirely (useful as an ablation when the phase error is
too large). A future revision could add a `cfg["f57_lag_months"]`-style
offset that shifts the calendar month by the instrument's typical delivery
lag.

---

## 6. Summary of the deviations

| # | deviation | effect | mitigation |
|---|---|---|---|
| 1 | F56 has no crypto identity | 95 % of the trees are product-conditional | `pid_mode="marginalize"` (default recommendation) |
| 2 | F57 has no delivery date | delivery-phase information is replaced by a calendar/funding countdown | `f57_mode` (4 options, default `month_end`) |
| 3 | F58/F59 use the calendar month, not the delivery month | phase error of `L` months in the seasonal clock | `cfg["seasonal"]=False` ablation |
| 4 | volume units differ (contracts vs. coins/turnover) | F23–F27, F31, F52, F53 are venue-specific in scale | per-venue normalisation before use; the ratios are internally consistent |
| 5 | no session gaps in crypto | F22 is a jump, not an overnight gap | none needed — the feature is well defined |
| 6 | open interest may be unavailable | F28, F29, F31, F50, F51 are NaN | **NaN, never 0**; the trees' parsed `null_branch` handles it |
