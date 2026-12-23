# 01 — Reverse-engineering the yukaCTA TongDaXin formula

Deliverable: a reusable parser (`src/yuka/parse.py`), a deterministic CLI
(`tools/build_spec.py`) and the generated spec (`spec/yuka_model.json`) that
describes the whole `yukaCTA.txt` indicator as a machine-readable model.

## What was parsed

`yukaCTA.txt` is a TongDaXin (通达信) formula exported as one statement per
line. Line length is huge (the tree lines are ~5 KB each), so every tool here
works line-by-line and never prints a whole line.

| Part | Lines | Parsed into |
|---|---|---|
| header / day flag | 1–6 | *(not part of the model spec)* |
| features **F0..F27** | 8–90 | `features[]` — each with its `HR<n>:=` helper + `F<n>:=` definition |
| cross-day series `DC0/DI0/DV0` | 91–93 | *(not part of the model spec)* |
| daily series `DC1..DC120`, `DI1..DI5`, `DV1..DV19` | 94–213 | *(not part of the model spec)* |
| daily returns / vol estimates `DR0..DR19`, `PSUM*`, `QSUM*`, `PV`, `QV`, `CVOL` | 238–269 | *(not part of the model spec)* |
| product id `PID` | 270 | referenced by feature **F56** |
| date helpers `TDATE/TYEAR/TMON/TDAY` | 271–274 | referenced by the `READY` gate |
| contract-roll helpers `YY*/MM*/SY*/SM*`, `FYEAR/FMON`, `ADAYS/BDAYS` | 275–394 | referenced by features **F57** and by `READY` |
| features **F28..F59** | 395–458 | `features[]` |
| `READY` gate | 459 | `head.ready` |
| trees **TM0..TM422** | 460–882 | `trees[]` with `role = "tmsum"` |
| `TMSUM` | 883 | `head.tmsum` |
| trees **TS0..TS942** | 884–1826 | `trees[]` with `role = "tssum"` |
| `TSSUM` | 1827 | `head.tssum` |
| `RSIDE / RCONF / RAW` | 1828–1830 | `head.side` / `head.conf` / `head.raw` |
| `SCORE / SIDE / CONF` outputs | 1832–1834 | `head.output` |

Final counts (asserted by `tools/build_spec.py` and by the test suite):

```
60 features  (F0..F59, no gaps, ids unique)
1366 trees   = 423 TM (TM0..TM422) + 943 TS (TS0..TS942), no gaps
meta.unparsed == []
```

### Feature names

Each feature is preceded by a `// F<id> <name>` comment; that comment is used
verbatim as `name`. The full list is

```
F0 momentum_1        F15 efficiency_16      F30 local_hour_vol16   F45 partial_eff20
F1 momentum_2        F16 atr_ratio          F31 local_volume_oi    F46 prev_vol20
F2 momentum_4        F17 atr_percent        F32 prev_mom3          F47 partial_vol20
F3 momentum_8        F18 range_atr          F33 partial_mom3       F48 prev_vol_ratio
F4 momentum_16       F19 body_atr           F34 prev_mom5          F49 partial_vol_ratio
F5 momentum_32       F20 upper_wick         F35 partial_mom5       F50 prev_oi5
F6 momentum_64       F21 lower_wick         F36 prev_mom20         F51 partial_oi5
F7 mean_reversion_4  F22 gap_atr            F37 partial_mom20      F52 prev_volume_ratio
F8 mean_reversion_16 F23 relative_volume    F38 prev_mom60         F53 partial_volume_ratio
F9 mean_reversion_64 F24 volume_trend       F39 partial_mom60      F54 prev_close_channel20
F10 channel_4        F25 volume_pressure_4  F40 prev_mom120        F55 partial_close_channel20
F11 channel_16       F26 volume_pressure_16 F41 partial_mom120     F56 product_id
F12 channel_64       F27 volume_impulse     F42 prev_eff5          F57 local_delivery_days
F13 trend_fast_slow  F28 local_oi4          F43 partial_eff5       F58 local_delivery_sin
F14 acceleration_4   F29 local_oi16         F44 prev_eff20         F59 local_delivery_cos
```

`features[].expr` is the **raw source text** of the feature. For F0..F27 it
contains two statements separated by a newline — the helper (`HR<n>:=...`) and
the definition (`F<n>:=...`) — because the definition alone references the
helper and would not be self-contained. F28..F59 have a single statement.

## The tree condition grammar

The 1366 "trees" are gradient-boosted trees exported as nested `IFELSE`
expressions. Every internal node of every tree has exactly the shape

```
IFELSE( ISNULL(Fx) , b , <test> )
```

with `b ∈ {0,1}` and `<test>` one of

| source form | parsed as |
|---|---|
| `Fx <= <number>` | `cond` node |
| `(((Fx=v1)+(Fx=v2))+...) > 0` | `in_set` node |
| `<number> >= Fx` (reversed comparison) | `cond` node with the flipped operator |

`b` decides where a NULL/missing feature goes:

* `IFELSE(ISNULL(Fx),1,<test>)` → NULL is *true* → `null_branch = "left"`
* `IFELSE(ISNULL(Fx),0,<test>)` → NULL is *false* → `null_branch = "right"`

The node grammar in the spec is:

```jsonc
{"type": "leaf", "value": 0.0123}
{"type": "cond", "feature": "F36", "op": "<=", "threshold": 1.3864404642412975,
 "null_branch": "left", "left": <node>, "right": <node>}
{"type": "in_set", "feature": "F56", "values": [0, 2, 3, 4],
 "null_branch": "left", "left": <node>, "right": <node>}
```

`left` is the *true* branch, `right` is the *false* branch of the condition.

### Measured structure of the ensemble

| statistic | value |
|---|---|
| `cond` nodes | 71 401 (all with operator `<=`) |
| `in_set` nodes | 13 291 (**all** on `F56`, i.e. the product id) |
| leaf nodes | 86 058 (42 599 negative, 43 459 positive) |
| max tree depth | 20 (TM) / 22 (TS) |
| distinct `(feature, op, threshold)` triples | 11 732 |
| leaf value range | −0.10738 … +0.31557 |
| distinct features used by trees | 60 (every feature is used) |
| `null_branch` split | 52 412 left / 32 280 right |
| in_set size histogram | 1 … 13 product ids per set |

The two heads behave as expected for a boosted ensemble: `TMSUM` (423 trees)
supplies the signed magnitude, `TSSUM` (943 trees) supplies the direction.
`F56` (product id) is special: it is *only* ever tested with the in-set
form (13 291 tests, 0 plain comparisons) — i.e. the model learned
per-product behaviour first — while the most-used plain-comparison feature
is `F57` (5 011 tests).

## How to regenerate

```bash
cd <repo>
/home/da/.cache/venvs/yuka/bin/python tools/build_spec.py          # -> spec/yuka_model.json
/home/da/.cache/venvs/yuka/bin/python src/yuka/test_parse.py       # -> 10/10 tests passed
```

`tools/build_spec.py` takes optional `SOURCE` and `DEST` arguments
(default: `<repo>/yukaCTA.txt` and `<repo>/spec/yuka_model.json`). It exits
non-zero if the id sequences are not exactly F0..F59 / TM0..TM422 /
TS0..TS942, if the counts are wrong, or if anything lands in `meta.unparsed`
(the file is still written, so the failure is inspectable).

Determinism: the writer is a hand-rolled emitter (`yuka.dumps`) that sorts
object keys, keeps number literals **exactly as they appear in the source**
(a `RawNum` wrapper, so `1.3864404642412975` is never re-formatted) and uses
`\n` line endings. Two consecutive builds are byte-identical
(`md5 6c79e00e8bd3232b59cdf4dea76ba031` for the current input).

## Library API

```python
from yuka.parse import (
    parse_formula_text,   # whole file -> spec dict
    parse_expression,     # TDX text  -> raw AST (tuples)
    convert_expression,   # AST       -> node grammar
    parse_tree_body,      # TDX text  -> node grammar
    eval_node,            # node grammar + feature dict -> leaf value
    eval_source_ast,      # raw AST + feature dict -> value (independent path)
    eval_source_expression,
    spec_to_plain,        # spec dict -> plain JSON types (RawNum -> float)
    dumps,                # spec dict -> deterministic JSON text
)
```

`parse.py` has **no import-time side effects** and no third-party dependencies.

## Verification

`src/yuka/test_parse.py` (plain `assert`, no pytest) contains:

1. tokenizer / precedence unit tests,
2. hand-checked trees — a small formula where every branch, the `null_branch`
   of each condition and each leaf value is spelled out by hand and checked
   for 9 different feature vectors (including missing features),
3. a **full cross-check**: every one of the 1366 trees is evaluated twice —
   once by walking the original TDX source AST with an independent evaluator
   (`eval_source_ast`, implemented straight from TDX semantics, not from the
   node grammar) and once by walking the parsed node grammar (`eval_node`) —
   over 12 random feature vectors each (16 392 comparisons), with ~15 % of the
   features randomly missing so the NULL paths are exercised. All agree.

Runtime of the full test: ~18 s (dominated by the cross-check).

## Known limitations

* **Only the model part of the formula is in the spec.** The daily series
  (`DC*`, `DI*`, `DV*`, `DR*`), the vol estimates (`PSUM*`, `QSUM*`, `PV`,
  `QV`, `CVOL`), `PID`, the date helpers and the contract-roll helpers are
  *not* turned into spec entries; they are referenced by the feature
  expressions and by `head.ready` as raw TDX text. Consumers that want to
  re-implement the features in another language have to read
  `features[].expr` and re-derive those helpers themselves.
* **Feature expressions are not evaluated.** `features[].expr` is raw TDX
  source (`MA`, `REF`, `SUM`, `STD`, `INTPART`, `BARSCOUNT`, …). The parser
  only guarantees that the *tree* conditions are understood; feature
  computation is out of scope.
* **The head is descriptive, not executable.** `head.tmsum` / `head.tssum`
  are prose ("sum of TM0..TM422"), `head.side` / `head.conf` / `head.raw`
  are the literal source formulas. Reproducing `SCORE/SIDE/CONF` requires
  summing the tree leaves yourself and applying `REF(...,1)` when `READY`.
* **`meta.unparsed` is currently empty**, but the field is kept so that a
  future source revision that introduces a new condition shape is reported
  instead of silently dropped. Any entry looks like
  `{"kind": "tree|feature|head", "where": "...", "reason": "...", "snippet": "..."}`.
* Only `IFELSE`, `ISNULL`, comparisons, arithmetic, parentheses, numbers and
  feature ids are supported in tree bodies. If a future export uses another
  function (e.g. `BETWEEN`), that tree will land in `meta.unparsed`.
* The 14.6 MB JSON is a single line per node object; `jq` and `json.load`
  handle it fine, but editors that pretty-print the whole file will use a lot
  of memory.
* `parse_features` collects the *last* definition of a feature id if the
  source ever defines the same id twice (and records a duplicate in
  `meta.unparsed`). The current source has no duplicates.
