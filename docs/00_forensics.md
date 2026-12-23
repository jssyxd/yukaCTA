# 00 — Deep semantic forensics of `yukaCTA.txt`

**What this file is, what trained it, and what a careful analyst must know before trusting a
crypto port of it.**

Every number in this report is produced by `tools/probe_formula.py` and is reproducible with the
commands quoted in each section. The full captured output of one run lives in
`docs/forensics_probe_output.txt` (573 lines).

```
cd /home/da/桌面/iflow/yukaCTA/.herd-dispatch/worktrees/forensics
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt all
```

---

## 0. Verdict up front

| Question | Answer |
|---|---|
| What is it? | A **gradient-boosted tree ensemble exported to TongDaXin**, two independently-trained heads (943 direction trees + 423 magnitude trees), over 60 features. It is *not* a hand-written rule set. |
| Is it a "student"? | Yes — the header calls it 学生指标 and states the output is **not** the original strategy's open/close instruction. It is a **distilled classifier**: a teacher strategy's labels were regressed/classified onto 60 features. |
| Is it transferable to crypto as a signal generator? | **No.** 85.4 % (direction head) and 92.1 % (magnitude head) of the leaves sit behind a Chinese-futures **product-id gate** (`F56`). There is no crypto product id. |
| Is it transferable as a *feature template*? | **Yes, partially.** 32 of the 60 features are market-agnostic price/volume/ATR statistics that port cleanly to crypto; 28 are Chinese-futures-specific in construction or conditioning. |
| Is it transferable as a *prior on which features matter*? | **Yes, and this is the main thing it is good for.** The split-frequency ranking is a genuine, measured prior. |
| Biggest single risk | The **`READY` gate may never fire** (§9.1). Verify on the original platform before doing anything else. |

**Recommendation (one line):** do **not** port the trees. Port the **feature definitions**
(F0–F27, F30–F33, F42–F45) as a template, and use the measured split-frequency ranking as a
feature-selection prior for our own model on crypto. See §10 for the full argument and the
evidence that would change it.

---

## 1. Anatomy of the file

`yukaCTA.txt` is a TongDaXin formula: one statement per line, 1835 lines, 7.3 MB (the
`CODELIKE` blocks are megabyte-long lines).

```
$ /home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt layout
  lines: 1836
  F0..F27 definitions                first line: None      (lines 8..90)
  DC0..DC120 daily close series      first line: 91
  DI/DV daily OPI/volume series      first line: 92
  DR/PSUM/PSTD/QSUM/QSTD/PV/QV       first line: 238
  PID (product id)                   first line: 270
  CODELIKE YY/MM/SY/SM blocks        first line: 275
  delivery-day arithmetic            first line: 389
  F28..F59 definitions               first line: 396
  READY gate                         first line: 459
  TM0..TM422 trees                   first line: 460
  TMSUM                              first line: 883
  TS0..TS942 trees                   first line: 884
  TSSUM                              first line: 1827
  RSIDE/RCONF/RAW/SCORE              first line: 1828
  trees parsed: TS=943 TM=423
  unrecognised condition shapes: 0
```

The header (lines 1–4) is the author's own statement of intent and is quoted verbatim in §9:

```
// 普通期货通60分钟学生指标输入。仅本合约行情与本合约跨日数据。
// 必须使用真实交割合约；输出使用上一根已完成K线，不是开平仓指令。
// MANYY/MANMM 默认0自动识别；新合约不能识别时填实际交割年/月。
```
*(“Ordinary-futures 60-minute student-indicator input. Only this contract's quotes and this
contract's cross-day data. You must use the real delivery contract; the output uses the previous
completed bar and is not an open/close instruction. MANYY/MANMM default to 0 = auto-detect; if a
new contract cannot be recognised, fill in the actual delivery year/month.”)*

The readout chain is short and unambiguous:

```
READY := ((BARTYPE=1 AND BARINTERVAL=60) OR (BARTYPE=2 AND BARINTERVAL=1))
         AND BARSCOUNT(C)>=80 AND PID>=0 AND FYEAR>=2000 AND FMON>=1 AND FMON<=12;
RSIDE  := IFELSE(TSSUM>=0,1,-1);
RCONF  := EXP(MAX(-8,MIN(8,TMSUM)));
RAW    := RSIDE*RCONF;
SCORE  : IFELSE(READY,REF(RAW,1),NULL);
SIDE   : IFELSE(READY,REF(RSIDE,1),NULL),NODRAW;
CONF   : IFELSE(READY,REF(RCONF,1),NULL),NODRAW;
```

So: **two independent sums, one sign, one exponential.** `SIDE` is ±1. `CONF` ∈ (e⁻⁸, e⁸] =
(0.000335, 2981). The published value is the *previous completed bar's* readout.

---

## 2. Q1 — What is the upstream model?

### 2.1 The shape of the thing

```
$ ... probe_formula.py --formula yukaCTA.txt trees
-- TS: direction head (TSSUM)
  trees                 : 943
  depth  min/med/max    : 9 / 13 / 22
  split nodes  min/med/max : 62 / 62 / 62
  leaves      min/med/max : 63 / 63 / 63
  total leaves           : 59409
  leaf sign  + / - / 0   : 29613 / 29796 / 0
  |leaf| p05/p25/p50/p75/p95/max : 0.00104398 / 0.00658631 / 0.0132421 / 0.0210578 / 0.0337867 / 0.315575
  sum of all leaf values : -19.713285
  mean |leaf|            : 0.0150066
-- TM: confidence head (TMSUM)
  trees                 : 423
  depth  min/med/max    : 9 / 12 / 20
  split nodes  min/med/max : 62 / 62 / 62
  leaves      min/med/max : 63 / 63 / 63
  total leaves           : 26649
  leaf sign  + / - / 0   : 13846 / 12803 / 0
  |leaf| p05/p25/p50/p75/p95/max : 0.000270632 / 0.0018129 / 0.00458333 / 0.0091813 / 0.0200247 / 0.0740634
  sum of all leaf values : 26.061858
  mean |leaf|            : 0.00667049
```

**Two heads, confirmed.** 943 trees sum into `TSSUM` whose *sign* is the direction; 423 trees sum
into `TMSUM` which is exponentiated into a confidence. They are **different ensembles**: different
tree counts, different depth histograms, different leaf-magnitude distributions (TS median |leaf|
0.0132 vs TM 0.0046 — a 2.9× ratio), different per-feature split mixes, and — decisively —
different leaf-sum trajectories (§2.4). The two heads were trained **separately**, not as one
multi-output model.

**Every single tree has exactly 62 splits and 63 leaves.** All 1366 of them.

```
$ ... probe_formula.py --formula yukaCTA.txt structure
-- TS
  splits-per-tree histogram : {62: 943}
  leaves-per-tree histogram : {63: 943}
  distinct leaf values overall: 59409 over 59409 leaves (0 leaves reuse an already-seen value)
  sibling leaf pairs with identical value (merge evidence): 0
-- TM
  splits-per-tree histogram : {62: 423}
  leaves-per-tree histogram : {63: 423}
  distinct leaf values overall: 26649 over 26649 leaves (0 leaves reuse an already-seen value)
  sibling leaf pairs with identical value (merge evidence): 0
```

This is a hard structural invariant, and it rules out several hypotheses at once:

* **Not XGBoost/CatBoost level-wise growth.** A level-wise tree of depth 6 has 64 leaves and every
  leaf at depth 6. Here leaf depths run 1…22 (TS) and 1…20 (TM), with a broad mode at depth 7–9.
  This is **leaf-wise (best-first) growth** — the LightGBM / sklearn `max_leaf_nodes` behaviour.
* **Not random trees.** Every internal node has both children (62 splits → 63 leaves is the
  arithmetic of a *full* binary tree), and no leaf value is ever repeated anywhere in the
  ensemble (0/59 409 and 0/26 649 reuses) and no sibling pair shares a value. A synthetic or
  templated generator would show reuse; a fitted model will not.
* **63 leaves, not 64.** A `num_leaves=64` / `max_leaf_nodes=64` budget would give 64 leaves. The
  export has 63 = 2⁶−1, and the "one node could not be split" explanation is *not* available
  because it happens in 1366/1366 trees. So either the budget was 63, or the export merged one
  leaf per tree — but the sibling-duplicate count is 0, so nothing was merged. **The budget was
  63.** (Why 63 and not 64 is the single most stubborn unexplained detail; see §12.)

### 2.2 The candidate-threshold grid — the `.5` clue, resolved

This is where the brief's `.5` observation becomes decisive.

```
$ ... probe_formula.py --formula yukaCTA.txt thresholds
-- TS: 50147 numeric thresholds over 59 features
  on a k+0.5 lattice point : 13708 / 50147 = 27.34%
  quantised-feature thresholds: 13707/15108 = 90.73% on k+0.5
  continuous-feature thresholds: 1/35039 = 0.00% on k+0.5
-- TM: 21254 numeric thresholds over 59 features
  on a k+0.5 lattice point : 5194 / 21254 = 24.44%
  quantised-feature thresholds: 5194/5680 = 91.44% on k+0.5
  continuous-feature thresholds: 0/15574 = 0.00% on k+0.5
```

* **Quantised features** (F0–F27, integer-valued by construction; F57, integer days): ~91 % of
  thresholds sit exactly on a `k + 0.5` lattice point.
* **Continuous features** (F28+, F30–F55, F58/F59): **0.00 %** do.

That is exactly what you get from **splitting an integer-valued feature at the midpoint between
two adjacent observed integer values**: `(a+b)/2` with integers `a`,`b` is a half-integer when
`a+b` is odd and an integer when `a+b` is even. Both appear (F17's grid contains `1732.5`,
`18807.0`, `20180.5`, …), and the 9–20 % of *integer* lattice points is exactly the parity
signature of that rule.

And the artefacts confirm it numerically: `F17<=28143.500000000004` is `28143.5` plus one ULP,
and `F13<=-21908.499999999996` is `-21908.5` minus one ULP — the floating-point signature of a
midpoint computed as `(a+b)/2` on values that were themselves derived by arithmetic.

**But the thresholds are not per-node.** They come from a **single fixed grid per feature**,
shared by every tree of both heads:

```
$ ... probe_formula.py --formula yukaCTA.txt grid
  F46    prev_vol20        251   238     237    252    0.0033883375    0.046689457
  F38    prev_mom60        247   226     220    251   -1.9862295     2.5968980
  F32    prev_mom3         241   230     222    249   ...
  F57    local_delivery_days 226  219     213    232         15.5          256.5
  F17    atr_percent       250   217     214    252         1732.5       23565.5
  F53    partial_volume_ratio 243  145   142    246        0.010803873   11.439524
  F54    prev_close_channel20 219  133   115    237           1e-35     0.99969021
```

* **≤ ~253 distinct candidate thresholds per feature.** That is the classic `max_bin = 255`
  quantile-binning budget (LightGBM default; sklearn `max_bins` default is 255).
* **The grid is shared between the heads.** For the heavily-used features the TS grid and the TM
  grid are *nearly the same set*: F46 shares 237 of a 252-value union (94 %), F32 89 %, F39 88 %,
  F47 87 %, F38 87 %, F46/F47/F38/F39/F17/F57 all ≥ 87 %. For F46 the first twelve grid values are
  **byte-identical** between the heads. Two separately-trained models do not independently
  rediscover the same 250 thresholds; they share **one bin mapper computed once on one training
  sample**.
* **The grid is an equal-frequency (quantile) grid**, not a uniform-in-value grid. The gap
  profile of the union grid is a smooth unimodal density estimate:

```
    F46   mean gap  head= 0.000137318  mid= 6.22263e-05  tail= 0.00089778   head/mid= 2.21  tail/mid= 14.43
    F38   mean gap  head= 0.0427774    mid= 0.0103947    tail= 0.0707121    head/mid= 4.12  tail/mid=  6.80
    F44   mean gap  head= 0.0131918    mid= 0.00348605   tail= 0.0133201    head/mid= 3.78  tail/mid=  3.82
    F32   mean gap  head= 0.0642155    mid= 0.0095196    tail= 0.0640311    head/mid= 6.75  tail/mid=  6.73
```

  A uniform grid would give flat gaps; these shrink toward the mode and blow up in the tails.

**Therefore the upstream is a binned, leaf-wise GBDT over a ≤255-bin quantile discretisation of
the 60 features, with `F56` declared as a categorical feature.** This is the LightGBM /
sklearn-`HistGradientBoosting` family, not XGBoost, not a hand-written rule engine.

### 2.3 The categorical feature is a *set* split, not an ordered threshold

`F56` is never compared numerically. It is always tested as a **membership set**:

```
IFELSE(IFELSE(ISNULL(F56),0,((((((F56=7)+(F56=8))+((F56=9)+((F56=10)+(F56=12))))
   +(((F56=13)+((F56=14)+(F56=17)))+((F56=18)+((F56=20)+(F56=24))))))>0), ...)
```

13 291 such `in_set` nodes; 9 406 *distinct* product sets; set sizes 1…13 products. Set-valued
categorical splits are the signature of a library that bins categoricals into bitsets
(`sklearn`'s tree `max_bins` categorical path, LightGBM's categorical handling) — not of an
ordered `<=` split, and not of XGBoost's default one-vs-rest numeric encoding.

### 2.4 The boosting trajectory — two different training runs

```
$ ... probe_formula.py --formula yukaCTA.txt structure
-- TS
  per-tree leaf-sum: min=-0.655852 max=15.7097 mean=-0.0209049 sd=0.521183
  tree 0 leaf-sum = 15.7097   tree 1..9 leaf-sums = -0.2621, -0.3302, -0.6559, -0.2715, -0.2313, -0.3402, -0.343, -0.4038, -0.342
  per-tree median |leaf|: first 5 = [0.251289, 0.032214, 0.028781, 0.028764, 0.029701]
                       last 5 = [0.008874, 0.011767, 0.012574, 0.012796, 0.013878]
  tree 0 leaf signs: pos=63 neg=0 min=0.17798 max=0.315575 mean=0.24936
  trees with all-positive leaves: 1; all-negative: 0
-- TM
  per-tree leaf-sum: min=-0.142152 max=0.629429 mean=0.061612 sd=0.125366
  tree 0 leaf-sum = 0.62327   tree 1..9 leaf-sums = 0.5863, 0.5821, 0.6294, 0.5677, 0.5443, 0.4458, 0.5731, 0.5174, 0.4775
  per-tree median |leaf|: first 5 = [0.011507, 0.010372, 0.010303, 0.011028, 0.009006]
                       last 5 = [0.004848, 0.003193, 0.004003, 0.003947, 0.00418]
  tree 0 leaf signs: pos=40 neg=23 min=-0.0401239 max=0.0657516 mean=0.00989318
```

* **TS tree 0 is a pure intercept tree.** All 63 leaves are positive, tightly clustered around
  0.2494 (0.178…0.3156). This is the classic first boosting stage: every region of feature space
  is still majority-positive, so the tree encodes the prior and nothing else. Its leaf sum,
  +15.71, is **61× the magnitude of any other tree's leaf sum** — i.e. it is an *offset*, not a
  correction. **This is why `SIDE` is `sign(TSSUM)` and not `sign(TSSUM − const)`: the constant is
  baked into tree 0.**
* **TS trees 1…9 all have *negative* leaf sums** (−0.23 … −0.66). So the ensemble is not
  "positive prior + symmetric noise"; the early correction rounds push the *net* margin down
  before the later rounds rebalance it.
* **TM has no intercept tree.** Tree 0 already has mixed signs (40 positive / 23 negative) and a
  leaf sum of only 0.623. The TM head is a **regression on a positive target** (an edge /
  confidence magnitude), not a classifier.
* Both heads show the classic **decay**: TS median |leaf| falls 0.251 → 0.029 → 0.013; TM
  per-tree leaf-sum falls 0.62 → 0.05 over 423 rounds.

**So the two heads are: (a) a binary classifier on "direction", read out by sign; and (b) a
regressor on a magnitude/confidence, read out through `exp()`.** That is a two-headed
(distillation) GBDT, exactly as the header's "学生指标" claims.

### 2.5 What the *teacher* was — and what the student is not

The header says three things that constrain the interpretation:

1. **"学生指标" (student indicator).** This is a *model*, trained on labels derived from some
   other (teacher) strategy. The teacher is not in this file.
2. **"输出使用上一根已完成K线，不是开平仓指令"** — the output is the previous completed bar's
   readout and **is not the teacher's open/close instruction.** So `SIDE` is a *prediction*, not
   a trade. Anyone reading `SIDE=+1` as "go long" is mis-reading it: it is the model's opinion
   about the teacher's future action.
3. **"必须使用真实交割合约"** — you must chart the *actual delivery contract*, not a continuous
   index. There is no roll logic in the model; the contract identity is an input feature.

The practical consequence: **the export is a supervised model of a supervised model.** Its
out-of-sample behaviour is that of a distillation student, and it will have *at best* the
teacher's skill, minus the distillation loss, minus the 60-minute sampling loss.

### 2.6 The readout dynamics — is `CONF` meaningful?

```
$ ... probe_formula.py --formula yukaCTA.txt readout
-- TS (TSSUM)
  per-tree max sum (upper bound) : 34.707
  per-tree min sum (lower bound) : -38.109
  random-leaf model: E[TSSUM]=-0.312909  sd=0.555781
-- TM (TMSUM)
  per-tree max sum (upper bound) : 10.6854
  per-tree min sum (lower bound) : -9.72032
  random-leaf model: E[TMSUM]=0.41368  sd=0.192711
  P(TMSUM >= 0) under the model = 0.9841
  clamp floor EXP(-8) = 0.000335463   ceiling EXP(+8) = 2980.96
```

The `EXP(MAX(-8,MIN(8,...)))` clamp is **reachable** in both directions (TMSUM ∈ [−9.72, +10.69]),
so `CONF` has a genuine dynamic range and is not a constant. But the *typical* magnitude under a
uniform-random-path model is `TMSUM ≈ 0.41 ± 0.19`, i.e. `CONF ≈ 1.5`, i.e. **the confidence
number is on the order of 1, not 0…1**. Two consequences for the port:

* `CONF` must **not** be read as a probability in [0,1]. It is `exp(log-confidence)`.
* `SCORE = RSIDE × RCONF` has magnitude ~1–3, not ~0–1.

**Weakest link in this section:** the random-path model assumes leaves are reached uniformly.
In a fitted GBDT they are not — the model *chooses* paths that make the sum meaningful. So
`E[TSSUM] = −0.31` and `E[TMSUM] = +0.41` are **not** estimates of the model's real output
distribution; they only bound the scale. The honest statement is: `TSSUM` and `TMSUM` are sums of
423–943 fitted corrections, and their realised distributions are properties of the *training
sample*, not of the file. The port must measure them on crypto data; it cannot read them off the
export.

---

## 3. Q2 — How were the features scaled?

**There is no z-scoring anywhere.** This is worth stating plainly because the brief assumed
"z-score against what sample?": the question does not arise.

```
$ ... probe_formula.py --formula yukaCTA.txt scaling
  integer-quantised (INTPART(x*10000), clip [-20,20] then *10000): 28
    ['F0', ..., 'F27']
  not quantised: 32
    ['F28', ..., 'F59']
```

Two families:

**(a) F0–F27 — integer-quantised, clipped.** Each has a helper `HR<n>` and a quantiser:

```
HR0 :=MAX(-20,MIN(20,((C-REF(C,1))/MAX((MA(MAX((H-L),MAX(ABS((H-REF(C,1))),ABS((L-REF(C,1))))),14)*1),0.00000001))));
F0  :=IFELSE(HR0>=0,INTPART(HR0*10000+0.5),-INTPART(-HR0*10000+0.5));
```

The clip `MAX(-20, MIN(20, ·))` is applied **before** the ×10000 quantisation, so
`F0 ∈ [−200000, +200000]` and the raw value is truncated to a resolution of 1e-4. Note the
quantiser is *round-half-away-from-zero*, not truncation, despite the `INTPART` name. All 28
int-quantised features are **dimensionless ratios** (price / ATR, position in channel, volume
ratio …) except F23/F24/F27 which are volume ratios — i.e. **already scale-free**, which is why
no z-score was needed.

**(b) F28–F59 — raw, unquantised, unnormalised.** These are ratios too (`F28 = OPI/REF(OPI,4)-1`,
`F31 = VOL/OPI`, `F46 = PV`), plus the three categorical/seasonal features `F56` (product id),
`F57` (days to delivery) and `F58`/`F59` (sin/cos of the delivery month).

**Effect of the integer quantisation on threshold placement — this is the important part.**
Quantisation is not a cosmetic detail; it *is* the threshold grid for F0–F27:

* The grid for F0–F27 lies on the `k+0.5` lattice (91 % of thresholds). Since the feature is an
  integer, `F0 <= 28143.5` is **exactly equivalent** to `F0 <= 28143`. The `+0.5` is a
  *disambiguator for `<=` vs `<`*, not a real cut-point. A port that implements the cut as
  `F0 <= 28143` is faithful; a port that implements `F0 < 28143.5` is **not** (it would send
  `F0 == 28143` down the wrong branch).
* It also means the effective resolution of those features is 1e-4 of the underlying ratio, and
  that features whose natural range is narrow (e.g. F17's ATR% in [0, 2.36]) are represented with
  only ~23 000 usable levels.
* **Do not re-quantise in the port with a different rounding rule.** Use
  `sign(x)·floor(|x|·10000 + 0.5)`, exactly as written.

**One subtlety about the clip.** Because `HR<n>` is clipped to ±20 *before* quantisation, every
quantised feature saturates at ±200000. The observed grid maxima are far inside that
(F17 max grid value 23565 = 2.36 % ATR; F13 max 37229 = 3.72 %; F9 max 83478 = 8.35 %), i.e. **the
clip never binds in the training sample**. It only protects against pathological bars.

---

## 4. Q3 — What is `PID` (F56) doing? **This is the headline finding.**

```
$ ... probe_formula.py --formula yukaCTA.txt pid
  PID table (26 products):
    F56=  0 -> AG    F56=  7 -> FG    F56= 14 -> M     F56= 21 -> SC
    F56=  1 -> AL    F56=  8 -> HC    F56= 15 -> MA    F56= 22 -> SR
    F56=  2 -> AU    F56=  9 -> I     F56= 16 -> NI    F56= 23 -> TA
    F56=  3 -> BU    F56= 10 -> IC    F56= 17 -> P     F56= 24 -> Y
    F56=  4 -> C     F56= 11 -> IF    F56= 18 -> RB    F56= 25 -> ZN
    F56=  5 -> CF    F56= 12 -> J     F56= 19 -> RU
    F56=  6 -> CU    F56= 13 -> JM    F56= 20 -> SA
-- TS
  trees                       : 943
  trees containing an F56 gate: 898 (95.23%)
  F56 split nodes             : 8319
  leaves                      : 59409
  leaves behind an F56 gate   : 50715 (85.37%)
  |leaf| mass                 : 891.528
  |leaf| mass behind F56 gate : 764.281 (85.73%)
  distinct F56 sets used      : 6028
-- TM
  trees                       : 423
  trees containing an F56 gate: 405 (95.74%)
  F56 split nodes             : 4972
  leaves                      : 26649
  leaves behind an F56 gate   : 24554 (92.14%)
  |leaf| mass                 : 177.762
  |leaf| mass behind F56 gate : 165.511 (93.11%)
  distinct F56 sets used      : 3620
  8 most common F56 gate sets (TS):
      x  90  {I}
      x  68  {M}
      x  60  {MA,RU}
      x  23  {MA}
      x  22  {AG,AU,RU}
      x  18  {C}
      x  17  {I,IC,IF}
      x  16  {M,Y}
```

### The number the captain needs

> **85.4 % of the direction head's leaves and 92.1 % of the confidence head's leaves are behind a
> Chinese-futures product-id gate. 95 % of trees in each head contain at least one such gate.
> The |leaf|-weighted figures are 85.7 % and 93.1 %.**

### Why this kills a direct crypto transplant

The gates are *not* coarse "commodities vs metals" partitions. They are **6028 distinct product
sets in the direction head alone**, sizes 1…13, and **all 26 products appear in gates**
(no product is ever left unconditional). The most common gate is the *singleton* `{I}` (iron ore)
appearing 90 times, followed by `{M}` (soymeal) 68 times, `{MA,RU}` 60 times. These are
*product-specific* conditions learned from product-specific behaviour (iron ore and soymeal have
completely different carry/roll/limit dynamics from copper or PTA).

**A crypto port has no `PID`.** Options and their consequences:

| Port strategy | Consequence |
|---|---|
| Map every crypto symbol to a single constant `F56` | ≥85 % of the leaf mass is either unreachable or pinned to one branch. The result is *not* "a crypto version of the model"; it is an arbitrary 15 %-slice of a Chinese-futures model, re-weighted by leaf mass in a way that has nothing to do with crypto. **Garbage.** |
| Map each crypto symbol to its nearest Chinese commodity (e.g. BTC→none, ETH→none) | Arbitrary, and crypto has no analogue for ~15 of the 26 products (including both index-futures legs IC/IF). |
| Drop the F56 splits and re-fit the trees on crypto data | This is *not* a port of the model; it is a new model that inherits the tree structure. The gate structure was *learned*, so dropping it deletes most of what was learned. |

The honest statement: **the export is a 26-product conditional model of the Chinese commodity
futures market.** Its transferability to crypto is not "low" — it is *categorically zero* unless
you re-fit.

### The product table (for the port's `crypto_feature_map.md`)

`PID` is built from `CODELIKE('XX')` string matching, in this order (note: **C, I, J, M, P, Y are
checked *last***, because `C` also matches `CF`, `I` also matches `IC`, `J` also matches `JM`,
`M` also matches `MA`):

```
AG→0 AL→1 AU→2 BU→3 CF→5 CU→6 FG→7 HC→8 IC→10 IF→11 JM→13 MA→15 NI→16
RB→18 RU→19 SA→20 SC→21 SR→22 TA→23 ZN→25     (first pass)
C→4 I→9 J→12 M→14 P→17 Y→24                 (second pass)
otherwise → -1
```

`F56 = -1` is *not* NULL — it is a legal value that fails every set test. `READY` requires
`PID >= 0`, so an unrecognised product makes the whole indicator output `NULL`.

**Notable absences** (i.e. products the author did not support): `D` (DCE), `PP`, `L` (PVC),
`V`, `EG`, `EB`, `PG`, `LH` (live hog), `JD`, `FB`, `BB`, `PK`, `RI`, `LR`, `SF`, `SM` (ferroalloy
— note `SM` is used as a *variable prefix* in this file, not a product), `AP`, `CJ`, `UR`, `SF`.
`SC` (Shanghai INE crude oil) *is* present, so the training sample must post-date March 2018.

---

## 5. Q4 — What is `F57` (days to delivery) doing?

```
$ ... probe_formula.py --formula yukaCTA.txt delivery
-- TS
  trees with an F57 split : 843 (89.40%), 3088 split nodes (5.28% of all splits)
  F58 splits: 1092   F59 splits: 1262
  distinct F57 thresholds: 226
-- TM
  trees with an F57 split : 388 (91.73%), 1923 split nodes (7.33% of all splits)
  F58 splits: 496   F59 splits: 597
  distinct F57 thresholds: 219
```

(cross-check with the `tdx-parse` worker: **F57 = 5 011 tests total** = 3 088 + 1 923 ✓)

### Semantics

```
ADAYS := AERA*146097 + AYOE*365 + FLOOR(AYOE/4) - FLOOR(AYOE/100) + FLOOR((153*AMP+2)/5) + TDAY-1;
BDAYS := BERA*146097 + BYOE*365 + FLOOR(BYOE/4) - FLOOR(BYOE/100) + FLOOR((153*BMP+2)/5) + 1-1;
F57   := BDAYS - ADAYS;
```

with `AY = TYEAR - (TMON<=2 ? 1 : 0)` (a March-to-February "year"), and `AMP = TMON + (TMON>2 ?
-3 : 9)` — a civil-from-March calendar. `BDAYS` is the same computation applied to `FYEAR`/`FMON`
(the delivery year/month of *this contract*). So:

> **F57 = the number of calendar days from the current bar's date to the delivery date of the
> contract being charted.** Positive before delivery, zero on it, negative after.

### Role

`F57` is the **roll/carry calendar**. It is the single most-used *plain-comparison* feature in
the whole ensemble (5 011 tests, more than any other feature), and it is used in ~90 % of trees in
both heads. It appears in the grid only as half-integers from **15.5 to 256.5** (TS) / **16.5 to
253.5** (TM) — i.e. the training sample's days-to-delivery spans roughly **16 to 256 days**, and
nothing below 16 days. The model therefore has a "near-delivery" regime (last ~2 weeks before
delivery) that it treats distinctly — consistent with Chinese commodity futures' delivery-month
price distortions, margin changes and the fact that liquidity concentrates before delivery.

**`F58`/`F59` are the seasonality encoding**:

```
F58 := IFELSE(FMON=1, 0.49999999999999994, IFELSE(FMON=2, 0.8660254037844386, IFELSE(FMON=3, 1.0, ...)))
F59 := IFELSE(FMON=1, 0.8660254037844387, IFELSE(FMON=2, 0.5000000000000001, ...))
```

`F58 = sin(2π·FMON/12)`, `F59 = cos(2π·FMON/12)` for the *delivery month* of the charted
contract. The literal `0.8660254037844386` / `0.8660254037844387` pair shows the two were
computed as `sin`/`cos` of a float, in the two possible orders. The grid for F58 has 6 distinct
values and F59 has 7 — exactly the 6 distinct values of sin/cos over 12 integer months (the 7th
is `−0.0` vs `0.0` for F59).

**Consequence for the crypto port:** `F57` and `F58`/`F59` are *contract-lifecycle* features.
Crypto has perpetual contracts (or, at best, dated quarterly expiries with completely different
delivery conventions). A crypto port must either (a) drop them, (b) re-define them against a
synthetic "days to expiry" of the venue's dated futures, or (c) — most honestly — re-define them
as *time-to-next-funding* for perpetuals, which is a **different quantity with a different
scale**. Option (c) silently rescales a feature whose thresholds were fitted on a 16…256-day
range: a 30-day crypto perpetual funding cycle would sit at F57 ≈ 30, deep inside the fitted
grid, where the Chinese model expects "one month before a quarterly delivery". These are not
interchangeable.

---

## 6. Q5 — What is the training sample period?

**Short answer: it cannot be read off the file, and the brief's inference method is wrong. Here is
what can and cannot be established.**

### 6.1 What the contract-code list actually says

```
$ ... probe_formula.py --formula yukaCTA.txt contracts
  distinct 4-digit codes: 1696   distinct 3-digit codes: 1696
  3-digit validity windows (TYEAR guards): [(2016, 2019), (2017, 2020), (2018, 2021),
     (2019, 2022), (2020, 2023), (2021, 2024), (2022, 2025), (2023, 2026), (2024, 2027),
     (2025, 2028)]
  per-symbol delivery coverage (4-digit codes, first..last delivery month):
    AG   2019-06 .. 2028-12  (60 codes)      I     2019-05 .. 2028-12  (65 codes)
    AL   2019-05 .. 2028-12  (65 codes)      IC    2019-06 .. 2028-12  (71 codes)
    AU   2019-06 .. 2028-12  (60 codes)      IF    2019-06 .. 2028-12  (71 codes)
    BU   2019-06 .. 2028-12  (66 codes)      J     2019-05 .. 2028-12  (65 codes)
    C    2019-05 .. 2028-12  (65 codes)      JM    2019-05 .. 2028-12  (65 codes)
    CF   2019-05 .. 2028-12  (65 codes)      M     2019-05 .. 2028-12  (65 codes)
    CU   2019-05 .. 2028-12  (65 codes)      MA    2019-05 .. 2028-12  (65 codes)
    FG   2019-05 .. 2028-12  (65 codes)      NI    2019-05 .. 2028-12  (65 codes)
    HC   2019-05 .. 2028-12  (65 codes)      P     2019-05 .. 2028-12  (65 codes)
    RB   2019-05 .. 2028-12  (65 codes)      RU    2019-05 .. 2028-12  (65 codes)
    SA   2020-05 .. 2028-12  (62 codes)      SC    2019-06 .. 2028-12  (71 codes)
    SR   2019-05 .. 2028-12  (65 codes)      TA    2019-05 .. 2028-12  (65 codes)
    Y    2019-05 .. 2028-12  (65 codes)      ZN    2019-05 .. 2028-12  (65 codes)
  4-digit implied delivery months: 2019-05 .. 2028-12  (n=1696)
  3-digit implied delivery months: 2019-05 .. 2028-12  (n=1696)
  symbols with both generations   : [all 26]
  all symbols (26): AG AL AU BU C CF CU FG HC I IC IF J JM M MA NI P RB RU SA SC SR TA Y ZN
```

The brief said the `SY*`/`SM*` fallback "handles 2016-2019 contracts (3-digit codes like
`AG906`)". **That is only one of ten windows.** The formula contains **ten** distinct
`TYEAR>=A AND TYEAR<=B` guard windows, one per year-rotation, covering 2016 → 2028, appearing
3 392 times in the source.

The important structural fact, which the brief's framing misses: **the two code generations
cover the *same* delivery calendar.** The 4-digit codes (`AL1905`) and the 3-digit codes
(`AL905`) are two *naming conventions* for the same delivery months — Chinese futures used
3-digit codes for contracts listed before 2019 and 4-digit codes from 2019 on. Both sets run
**2019-05 → 2028-12**; the `TYEAR` guard exists because a 3-digit code is ambiguous across
decades (`'906'` means 2019-06 inside the window 2016–2019, 2020-06 inside 2017–2020, and so
on for ten rotations).

Two consequences:

* The author's **coverage intent** is: *every listed contract of these 26 products with a
  delivery month between 2019-05 and 2028-12*, under either naming convention. Contracts
  delivered before 2019-05 are **not** supported.
* `SA` (soda ash) is the one product whose coverage starts later, at **2020-05** — matching the
  fact that SA was only listed on Zhengzhou Exchange in August 2020. `SC` (INE crude) starts at
  2019-06 (INE listed March 2018). By contrast `TA`/`P` coverage starts at 2019-05 even though
  PTA and palm oil were only listed in 2020 — so **the code list is machine-generated
  (product × delivery month over the calendar), not a record of which contracts actually
  existed.** Do not read it as a trading history.

### 6.2 What that does and does not tell us

* It tells us the **coverage intent**: the author wanted the indicator to work on any listed
  contract of those 26 products from 2019-05 to 2028-12, plus 3-digit codes back to 2016.
* Chinese futures contracts are listed roughly 1–3 years ahead, so **codes up to 2812 imply the
  export was authored around 2024–2025**. (Confidence: high, ±1 year.)
* It does **not** tell us the training window. The contract list is the *input-domain* the author
  wanted covered, not the sample the model was fitted on.

### 6.3 The best available evidence about the training sample

Three independent lines:

1. **Product coverage.** The model has learned per-product gates over all 26 products, including
   `SC` (Shanghai INE crude, listed 2018-03) and `SA` (soda ash, listed 2020-08). So the sample
   spans **at least 2020-08**, and — because the coverage list starts at delivery month
   2019-05, whose contracts were listed around mid-2018 — **at least mid-2018**.
2. **Feature ranges.** The quantile grid brackets the training sample's observed feature range:
   * `F46` (daily vol) ∈ **[0.00339, 0.04669]** → daily return-std from 0.34 % to 4.67 %.
   * `F47` (partial daily vol) ∈ [0.00337, 0.04636].
   * `F38` (60-day vol-normalised momentum) ∈ [−2.18, +3.28] → the largest 60-day move in the
     sample was ~2.6 σ.
   * `F44` (20-day efficiency ratio) ∈ [−0.670, +0.726] — note **efficiency ratios should be in
     [−1, +1]**; F44's lower bound of −0.67 confirms the training sample contained strongly
     trending periods *and* that the value is a signed ratio.
   * `F23` (relative volume) ∈ [0.0014, 6.648]× the 20-bar average volume; `F53` (partial volume
     ratio) up to **11.44×** the 20-day average; `F52` (prev volume ratio) up to 3.97×;
     `F50` (5-day OPI change) from −52.5 % to +107 %; `F31` (volume/OPI turnover) from 6.5e−05 to
     2.14.
   * `F16` (ATR ratio MA4/MA32) ∈ [0.486, 1.974]; `F54`/`F55` (20-day close channel) ∈ [~0, 1]
     with the lowest grid edge at **1e-35** — i.e. "close is at the 20-day extreme" *is* a fitted
     cut-point.
   * The absence of extreme vol (no grid point above 4.7 % daily) argues the sample **excludes the
     2015 Chinese commodity crash** (when daily vols hit 8–10 %).
3. **Days-to-delivery coverage**: F57 spans 16…256 days.

### 6.4 Best estimate and its confidence

> **Best estimate: the training sample is Chinese commodity-futures 60-minute bars, roughly
> mid-2018 → 2024/2025 (≈ 6 years), across the 26 listed products (plus the two index futures
> IC/IF), restricted to contracts whose delivery month falls in 2019-05 … 2028-12.**
>
> *Confidence on the *ordering* and *shape*: **high**. The sample must include the 2016–2019
> contracts (the 3-digit families exist for a reason) *and* the 2019+ series; it must include
> `SC` (2018+) and `P`/`TA` (2020+); it must exclude the 2015 vol regime.
> *Confidence on the *exact* dates*: **low** (I would not defend a specific month).
> *Confidence that the sample is "the last N years before the export": **medium**.

**Weakest link:** the grid ranges are *bounds*, not distributions. A 4.67 % daily-vol ceiling is
consistent with "the sample excludes 2015" but also with "the sample is 2021–2024, when vols were
low". I cannot separate those without the training data.

**A better estimator exists and is cheap:** the 255-point grid *is* an empirical quantile
estimate of every feature in the training sample. If the crypto-port team can obtain the
teacher's training sample (or any Chinese-futures history over the candidate window), they can
**re-fit the grid by maximum likelihood** and pin the window. Failing that, §10's recommendation
means we do not need the window.

---

## 7. Q6 — The `DC0..DC120` daily series: exact semantics

Source (lines 91, 94):

```
DC0:="DAY$1$CLOSE";
DC1:=VALUEWHEN(ND,REF(DC0,1));
DC2:=VALUEWHEN(ND,REF(DC1,1));
...
DC120:=VALUEWHEN(ND,REF(DC119,1));
```

with `ND:=DATE1<>REF(DATE1,1);` — true on the **first bar of a new trading day**.

### The invariant

> **`DC_k` = the close of the trading day that is `k+1` trading days before the current trading
> day `T`.**
>
> Equivalently: `DC0` = the most recent **completed** trading day's close; `DC1` = the one before
> it; …; `DC120` = the 121st most recent completed day.

### Derivation (no off-by-one)

* `DAY$1$CLOSE` on an intraday bar of day `T` evaluates to the close of the **last completed**
  trading day, `T−1`. (`$1` = "one period back" from the current day; the current day's daily bar
  is still forming, so it is not returned.)
* `DC1 := VALUEWHEN(ND, REF(DC0,1))` — `VALUEWHEN(X,Y)` = the value of `Y` at the most recent
  bar where `X` was true. `ND` is true on the first bar of day `T`; `REF(DC0,1)` there is `DC0`
  evaluated at the **last bar of day `T−1`**, where `DAY$1$CLOSE` = the close of day `T−2`.
  Hence `DC1` = close of `T−2`. ✓
* By induction `DC_k` = close of `T−1−k`. ✓

### Cross-check with the feature definitions

The naming convention in the file independently confirms it:

| feature | formula | interpretation |
|---|---|---|
| `F32 prev_mom3` | `(DC0/DC3-1)/(PV*SQRT(3))` | from `DC3` (= `T−4`) to `DC0` (= `T−1`) = **3 completed-day intervals** |
| `F33 partial_mom3` | `(C/DC2-1)/(QV*SQRT(3))` | from `DC2` (= `T−3`) to `C` (= today, partial) = **3 steps including the current partial day** |

The `√n` scalings match the interval counts exactly, which only works if `DC0` is the last
*completed* day (not the current partial day). ✓

### The trap

An implementer who reads `DAY$1$CLOSE` as "today's close so far" will be **one full day off**
*and* will double-count the current partial day (because `C` already carries it). The file's own
`prev_*` vs `partial_*` pairing exists precisely to keep these two worlds separate:

* `prev_*` features (F32, F34, F36, F38, F40, F42, F44, F46, F48, F50, F52, F54) use **only
  completed days** (`DC*`, `DI*`, `DV*`, and `PV`).
* `partial_*` features (F33, F35, F37, F39, F41, F43, F45, F47, F49, F51, F53, F55) mix the
  **current bar's `C`** with completed days, and use `QV`.

**Port hazard:** `DC*` are *per-contract* daily closes (`DAY$1$CLOSE` of the charted contract, not
of a continuous index). A crypto port must build its own daily-close history from the *same*
instrument and must decide the day-boundary rule — see §9.5.

---

## 8. Q7 — `PV` and `QV`: the two daily-volatility variants

Source (lines 238–268), abridged:

```
DR0:=DC0/DC1-1; ... DR19:=DC19/DC20-1;
CR :=C/DC0-1;

PSUM20 := DR0+...+DR19;                                     (20 completed-day returns)
PSTD20 := SQRT(MAX((Σ DRi² - PSUM20²/20)/19, 0));
QSUM20 := CR+DR0+...+DR18;                                  (current partial + 19 completed)
QSTD20 := SQRT(MAX((Σ² - QSUM20²/20)/19, 0));

PV:=IFELSE(ISNULL(PSTD20),NULL,MAX(PSTD20,0.001));
QV:=IFELSE(ISNULL(QSTD20),NULL,MAX(QSTD20,0.001));
```

### Precise statements

| | `PV` (`F46`) | `QV` (`F47`) |
|---|---|---|
| sample set | `DR0 … DR19` — the **20 most recent completed-day returns** | `CR, DR0 … DR18` — the **current partial-day return** plus the **19 most recent completed-day returns** |
| window ends | at the last completed day (`T−1`) | at the current bar (day `T`, in progress) |
| sample count `n` | 20 | 20 |
| divisor | **n−1 = 19** (sample std) | **n−1 = 19** (sample std) |
| formula | `sqrt(max((Σx² − (Σx)²/n) / (n−1), 0))` | identical |
| floor | `MAX(..., 0.001)` | `MAX(..., 0.001)` |
| null behaviour | `NULL` if `PSTD20` is null (i.e. if `DC20` is unavailable) | `NULL` if `QSTD20` is null |

The `5`-day variants (`PSUM5`/`PSTD5` vs `QSUM5`/`QSTD5`) are the same construction with
`n = 5`, divisor `n−1 = 4`.

### Notes the port must honour

* The **divisor is `n−1`, not `n`** — a *sample* standard deviation, not a population one.
  Getting this wrong shifts every `PV`-normalised momentum feature (F32–F41) by a factor
  `√(19/20) = 0.975`, which is ~2.5 % — enough to move a feature across a grid threshold.
* The **`MAX(...,0)` inside** the square root guards the subtraction from going slightly
  negative. The **floor `0.001` is applied *after* the square root** and *before* the division
  into momentum features. So the effective daily-volatility scale used by F32–F41 is
  `max(PV, 0.001)`.
* `PV` is `NULL` (not 0) when there is insufficient history — and the trees then take the
  `ISNULL(F46)` branch, which for F46 is **null→TRUE in 1 551 of 2 110 TS tests** and
  null→FALSE in 559. So the missing-data behaviour is *mixed and learned*, not uniform. The port
  must reproduce the null semantics, not substitute zeros.
* `PV`/`QV` are *daily* volatilities (from daily closes) used to *normalise* features whose raw
  units are already daily-ish. The 60-minute features (F0–F27) are ATR-normalised instead. There
  are therefore **two different volatility scales** in the model, and the port must keep them
  distinct.

---

## 9. Q8 — The `TS`/`TM` asymmetry

```
$ ... probe_formula.py --formula yukaCTA.txt features
-- TS: 58466 split nodes over 943 trees
  F56 product_id              8319  14.23%   898 trees  95.23%
  F57 local_delivery_days     3088   5.28%   843 trees  89.40%
  F38 prev_mom60              2228   3.81%   780 trees  82.71%
  F32 prev_mom3               2135   3.65%   797 trees  84.52%
  F46 prev_vol20              2110   3.61%   749 trees  79.43%
  F53 partial_volume_ratio    1980   3.39%   750 trees  79.53%
  F44 prev_eff20              1824   3.12%   755 trees  80.06%
-- TM: 26226 split nodes over 423 trees
  F56 product_id              4972  18.96%   405 trees  95.74%
  F57 local_delivery_days     1923   7.33%   388 trees  91.73%
  F46 prev_vol20              1163   4.43%   372 trees  87.94%
  F38 prev_mom60              1118   4.26%   365 trees  86.29%
  F44 prev_eff20              1073   4.09%   358 trees  84.63%
```

### Are the feature subsets different? **Yes, materially.**

| | TS (direction) | TM (confidence) |
|---|---|---|
| total split nodes | 58 466 | 26 226 |
| `F56` share | 14.23 % | **18.96 %** |
| `F57` share | 5.28 % | **7.33 %** |
| median \|leaf\| | 0.01324 | 0.00458 |
| tree 0 | pure intercept tree (all 63 leaves ≈ +0.25) | ordinary regression tree (mixed signs) |
| max depth | 22 | 20 |
| distinct thresholds used | 10 437 | 6 544 |

The **magnitude head is more product-conditional and more delivery-conditional than the
direction head** (F56: 18.96 % vs 14.23 %; F57: 7.33 % vs 5.28 %), and it uses *fewer* distinct
thresholds (6 544 vs 10 437) over fewer trees — i.e. it is a **coarser, more regularised** model
whose splits concentrate on a handful of structural variables.

### Are the threshold grids different? **No — they are the same grid.**

F46: TS 251 distinct / TM 238 / **237 shared (94 % of the union)**; F32 89 %; F38 87 %; F39 88 %;
F47 87 %; F17 85 %; F57 92 %. For F46 the first twelve grid values are byte-identical between the
heads. **Both heads were fitted against one binning of one training sample.** The difference is
in *which* grid points each head chose, not in the grid.

### Does that mean the confidence head is the one that will not transfer?

**Yes — and this is a specific, testable claim.** The confidence head:

1. Is **more** product-conditional (F56 18.96 % of its splits vs 14.23 %).
2. Has **92.1 %** of its leaves behind a product gate vs 85.4 % for direction.
3. Is fitted on a target (edge magnitude / confidence) whose *scale is market-specific* — an
   "edge" in Chinese commodity futures (tick size, contract multiplier, margin, limit rules,
   night sessions) has no crypto analogue. Even after re-fitting features, the **label** would
   have to be re-defined.
4. Is read out through `EXP(...)`, so a small change in the underlying sum is exponentiated: a
   0.1 shift in `TMSUM` is a 10.5 % shift in `CONF`. The direction head is a **sign**, which is
   scale-free and robust; the confidence head is an **exponential of a sum**, which is neither.

> **The direction head is the more portable of the two; the confidence head is the less portable,
> and it is the one that carries the most product-specific structure.** The brief's suspicion was
> correct, and the numbers are worse than "may not transfer" — 93 % of its mass is gated.

---

## 10. Q9 — Failure modes in a crypto port (the checklist)

### 10.1 ⚠️ The `READY` gate may never fire — **verify this first**

```
READY:=((BARTYPE=1 AND BARINTERVAL=60) OR (BARTYPE=2 AND BARINTERVAL=1)) AND ...
```

The intent is obviously "60-minute bars **or** daily bars". But under the **standard 通达信
`BARTYPE` enumeration** (0=1分钟, 1=5分钟, 2=15分钟, 3=30分钟, 4=60分钟, 5=日线, …) **neither
branch matches**: `BARTYPE=1` is the 5-minute class, and `BARTYPE=2` is the 15-minute class. If
the author was working from a different (period-class) convention, the gate is fine; if not,
**the indicator outputs `NULL` on every bar of every chart**, and this entire file is inert.

I could not verify the author's `BARTYPE` convention from the file. **This is the single
highest-priority check**: open the formula in the original TDX (期货通) client, attach it to a
60-minute chart of e.g. `CU2106`, and confirm that `SCORE`/`SIDE`/`CONF` produce numbers. If
they do not, everything downstream of here is moot and the captain should know that immediately.

(Also note: the author wrote `BARTYPE=1 AND BARINTERVAL=60` — pairing a chart-type constant with
a *minute* interval — and `BARTYPE=2 AND BARINTERVAL=1` — pairing with a *day* interval. The
internal pairing is self-consistent with "class 1 = 60-minute, class 2 = daily", which is what
makes me think the author used a class convention rather than the raw `BARTYPE` enum. But I am
not able to confirm it, and the consequence of being wrong is total.)

### 10.2 ⚠️ `F56` (product id) — see §4. **85–93 % of the model mass.** Do not substitute a
constant.

### 10.3 ⚠️ `F57` (days to delivery) and `F58`/`F59` (delivery-month seasonality)

* Chinese futures deliver on a fixed monthly calendar; crypto perpetuals never deliver.
* A crypto port that sets `F57 = 0` (or a constant) silently routes the model into the
  "delivery week" regime, which is where the Chinese model expects margin/liquidity distortions.
* The seasonal encoding `sin/cos(2π·FMON/12)` is **the delivery month of the charted contract**,
  which for a continuous crypto series is meaningless unless redefined.

### 10.4 ⚠️ `CODELIKE` roll selection / `READY` contract allow-list

`FYEAR`/`FMON` are resolved by string-matching the charted contract against **1 696 hard-coded
4-digit codes and 1 696 3-digit codes**. `READY` requires `FYEAR >= 2000`. So:

* The export **only works on the exact contracts the author listed**. A contract outside the list
  → `FYEAR = 0` → `READY = FALSE` → `NULL` output.
* The `MANYY`/`MANMM` override exists precisely for that case, and it is **manual** — it does not
  roll forward. The user must edit the formula when a new contract appears. This is a strong
  sign the export is a **snapshot**, not a maintained indicator.

### 10.5 ⚠️ Day boundaries and the night session — the deepest trap

* `ND := DATE1<>REF(DATE1,1)` defines a "new day" by the **exchange's** `DATE1`, not by UTC.
  Chinese futures have **night sessions that belong to the *next* trading day**: the 21:00–02:30
  bars of Monday night carry Tuesday's `DATE1`. So `DATE1` rolls at ~21:00, not at 00:00.
* Consequently `DC0` (via `DAY$1$CLOSE`) is "the close of the last completed **trading** day",
  where a trading day spans 21:00 → 15:00 next calendar day.
* Crypto 24/7 markets have **no session boundary at all**. A naive UTC-midnight day boundary
  produces a daily-close history that differs from the Chinese one in the *number* of bars per
  day, in which bars belong to which day, and in the volatility estimate (a UTC day splits a
  high-vol window in half).
* `BARSLAST(ND)+1` (used for `CVOL`) and `VALUEWHEN(ND, ...)` are likewise session-dependent.
* **This is the single most consequential port decision** and it must be made explicitly, not
  inherited. Recommendation: define the crypto "trading day" as **UTC 00:00** (or the venue's
  daily candle, e.g. 08:00 Asia/Shanghai) and accept that it is *not* the same quantity as the
  Chinese one; then re-derive `PV`/`QV`/`DC*` from that definition.

### 10.6 ⚠️ `DAY$1$OPI` and `DAY$1$VOL` semantics

* `DI0 := "DAY$1$OPI"` and `DV0 := "DAY$1$VOL"` are the **per-contract** daily open interest and
  volume. `DI0` is **not** the exchange-wide OPI for the product; it is the OPI of *the specific
  contract being charted*.
* Chinese OPI is reported per contract and rolls to the next contract at delivery; the resulting
  jump at a roll is an artefact, and the model has *learned* it (F50/F51 are 5-day OPI changes
  with grid points at −52 % and +107 %).
* **Crypto open interest is not the same product.** Binance/OKX OPI is per-perpetual, aggregated
  across the venue, and has no delivery roll. Mapping `DAY$1$OPI` → crypto OPI introduces a
  different microstructure (funding-driven OI shifts, no roll jump). F28, F29, F50, F51 are
  therefore *not* clean transfers, and the "OPI jump" the model learned will simply not exist.

### 10.7 ⚠️ Volume semantics

`VOL` in TDX is the bar's volume in **contracts (手)**, not notional. `F31 = VOL/OPI` is a
"turnover rate"; `F23 = VOL/REF(MA(VOL,20),1)` is a relative volume. On crypto, "volume" means
base-asset units, and OI means contracts or base units depending on the venue — **the ratio's
scale changes by orders of magnitude**. The fitted thresholds (e.g. `F53` up to 11.44×,
`F23` grid spanning 0.0014× … 6.65× the 20-bar average) were fitted on Chinese contract turnover
rates. A crypto port must either normalise (e.g. use notional/OI in the same currency) or
**re-fit**.

### 10.8 ⚠️ Tick size, price scale, limit rules

* `F17` (ATR %) is scale-free ✓, but `F31` (volume/OPI), `F50/F51` (OI changes) and `F52/F53`
  (volume ratios) are *not*.
* Chinese futures have **daily price limits** (涨停/跌停) and **exchange-specific margin
  schedules** that change with proximity to delivery. These create return distributions the model
  has learned. Crypto has no daily limits. The `F17`/`F16`/`F18` volatility features will sit in
  a different part of their grid.
* The **relative-volume** features are fitted on Chinese *contract* turnover rates: `F23` ranges
  over [0.0014, 6.65]× the 20-bar average volume and `F53` over [0.011, 11.44]× the 20-day
  average. A crypto port using base-asset volume against base-asset OI will land in a
  different part of that grid.
* Chinese commodity futures were, for most of the sample, **range-bound with high retail
  participation**; crypto is a different market with different intraday seasonality.

### 10.9 ⚠️ `REF(RAW,1)` and the readout lag

The published value is `REF(RAW,1)` — the **previous completed bar**. On a 60-minute Chinese
futures chart the "previous completed bar" is the previous *hour*, and the last bar of the day is
published before the next session opens. On crypto, "the previous completed bar" must be
defined against the exchange's bar-close convention; a naive `shift(1)` on an incomplete bar
leaks the *current* bar into the signal and inflates every backtest.

### 10.10 ⚠️ `BARSCOUNT(C)>=80` warm-up

The gate requires 80 bars of history. But the features need **120 completed trading days** of
daily history (`DC120`, `F40`) plus 64 bars of 60-minute history (`REF(C,64)`, `MA(C,64)`).
`BARSCOUNT` counts *bars*, not *days*: a Chinese futures trading day carries only 4–6
60-minute bars (09:00, 10:30, 13:30, 21:00, 22:30 sessions), so 80 bars ≈ **14–16 trading
days** — still **far short of the 120 days** that F32–F55 need. In practice the first ~120
trading days of every contract produce `NULL` features, and the trees take their `ISNULL`
branches. The `READY` gate's 80-bar check is therefore **not** the real warm-up requirement.
The port must implement a **120-trading-day** warm-up (and the same for the `DC*`/`DI*`/`DV*`
series), *plus* a 64-bar intraday warm-up.

### 10.11 ⚠️ Missing-data branch semantics

Every split is `IFELSE(ISNULL(Fx), b, Fx<=thr)` with `b ∈ {0,1}` — and `b` is **learned per
feature** and is inconsistent (e.g. `F56` is always null→FALSE, `F57` always null→TRUE,
`F17`/`F16`/`F10`–`F12`/`F18`/`F20`–`F21`/`F23`–`F24`/`F30`–`F31` always null→TRUE, while
`F13`, `F38`, `F44`, `F46` mix). A port that treats missing as 0 will silently change the
behaviour of ~half the splits. `NULL` must be modelled explicitly.

### 10.12 ⚠️ The `<=` vs `<` convention

All 84 692 comparisons are `<=` — there is not a single `>=`, `>` or `<` in the file (verified
independently against `spec/yuka_model.json`: 71 401 `cond` nodes, all `<=`, plus 13 291
`in_set` nodes). With integer-quantised features and `k+0.5` thresholds this is equivalent to
`< k+1`; with continuous features it is **not** equivalent to `< k`. The port must use `<=`
exactly. (`tdx-parse`'s grammar *supports* a reversed `<number> >= Fx` form, but this file does
not use it — the port should normalise it anyway for robustness.)

---

## 11. Q10 — Verdict and recommendation

### 11.1 The verdict

**This export is not usable as a crypto signal generator.** Three independent reasons, in
decreasing order of severity:

1. **85.4 % / 92.1 % of the leaf mass is behind a Chinese-futures product-id gate** (§4). Crypto
   has no product id; no substitution preserves the model.
2. **The target itself is unobservable.** The model predicts *a teacher's open/close intent*
   (§2.5). Even a perfect port of the features would reproduce the teacher, not a signal. And the
   teacher is a Chinese-futures strategy whose labels (edge magnitude, confidence) have no
   crypto analogue.
3. **The features are conditioned on contract lifecycle** — days to delivery, delivery-month
   seasonality, contract-specific OI and volume — and on market microstructure (limits, tick
   sizes, night sessions) that does not exist in crypto (§10).

### 11.2 What it *is* good for

**(a) A feature-engineering template — the highest-value use.** 32 of the 60 features are
market-agnostic and port cleanly:

* **Pure price/ATR statistics** (port directly): F7–F13 (mean reversion, channel position,
  trend-fast-slow), F14 (acceleration), F15 (efficiency ratio), F16–F21 (ATR ratio, ATR %, range,
  body, wicks), F22 (gap), F0–F6 (multi-horizon ATR-normalised momentum).
* **Volume statistics** (port with a volume-definition decision): F23–F27 (relative volume,
  volume trend, volume pressure, volume impulse), F30 (hourly vol), F52/F53 (volume ratios).
* **Daily-derived momentum and efficiency** (port after fixing the day boundary): F32–F45.
* **Daily volatility** F46–F49 (port after fixing the day boundary).

The **feature set is genuinely well designed** — ATR-normalised momentum at 1/2/4/8/16/32/64
horizons, channel position at 3 horizons, signed efficiency ratios, volume pressure weighted by
close location. That design is worth keeping, and it is worth keeping *because this export
demonstrates that someone fitted a model to it*.

**(b) A prior on which features matter — the second-most valuable use.** The measured split
frequencies are a real, out-of-sample-tested prior:

| rank | feature | TS share | note |
|---|---|---|---|
| 1 | F56 product_id | 14.2 % | *do not port* |
| 2 | F57 delivery days | 5.3 % | *do not port as-is* |
| 3 | F38 prev_mom60 | 3.8 % | **port** |
| 4 | F32 prev_mom3 | 3.7 % | **port** |
| 5 | F46 prev_vol20 | 3.6 % | **port** |
| 6 | F53 partial_volume_ratio | 3.4 % | port w/ volume convention |
| 7 | F44 prev_eff20 | 3.1 % | **port** |
| 8 | F39 partial_mom60 | 3.1 % | **port** |
| 9 | F47 partial_vol20 | 2.9 % | **port** |
| 10 | F45 partial_eff20 | 2.7 % | **port** |

Note that after removing the two China-specific features, the ranking is dominated by
**vol-normalised multi-horizon momentum (F32/F36/F38/F40 and their partial twins), the daily
volatility estimate (F46/F47) and the efficiency ratio (F44/F45)**. That is a *textbook* CTA
feature prior, and it should inform the crypto feature-selection step directly.

**(c) A worked example of TDX-portable model semantics.** The formula is a complete, auditable
specification of: null-handling in trees, integer quantisation, categorical set splits, a
two-headed readout, and a "publish the previous completed bar" contract. The `tdx-parse` worker's
`spec/yuka_model.json` is a faithful machine-readable form of it. That is reusable as a
*reference implementation* for our own TDX exports.

### 11.3 Concrete recommendation

> **Do not port the 1366 trees. Port the 32 market-agnostic feature definitions, use the
> split-frequency ranking as the feature-selection prior for our own crypto model, and spend the
> remaining effort on the crypto-native label (what do we actually want to predict?) rather than
> on faithfully reproducing a Chinese-futures distillation student.**

Concretely, in priority order:

1. **Verify the `READY` gate fires** on the original platform (§10.1). If it does not, the file is
   inert and the captain should know today.
2. **Re-implement F0–F27 + F30–F33 + F42–F49 in Python** as a *crypto feature library*, with the
   Chinese-specific definitions (F28–F31 OI/volume, F50–F55 OI/volume/channel, F56–F59) either
   dropped or explicitly redefined. The `features` worker owns this; my report gives the
   exact semantics.
3. **Fix the day boundary explicitly** (recommend: exchange daily candle / UTC 00:00, and a
   120-trading-day warm-up).
4. **Use the §11.2(b) ranking as the prior** for our own feature search — and note that our
   `rdagent`/`AlphaGPT`/`qlib` workstreams are the right place to consume it.
5. **Optionally** run the trees on crypto *purely as a diagnostic* — to measure how far the
   signal degrades when the product gate is removed, and to confirm empirically that it is
   garbage. This is cheap (the spec already exists) and it is the evidence that would settle
   §11.1 in the negative.

### 11.4 What would change my mind

| Evidence | Effect |
|---|---|
| The `READY` gate never fires on the original platform | The file is inert; the forensics are about a dead artefact. Everything above still describes the *model*, but the "what was it trained on" question becomes academic. |
| A measurement showing that the F56 gates are **not** reached at prediction time (e.g. because `PID` is constant on the charted instrument) | Would *increase* the effective portability — but the gates are on 95 % of trees, so this is essentially impossible. |
| A crypto instrument whose OI/volume/lifecycle dynamics happen to match one Chinese product closely (e.g. an exchange-traded copper future, or a Chinese crypto venue's commodity perp) | Would justify the product-conditional model *for that instrument*. Worth checking if the captain's target market has such an instrument. |
| Evidence that the export is **synthetic** (e.g. leaf values or thresholds prove to be generated rather than fitted) | Would invalidate §2's conclusions about training, but *not* §4/§9/§11 — the PID-conditioning and the port hazards are structural facts of the file either way. My evidence against synthesis is strong (0/86 058 reused leaf values, 0 identical sibling pairs, a shared 255-bin grid, a genuine intercept tree, and a decaying boosting trajectory), but it is circumstantial. |
| The teacher strategy or the training sample becoming available | Would let us answer §6 exactly (re-fit the 255-bin grids by MLE against candidate windows) and would let us answer "what is being distilled" properly. |

---

## 12. Weakest links in my own reasoning

Stated explicitly, as the brief required:

1. **The library identification is circumstantial.** "Leaf-wise growth + ≤255-bin shared quantile
   grid + set-valued categorical splits" is consistent with LightGBM and with
   sklearn `HistGradientBoosting`; it is *not* consistent with XGBoost's defaults, CatBoost,
   or a hand-written rule engine. But I did not fit either library and compare. The claim "this
   is a GBDT" is very strong; the claim "this is *LightGBM*" is weaker.
2. **The 63-leaf budget is unexplained.** 1366/1366 trees have exactly 62 splits. `max_leaves=64`
   should give 64 leaves. I ruled out export-side merging (0 identical sibling pairs) but not
   some other export-side normalisation.
3. **`E[TSSUM]`/`E[TMSUM]` are not derivable from the file.** The random-leaf model is wrong for
   a fitted ensemble; the reachable bounds are right but the *typical* value is a property of the
   training sample. Any claim about "CONF ≈ 1.5" is a bound, not a measurement.
4. **The training-window estimate is weak (§6.4).** The grid ranges constrain the sample but do
   not date it. I would not defend "2019–2023" against "2021–2024".
5. **The `BARTYPE` concern is unresolved.** I could not verify 通达信's enumeration from the
   file, and I do not have access to a TDX client here. The "may never fire" claim is a
   *warning*, not a finding.
6. **The 498-threshold discrepancy between my count (11 234 numeric) and `tdx-parse`'s (11 732
   literal triples)** is explained by two spellings of the same doubles
   (`1.0000000180025095e-35` vs `0.000000000000000000000000000000000010000000180025095`) but I
   did not fully enumerate which values are affected.

---

## 13. Reconciliation with the other workers

`tdx-parse` has landed `docs/01_parse.md` and `spec/yuka_model.json`. Our numbers agree
**exactly** on every quantity both of us measured:

| quantity | mine | `tdx-parse` |
|---|---|---|
| trees | 943 TS + 423 TM = 1366 | 1366 ✓ |
| features | 60, no gaps | 60 ✓ |
| leaf nodes | 59 409 + 26 649 = 86 058 | 86 058 ✓ |
| max depth | 22 (TS) / 20 (TM) | 22 / 20 ✓ |
| `in_set` nodes | 8 319 + 4 972 = 13 291 | 13 291 ✓ |
| `F57` tests | 3 088 + 1 923 = 5 011 | 5 011 ✓ |
| leaf value range | −0.10738 … +0.31557 | −0.10738 … +0.31557 ✓ |
| `meta.unparsed` | 0 unrecognised condition shapes | `[]` ✓ |

Two independent parsers reaching the same counts is good corroboration that the formula is fully
understood. `spec/yuka_model.json` (14.6 MB) is the artefact the port should consume.

**Reconciliation of the distinct-threshold count:** `tdx-parse` reports 11 732 distinct
`(feature, op, threshold)` triples; I count **11 234 distinct numeric threshold values**. The
difference (498) is formatting: some thresholds appear in the source in two spellings of the same
double (notably the degenerate `1e-35` grid edges). The *numeric* count (11 234) is the one that
matters for the shared-grid argument, and it is what §2.2 uses.

`docs/02_features.md` and `spec/crypto_feature_map.md` (the `features` worker) were not yet
present when this report was written; §7 (PV/QV), §7-of-§9 (DC semantics) and §11.2(a) are the
normative statements of feature semantics that worker should reconcile against.

---

## 14. Reproduction

```bash
cd /home/da/桌面/iflow/yukaCTA/.herd-dispatch/worktrees/forensics
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt all \
    > docs/forensics_probe_output.txt

# individual sections
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt layout
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt trees
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt structure
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt features
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt thresholds
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt grid
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt pid
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt delivery
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt contracts
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt scaling
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt readout
```

The script is read-only, deterministic, has no third-party dependencies, and never prints a whole
source line (it parses the 7.3 MB file line-by-line and only ever emits aggregates).
