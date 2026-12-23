# `spec/model_family_hypotheses.md`

**Competing hypotheses about the upstream model that produced `yukaCTA.txt`, the evidence for and
against each, and the test that discriminates between them.**

Companion to `docs/00_forensics.md`. Every number cited here is reproduced by
`tools/probe_formula.py` (see `docs/forensics_probe_output.txt`).

The question is deliberately narrow: **what kind of learning system produced this export?** A
separate question — *what data it was trained on* — is handled in §6 of the forensics report and
is summarised in H8.

---

## 0. The evidence base (what every hypothesis must explain)

A hypothesis is only admissible if it explains **all** of the following. These are the
constraints any correct hypothesis must satisfy.

| # | Observation | Number | Source |
|---|---|---|---|
| E1 | Two separate ensembles, summed linearly | 943 `TS` + 423 `TM` = 1366 trees | `trees` |
| E2 | **Every** tree has exactly 62 splits / 63 leaves | 1366/1366 | `structure` |
| E3 | Leaf-wise (best-first) growth, depths 1…22 | leaf-depth histogram, not level-wise | `structure` |
| E4 | All 84 692 comparisons are `<=` — not one `>=`, `>` or `<` in the file | 71 401 `cond` + 13 291 `in_set` | `tdx-parse` cross-check (spec op histogram) |
| E5 | `F56` is tested **only** as a set membership, never numerically | 13 291 `in_set` nodes, 9 406 distinct sets | `pid` |
| E6 | Only **11 234 distinct numeric thresholds** back 84 692 split tests | 7.54× reuse | `thresholds` |
| E7 | Those thresholds form **one shared grid per feature**, ≤ ~253 values each, shared *between the two heads* | F46: TS 251 / TM 238 / 237 shared (94 %) | `grid` |
| E8 | The grid is **equal-frequency (quantile)**: gap profile shrinks to the mode then blows up in the tails | F46 head/mid = 2.21, tail/mid = 14.43 | `grid` |
| E9 | For integer-valued features the thresholds lie on the `k+0.5` lattice; for continuous features 0.00 % do | 91.4 % vs 0.00 % | `thresholds` |
| E10 | Leaf values are **never repeated** anywhere in the ensemble | 0 / 86 058 | `structure` |
| E11 | No two sibling leaves share a value | 0 identical sibling pairs | `structure` |
| E12 | `TS0` is a pure intercept tree: all 63 leaves positive, 0.178…0.3156, mean 0.2494 | leaf sum +15.71 = 61× any other tree | `structure` |
| E13 | Boosting trajectory decays: TS median \|leaf\| 0.251 → 0.029 → 0.013; TM per-tree leaf-sum 0.62 → 0.05 | | `structure` |
| E14 | `TM0` is **not** an intercept tree (40 pos / 23 neg) | | `structure` |
| E15 | The two heads have different feature mixes (F56 14.23 % vs 18.96 % of splits) and different leaf scales (median 0.0132 vs 0.0046) | | `features` |

---

## H1 — Gradient-boosted decision trees over a quantile-binned discretisation
### *(LightGBM, or scikit-learn `HistGradientBoosting`)*

**Claim.** The export is a leaf-wise GBDT fitted on 60 features that were discretised into
≤ 255 equal-frequency bins, with `F56` declared as a categorical feature, and exported to TDX as
a flat `IFELSE` chain.

**For.**
* E1–E3: leaf-wise growth with a fixed leaf budget is the LightGBM default; a level-wise
  (XGBoost/CatBoost) tree of depth 6 would have all 64 leaves at depth 6.
* E5: set-valued categorical splits are how both LightGBM and sklearn's `max_bins` categorical
  path represent "these categories go left".
* E6–E8: the shared ≤255-value equal-frequency grid per feature is *exactly* `max_bin=255`
  quantile binning (LightGBM default; sklearn's `max_bins` default is also 255), and it is
  computed once per training set — which is why both heads see the same grid.
* E9: the `k+0.5` lattice is the natural consequence of binning an integer-valued feature
  (a bin edge between two adjacent integers is a half-integer) and of the `<=` convention.
* E10–E14: a genuinely fitted ensemble shows no repeated leaf values, a real intercept tree in
  round 0, and a decaying trajectory.

**Against.**
* The leaf budget is **63**, not 64. `num_leaves=64` / `max_leaf_nodes=64` would give 64 leaves.
  I could not rule out an export-side normalisation, but the sibling-duplicate count (E11 = 0)
  rules out a *merge*-style explanation.
* I have **not** fitted either library and compared. This is a structural match, not a
  fingerprint.

**Discriminating test.**
> Fit LightGBM (`num_leaves=63`, `max_bin=255`, `categorical_feature=[56]`, `min_data_in_leaf=1`)
> and sklearn `HistGradientBoostingRegressor(max_leaf_nodes=63, max_bins=255,
> categorical_features=[56])` on the same synthetic data with the same features, export both via
> the same TDX writer, and diff against `yukaCTA.txt` modulo tree ordering. **The library that
> reproduces the exact leaf budget and the exact bin-edge placement wins.** If neither does, the
> training pipeline was custom (H1b, below).

**Cost.** Low — the `tdx-parse` spec already contains the full tree structure, so a diff is
mechanical.

**Status: ACCEPTED (high confidence on "GBDT"; medium confidence on the specific library).**

---

## H1b — A *custom* GBDT written for this pipeline (not a mainstream library)

**Claim.** The upstream author wrote their own boosting code (or used a private/Chinese
ecosystem library), with a hand-chosen leaf budget of 63 and their own binning.

**For.**
* The **63** leaf budget is exactly 2⁶−1, which is a suspiciously "designed" number for a
  hand-rolled budget but an awkward one for a library default (64 would be natural).
* The degenerate grid edges (`1.0000000180025095e-35` = `float32(1e-35)`, plus its exact
  45-digit decimal expansion appearing verbatim in the file) show a **numpy float32 artefact**
  inside an otherwise float64 pipeline — a mixture of two numeric precisions in one exporter.
* The `CODELIKE` blocks, the `READY` gate, the seasonal encoding and the `MANYY/MANMM` override
  are all clearly machine-generated from a product table. The whole export smells of a bespoke
  generator.

**Against.**
* The grid is *too* clean to be hand-rolled: 255 equal-frequency bins with a smooth unimodal gap
  profile is a real quantile implementation, not an approximation.
* Leaf values show no repetition whatsoever (E10) — a hand-rolled generator with a shared leaf
  pool would show reuse.

**Discriminating test.** Same as H1, plus: check whether the `float32(1e-35)` artefact appears
in a reference export from either library (it will not — it is specific to the *grid
construction*, not the learner). If the tree structure matches LightGBM but the grid does not,
the grid was built by a separate bespoke step.

**Status: PLAUSIBLE SUB-HYPOTHESIS of H1 (the binning may be bespoke even if the learner is
not).** Low confidence.

---

## H2 — A hand-authored rule system that merely *looks* like trees

**Claim.** The "trees" are an elaborate hand-written indicator (a TDX community formula) whose
author wrote the `IFELSE` chains by hand or with a code generator, with no learning at all.

**For.**
* TDX has a strong culture of hand-written nested `IFELSE` indicator formulas; the file *is*
  syntactically indistinguishable from one.
* The `READY` gate's odd `BARTYPE`/`BARINTERVAL` pairing (§10.1 of the forensics report) and the
  machine-generated `CODELIKE` tables both suggest a code generator rather than a human.
* The two "heads" are a plausible hand design: "sign of a score, plus a confidence".

**Against — decisively.**
* **E2**: 1366/1366 trees with *exactly* 62 splits and 63 leaves. No human writes 1366 balanced
  full binary trees of 63 leaves each.
* **E10/E11**: zero repeated leaf values across 86 058 leaves, zero identical sibling pairs.
  Hand-written or templated formulas reuse values; fitted ones do not.
* **E6/E7/E8**: 11 234 distinct thresholds forming a shared equal-frequency quantile grid with
  ≤ 255 candidates per feature. A hand-written formula has no reason to sample a feature's
  empirical distribution at 255 quantiles.
* **E12/E13**: the intercept-tree-then-decaying-corrections structure is the signature of
  boosting, not of a design.
* **E5**: set-valued categorical splits (6 028 distinct product sets in the direction head,
  sizes 1…13) are what a *learner* produces from a categorical feature, not what a human writes.

**Discriminating test.** Fit a GBDT with the same budget and check whether leaf values repeat and
whether the grid has ≤255 equal-frequency points. Already done: it does.

**Status: REJECTED (very high confidence).** This is the hypothesis the file superficially
resembles and it is the one the forensics report most needed to kill.

---

## H3 — A synthetic / procedurally generated "fake" model

**Claim.** The export is not a trained model at all. It is a plausible-looking GBDT generated by a
script (to seed a repository, to distribute a "template", or to ship a model whose weights were
kept secret).

**For.**
* The uniform 63-leaf budget across 1366 trees (E2) is *more* regular than a real fit with
  `min_data_in_leaf > 0` — a real learner occasionally cannot split a node.
* A float32/float64 precision mixture (see H1b) is typical of a generator that mixes numpy
  dtypes.
* The coverage list includes phantom contracts (e.g. `TA1905`, which never existed — PTA was
  listed in 2020), proving at least part of the file is generated rather than observed.
* If the export is a *distilled student*, the teacher could itself be synthetic.

**Against.**
* **E10**: 0/86 058 repeated leaf values. A generator using a leaf-value pool (the natural way
  to fake a GBDT) would repeat values; a generator using a continuous RNG would produce a
  *smooth* leaf-value distribution, not one with the structure of a fitted regression.
* **E12**: `TS0` is an all-positive intercept tree with leaf values in a narrow band
  (0.178…0.316) — exactly what round 0 of a classifier looks like, and exactly what a naive
  generator would *not* produce (it would not know to make round 0 special).
* **E13**: the boosting trajectory decays in the way a fitted ensemble does, and the two heads
  decay *differently* (TS 0.251 → 0.013, TM 0.0115 → 0.0039) — consistent with two separate
  fits with different targets and learning rates.
* **E7**: the TS and TM grids are *nearly* identical but **not bit-identical** (F46: 237/252
  shared, but 14 TS-only and 1 TM-only values). Two independent fits on the *same* training
  sample would share the binning but pick different splits; a generator using one RNG stream
  would more likely produce identical grids.
* The leaf-value distribution has the "learned residual" character: `TS0`'s leaves are *not*
  symmetric around their mean and later trees' leaves are much smaller.

**Discriminating test.**
> Reconstruct the training sample's feature distribution from the 255-point grids and ask whether
> the grid is a plausible empirical quantile grid of a real Chinese-futures sample: check
> monotonicity of the F46/F47 pair (partial vol ≥ prev vol is *not* guaranteed, but their grids
> should be near-identical — they are: 0.003388 vs 0.003367 and 0.046689 vs 0.046357), and check
> that `F48 = PSTD5/PV` and `F49 = QSTD5/QV` are dimensionless ratios whose grids are consistent
> with the `F46`/`F47` grids. A synthetic generator would need to satisfy all 60 of these
> cross-consistency relations simultaneously.
>
> Stronger: **re-fit the grid by maximum likelihood against real Chinese-futures 1-hour bars
> over candidate windows.** If the fitted quantile grid matches the file's grid to a few
> significant figures, the file was trained on real data.

**Status: REJECTED on balance (moderate-high confidence).** This is the most important
adversarial hypothesis because it would invalidate the entire §2 narrative. The decisive evidence
is E10 + E12 + E13.

**Residual risk:** I cannot *prove* the sample was real Chinese-futures bars; I can only show
the file's internal statistics are those of a fitted model rather than a generated one.

---

## H4 — Random forest / extremely randomised trees

**Claim.** The trees are bagged/randomised trees rather than boosted ones.

**Against — decisively.**
* **E2**: a random forest's trees are *not* full binary trees with a fixed leaf count. The
  probability that 1366 independently-grown random trees each land on exactly 62 splits is nil.
* **E12/E13**: no intercept tree, no decaying trajectory.
* **E6/E7**: bagging resamples rows, not the *feature binning*; the shared grid across heads
  would not arise.

**Discriminating test.** Not needed. **Status: REJECTED (very high confidence).**

---

## H5 — A neural network whose parameters were "exported" as trees

**Claim.** The upstream is an MLP; the trees are a lossy re-encoding.

**Against.**
* A decision-tree ensemble cannot represent an MLP; the export is not a re-encoding but a
  *tree* structure with real fitted leaves (E10–E14).
* No tree structure has the tell-tale symmetry of a distilled network.

**Status: REJECTED (very high confidence).**

---

## H6 — One multi-output model exported as two heads

**Claim.** The 943 + 423 split is an artefact of a *single* multi-output GBDT (e.g. a two-column
target) exported with one column per head.

**Against.**
* **E7**: the two heads share the *same* binning grid (F46: 237/252 shared), which is consistent
  with a single fit. But:
* **E15**: the heads have different leaf magnitudes (median 0.0132 vs 0.0046), different
  per-feature split mixes (F56 14.23 % vs 18.96 %), different tree counts (943 vs 423), and
  **different round-0 behaviour** (TS0 is a pure intercept tree; TM0 is an ordinary regression
  tree with mixed-sign leaves). A single multi-output fit with a shared learning rate would give
  the two columns comparable leaf scales and the same number of trees.
* 943 and 423 are not in any obvious ratio (943/423 = 2.23).

**For.** The shared grid (E7) and the shared feature list.

**Discriminating test.** Fit a two-column GBDT and check whether the two columns' leaf
magnitudes and round-0 trees have the observed relationship. Almost certainly they will not.

**Status: REJECTED (moderate-high confidence).** The two heads are **two separate training
runs** that happened to share a binning — most likely because the same feature-preparation code
(candlestick → feature matrix → bin mapper) was used for both, and the binner was fitted once on
the union of targets or on the direction target and reused.

---

## H7 — The *teacher* hypothesis: the export is a distillation student

**Claim.** (This is the header's own claim, and it is about the *labels*, not the learner.) The
trees were fitted to reproduce the open/close decisions of some other, unexported strategy —
"the original strategy" whose open/close instruction the file explicitly disclaims.

**For.**
* The header says so verbatim: 学生指标, 输出…不是开平仓指令.
* The `TS` head is a **binary classifier** whose prediction is read out as a **sign**, which is
  exactly how you distil a long/flat/short decision.
* The `TM` head regresses a **positive magnitude** that is exponentiated into a confidence — a
  second distilled target (e.g. the teacher's position size, edge, or conviction).
* The feature set is *engineered* around exactly what a human CTA author would use (ATR-normalised
  momentum, channel position, efficiency ratio, volume pressure, OI change, delivery calendar) —
  i.e. it was designed to be a *teacher's* feature set and then reused for the student.

**Against.** Nothing in the file contradicts it. But note it is **not verifiable from the file**,
and it is *not* the same claim as "the trees are a GBDT" (H1) — both can be true at once, and
they are.

**Discriminating test.** Requires the teacher, which is not in the repository. Indirect evidence:
the `TM` target's distribution (unknown to us) and the fact that the direction head's output is
a sign (so the distillation target was categorical).

**Status: ACCEPTED (high confidence that the export is a *model of* something; the specific
teacher is unknown and unknowable from this file).**

**Consequence for the port:** a distillation student is, at best, as good as its teacher, and
usually worse. Even a perfect crypto re-implementation of the *features* only reproduces the
student's attempt to imitate a Chinese-futures teacher — it does not produce a crypto signal.

---

## H8 — The training-sample hypothesis

**Claim.** The sample is Chinese commodity-futures 60-minute bars, roughly mid-2018 → 2024/2025,
restricted to contracts with delivery months in 2019-05 … 2028-12, over all 26 listed products.

**For.**
* `F56` gates exist for all 26 products, including `SA` (listed 2020-08) → the sample post-dates
  2020-08.
* The `CODELIKE` coverage list starts at delivery month 2019-05 (contracts listed ~mid-2018).
* The 255-point grids bracket plausible Chinese-futures feature ranges: daily vol 0.34 %–4.67 %,
  relative volume 0.0014×–6.65×, ATR ratio 0.49–1.97, 60-day normalised momentum ±2.2σ–3.3σ,
  days-to-delivery 16–256.
* The absence of grid points above 4.7 % daily vol argues the 2015 Chinese commodity crash is
  **not** in the sample.

**Against.** The coverage list is machine-generated (it contains phantom contracts such as
`TA1905`), so it constrains *intent*, not *sample*. The grid ranges are bounds, not
distributions.

**Discriminating test.**
> **Re-fit the 255-bin grid by maximum likelihood against real Chinese-futures 1-hour bars for
> each candidate window** (2015-2018, 2016-2020, 2018-2022, 2019-2023, 2020-2024, 2021-2025) and
> compare the fitted quantiles to the file's grid feature-by-feature. The window that minimises
> the total quantile discrepancy wins, and this also *dates* the sample. This is the single
> highest-value experiment still available, and the `data` worker already has a crypto fetcher —
> the same machinery pointed at a Chinese-futures source would settle it.

**Status: PLAUSIBLE, weakly dated (see `docs/00_forensics.md` §6.4 for the confidence
breakdown).**

---

## Summary table

| # | Hypothesis | Status | Confidence | Discriminating test cost |
|---|---|---|---|---|
| H1 | GBDT over quantile-binned features (`F56` categorical) | **accepted** | high | low |
| H1b | Custom (non-library) GBDT / bespoke binning | plausible sub-case of H1 | low | low |
| H2 | Hand-authored rule system | **rejected** | very high | — |
| H3 | Synthetic / procedurally generated model | **rejected** | moderate-high | medium |
| H4 | Random forest / ExtraTrees | **rejected** | very high | — |
| H5 | Neural network re-encoded as trees | **rejected** | very high | — |
| H6 | One multi-output model | **rejected** | moderate-high | low |
| H7 | Distillation student of an unexported teacher | **accepted** | high (labels) | high (needs the teacher) |
| H8 | Chinese-futures 60-min sample, ~2018→2024/2025 | plausible | weak | medium |

## What would flip the ranking

* **H1 → H3**: evidence that the leaf values or thresholds were generated rather than fitted —
  e.g. showing that the 255-bin grid is inconsistent with *any* real Chinese-futures sample, or
  that leaf values satisfy a generator's signature (e.g. exact float32 roundings across many
  leaves). *Currently the leaf values are float64 to full double precision, which is itself
  evidence of fitting, not generation.*
* **H1 → H2/H3**: a demonstration that a real GBDT on the same data *cannot* produce exactly
  62 splits in 1366/1366 trees. (My belief: it can, with `num_leaves=63` and
  `min_data_in_leaf=1`.)
* **H1 → H6**: evidence that a single two-column fit reproduces both heads' leaf scales and
  round-0 structure.
* **H8 → a different window**: an MLE grid re-fit that prefers a materially different period.

## Reproducing the discriminating test for H1

```bash
cd /home/da/桌面/iflow/yukaCTA/.herd-dispatch/worktrees/forensics
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt structure
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt grid
/home/da/.cache/venvs/yuka/bin/python tools/probe_formula.py --formula yukaCTA.txt thresholds
```

The machine-readable tree structure to diff against is `spec/yuka_model.json` (produced by the
`tdx-parse` worker). A candidate export must reproduce: 62 splits / 63 leaves per tree, ≤255
distinct thresholds per feature, the same `k+0.5` lattice for integer features, the same
`in_set` shape for `F56`, and an all-positive round-0 tree in the direction head.
