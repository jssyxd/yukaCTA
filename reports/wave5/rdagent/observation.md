# Wave 5 — RD-Agent factor mining on pre-holdout Bybit 1h

Holdout sealed at `2025-12-20T00:00:00Z`; every scenario window ends at or before `2025-12-19T23:00:00Z`, and the bridge re-asserts the last bar timestamp before each evaluation.

## Runs

| run | symbol | rc | iterations | records |
|---|---|---|---|---|
| `reports/wave5/rdagent/w5a-btcusdt` | BTCUSDT | 0 | 1 | 1 |
| `reports/wave5/rdagent/w5b-btcusdt` | BTCUSDT | 0 | 2 | 2 |
| `reports/wave5/rdagent/w5b-ethusdt` | ETHUSDT | 0 | 2 | 2 |
| `reports/wave5/rdagent/w5c-btcusdt` | BTCUSDT | 0 | 2 | 2 |
| `reports/wave5/rdagent/w5c-ethusdt` | ETHUSDT | 0 | 2 | 2 |
| `reports/wave5/rdagent/w5d-btcusdt` | BTCUSDT | 0 | 1 | 1 |

## Incumbent at round 0 (the ported yukaCTA model, same harness)

| run | label | OOS net Sharpe | gross Sharpe | turnover/bar |
|---|---|---|---|---|
| `reports/wave5/rdagent/w5c-btcusdt` | ported_yuka_baseline | -0.991 | -0.123 | 0.0137 |
| `reports/wave5/rdagent/w5c-ethusdt` | ported_yuka_baseline | -0.145 | 0.406 | 0.0117 |
| `reports/wave5/rdagent/w5d-btcusdt` | ported_yuka_baseline | -0.991 | -0.123 | 0.0137 |

## Round records

| round | symbol | IC | IS net Sharpe | OOS net Sharpe | turnover/bar | incumbent round | beats incumbent | record |
|---|---|---|---|---|---|---|---|---|
| rdagent-btcusdt-iter001 | BTCUSDT | -0.0080 | -1.021 | -1.653 | 0.0059 | none | True | `reports/wave5/rdagent/w5a-btcusdt/iteration_001.json` |
| rdagent-btcusdt-iter001 | BTCUSDT | 0.0042 | -0.559 | -2.033 | 0.0080 | none | True | `reports/wave5/rdagent/w5b-btcusdt/iteration_001.json` |
| rdagent-btcusdt-iter002 | BTCUSDT | 0.0081 | -0.064 | -2.152 | 0.0078 | 1 | False | `reports/wave5/rdagent/w5b-btcusdt/iteration_002.json` |
| rdagent-ethusdt-iter001 | ETHUSDT | 0.0006 | -0.219 | 0.170 | 0.0013 | none | True | `reports/wave5/rdagent/w5b-ethusdt/iteration_001.json` |
| rdagent-ethusdt-iter002 | ETHUSDT | 0.0079 | 0.149 | 0.402 | 0.0065 | 1 | True | `reports/wave5/rdagent/w5b-ethusdt/iteration_002.json` |
| rdagent-btcusdt-iter001 | BTCUSDT | 0.0021 | -0.973 | -3.750 | 0.0124 | 0 | False | `reports/wave5/rdagent/w5c-btcusdt/iteration_001.json` |
| rdagent-btcusdt-iter002 | BTCUSDT | 0.0165 | 0.637 | -1.372 | 0.0087 | 0 | False | `reports/wave5/rdagent/w5c-btcusdt/iteration_002.json` |
| rdagent-ethusdt-iter001 | ETHUSDT | 0.0041 | -0.439 | -0.625 | 0.0075 | 0 | False | `reports/wave5/rdagent/w5c-ethusdt/iteration_001.json` |
| rdagent-ethusdt-iter002 | ETHUSDT | 0.0091 | -0.989 | -1.425 | 0.0106 | 0 | False | `reports/wave5/rdagent/w5c-ethusdt/iteration_002.json` |
| rdagent-btcusdt-iter001 | BTCUSDT | 0.0128 | -0.711 | -2.749 | 0.0144 | 0 | False | `reports/wave5/rdagent/w5d-btcusdt/iteration_001.json` |

## Notes

Runs without a round-0 incumbent in `state.json` predate the `seed_incumbent` fix in `rdagent/src/yuka_rdagent/loop.py`; their round-1 `improved_incumbent` is vacuously true (there was no incumbent to beat). They are kept for visibility: `reports/wave5/rdagent/w5a-btcusdt`, `reports/wave5/rdagent/w5b-btcusdt`, `reports/wave5/rdagent/w5b-ethusdt`.

## Independent review corrections (2026-12-24)

- **`w5a` is incomplete, not a clean 1-iteration run**: its `scenario.json` requested
  2 iterations; the pre-fix loop died at loop 1 with a jinja `UndefinedError`.
  `--postprocess-only` masked the real return code as 0. Treat `w5a` as a
  pre-fix/incomplete record; valid post-fix seeded runs are `w5c-*` and `w5d-*`.
  `w5b-*` are valid executions but pre-`seed_incumbent` (round-1 "beats
  incumbent" is vacuous).
- **OOS feedback caveat**: the evaluator feeds OOS net metrics into RD-Agent
  feedback/incumbent decisions, so the old records' hardcoded
  `selection_used_oos=false` is wrong. The code now declares it `true` for
  future rounds; existing round records should be read as OOS-snooped. Cost
  sensitivity in old records was computed on the full sample; evaluator code
  now computes OOS cost sensitivity and OOS gross Sharpe for future runs.
- **Search budget**: the ledger has 50 Wave-5 RD-Agent attempts (50 unique
  trial ids, but 3 exact metric-pair duplicate clusters: 0002/0024, 0007/0022,
  0017/0043). Old round records used per-run N_eff 366-379; the actual
  cross-wave ledger total is 1,106 trial rows (w2/w3/w4 + wave5_matrix 644 +
  wave5_rdagent 50). All 10 round verdicts are still `reject`; the rejection
  direction is unchanged, but the pass/warn accounting is conservative.
- `implemented_code` in multi-factor rounds can be one factor's `factor.py`
  (same filename overwritten across sub-workspaces); inspect `proposed_factors`
  and the trial ledger, not just `implemented_code`.
- Secret redaction regex was tightened to require a non-alphanumeric boundary
  before `sk-`; the earlier regex mangled ordinary words such as
  "risk-adjusted". `tools/check_no_secrets.py` passes.

## Cost sensitivity (OOS net Sharpe at multiples of the 5bp fee + 2bp slippage)

| round | 0.5x | 1x | 1.5x | 2x | 3x |
|---|---|---|---|---|---|
| rdagent-btcusdt-iter001 | -0.757 | -1.185 | -1.611 | -2.037 | -2.888 |
| rdagent-btcusdt-iter001 | -0.390 | -0.963 | -1.536 | -2.107 | -3.247 |
| rdagent-btcusdt-iter002 | 0.003 | -0.614 | -1.231 | -1.849 | -3.083 |
| rdagent-ethusdt-iter001 | -0.036 | -0.142 | -0.247 | -0.353 | -0.564 |
| rdagent-ethusdt-iter002 | 0.707 | 0.207 | -0.292 | -0.791 | -1.789 |
| rdagent-btcusdt-iter001 | -0.843 | -1.673 | -2.502 | -3.331 | -4.984 |
| rdagent-btcusdt-iter002 | 0.712 | 0.073 | -0.565 | -1.204 | -2.480 |
| rdagent-ethusdt-iter001 | 0.025 | -0.506 | -1.036 | -1.567 | -2.627 |
| rdagent-ethusdt-iter002 | -0.118 | -1.095 | -2.071 | -3.045 | -4.980 |
| rdagent-btcusdt-iter001 | -0.211 | -1.276 | -2.340 | -3.403 | -5.526 |

## Credal verdicts

| record | verdict | point Sharpe | credal lower | blocking |
|---|---|---|---|---|
| `reports/wave5/rdagent/w5a-btcusdt/iteration_001.json` | **reject** | -1.653 | -5.872 | 5 |
| `reports/wave5/rdagent/w5b-btcusdt/iteration_001.json` | **reject** | -2.033 | -6.271 | 5 |
| `reports/wave5/rdagent/w5b-btcusdt/iteration_002.json` | **reject** | -2.152 | -4.699 | 5 |
| `reports/wave5/rdagent/w5b-ethusdt/iteration_001.json` | **reject** | 0.170 | -4.036 | 6 |
| `reports/wave5/rdagent/w5b-ethusdt/iteration_002.json` | **reject** | 0.402 | -1.867 | 4 |
| `reports/wave5/rdagent/w5c-btcusdt/iteration_001.json` | **reject** | -3.750 | -7.951 | 5 |
| `reports/wave5/rdagent/w5c-btcusdt/iteration_002.json` | **reject** | -1.372 | -6.253 | 5 |
| `reports/wave5/rdagent/w5c-ethusdt/iteration_001.json` | **reject** | -0.625 | -4.877 | 5 |
| `reports/wave5/rdagent/w5c-ethusdt/iteration_002.json` | **reject** | -1.425 | -4.105 | 5 |
| `reports/wave5/rdagent/w5d-btcusdt/iteration_001.json` | **reject** | -2.749 | -7.010 | 5 |

## Trials

Appended 0 trial rows in this invocation to `spec/trials/wave5_rdagent.jsonl` (ledger now holds 50 trial rows).

| trial | symbol | factor | formula | IS Sharpe | OOS Sharpe | selected |
|---|---|---|---|---|---|---|
| w5-rdagent-0001 | BTCUSDT | atr_norm_momentum_12 | `\text{TR}_t = \max\!\left(H_t - L_t,\; |H_t - C_{t-1}|,\; |L_t - C_{t-1}|\right), \qquad \` | -2.680 | -4.790 | False |
| w5-rdagent-0002 | BTCUSDT | volume_surge_ratio_24 | `\text{Factor}_t = \frac{V_t}{\frac{1}{24}\sum_{i=0}^{23} V_{t-i}}` | -6.682 | -6.639 | False |
| w5-rdagent-0003 | BTCUSDT | neg_realized_volatility_16 | `r_t = \ln\!\left(\frac{C_t}{C_{t-1}}\right), \qquad \text{Factor}_t = -\sqrt{\frac{1}{15}\` | -1.021 | -1.653 | True |
| w5-rdagent-0004 | BTCUSDT | mom_12h | `\frac{close_t}{close_{t-12}} - 1` | -1.642 | -3.615 | False |
| w5-rdagent-0005 | BTCUSDT | meanrev_24h_z | `-\frac{close_t - \mu_{24}(close)}{\sigma_{24}(close)}` | -4.547 | -4.424 | False |
| w5-rdagent-0006 | BTCUSDT | volume_weighted_mom_24h | `\frac{\sum_{i=0}^{23} volume_{t-i} \cdot \left(\frac{close_{t-i}}{close_{t-i-1}} - 1\right` | -0.559 | -2.033 | True |
| w5-rdagent-0007 | BTCUSDT | mom_24h | `\frac{close_t}{close_{t-24}} - 1` | -0.973 | -3.750 | False |
| w5-rdagent-0008 | BTCUSDT | meanrev_12h_z | `-\frac{close_t - \mu_{12}(close)}{\sigma_{12}(close)}` | -5.482 | -6.103 | False |
| w5-rdagent-0009 | BTCUSDT | yuka_mom_F4_16h | `F4_{t} = yuka\_ATR\_norm\_mom_{16}(t)` | -1.939 | -4.260 | False |
| w5-rdagent-0010 | BTCUSDT | yuka_meanrev_F8_16h | `F8_{t} = yuka\_meanrev_{16}(t)` | -4.075 | -4.090 | False |
| w5-rdagent-0011 | BTCUSDT | yuka_channel_F11_16h | `F11_{t} = yuka\_channel\_pos_{16}(t)` | -4.304 | -6.240 | False |
| w5-rdagent-0012 | BTCUSDT | yuka_trend_F13 | `F13_{t} = yuka\_fast\_slow\_trend(t)` | -0.064 | -2.152 | True |
| w5-rdagent-0013 | BTCUSDT | yuka_mom_spread_F4_F6 | `F4_{t} - F6_{t}` | -3.211 | -4.349 | False |
| w5-rdagent-0014 | ETHUSDT | neg_ret_24 | `\mathrm{neg\_ret\_24}_t = -\left(\frac{C_t}{C_{t-24}} - 1\right)` | -1.508 | -0.718 | False |
| w5-rdagent-0015 | ETHUSDT | vol_shock_24 | `\mathrm{vol\_shock\_24}_t = \frac{V_t}{\frac{1}{24}\sum_{k=0}^{23} V_{t-k}} - 1` | -5.879 | -4.415 | False |
| w5-rdagent-0016 | ETHUSDT | realized_vol_72 | `r_t = \frac{C_t}{C_{t-1}} - 1,\quad \mathrm{realized\_vol\_72}_t = \mathrm{std}\left(r_{t-` | -0.219 | 0.170 | True |
| w5-rdagent-0017 | ETHUSDT | channel_pos_64 | `\mathrm{channel\_pos\_64}_t = \frac{C_t - \min_{k=0}^{63} L_{t-k}}{\max_{k=0}^{63} H_{t-k}` | -0.871 | -0.067 | False |
| w5-rdagent-0018 | ETHUSDT | channel_pos_168 | `\mathrm{channel\_pos\_168}_t = \frac{C_t - \min_{k=0}^{167} L_{t-k}}{\max_{k=0}^{167} H_{t` | 0.149 | 0.402 | True |
| w5-rdagent-0019 | ETHUSDT | neg_ret_voladj_24 | `r_t = \frac{C_t}{C_{t-1}} - 1,\quad \sigma_{72,t} = \mathrm{std}\left(r_{t-71}, \ldots, r_` | -2.189 | -1.558 | False |
| w5-rdagent-0020 | ETHUSDT | clv_24 | `\mathrm{clv}_k = \mathrm{clip}\left(\frac{2 C_k - H_k - L_k}{H_k - L_k},\, -1,\, 1\right),` | -3.214 | -2.002 | False |
| w5-rdagent-0021 | ETHUSDT | volume_trend_24_168 | `\mathrm{volume\_trend\_24\_168}_t = \frac{\frac{1}{24}\sum_{k=0}^{23} V_{t-k}}{\frac{1}{16` | -0.481 | 0.907 | False |
| w5-rdagent-0022 | BTCUSDT | close_mom_24 | `close\_mom\_24_t = \frac{\$close_t}{\$close_{t-24}} - 1` | -0.973 | -3.750 | True |
| w5-rdagent-0023 | BTCUSDT | close_meanrev_24 | `close\_meanrev\_24_t = -\left( \frac{\$close_t}{\text{rolling\_mean}(\$close, 24)_t} - 1 \` | -2.549 | -1.700 | False |
| w5-rdagent-0024 | BTCUSDT | volume_shock_24 | `volume\_shock\_24_t = \frac{\$volume_t}{\text{rolling\_mean}(\$volume, 24)_t} - 1` | -6.682 | -6.639 | False |
| w5-rdagent-0025 | BTCUSDT | channel_pos_24 | `channel\_pos\_24_t = \frac{\$close_t - \text{rolling\_min}(\$low, 24)_t}{\text{rolling\_ma` | -2.845 | -5.425 | False |
| w5-rdagent-0026 | BTCUSDT | jump_ratio_48 | `jump\_ratio\_48_t = \frac{RV_t(48)}{BV_t(48)} - 1, \quad RV_t(48) = \sum_{i=1}^{48} r_{t-i` | -1.790 | -1.849 | False |
| w5-rdagent-0027 | BTCUSDT | ofi_72 | `ofi\_72_t = \frac{\sum_{i=1}^{72} \text{sign}(\$close_{t-i+1} - \$open_{t-i+1}) \cdot \$vo` | 0.637 | -1.372 | True |
| w5-rdagent-0028 | BTCUSDT | illiq_shock_72 | `illiq\_shock\_72_t = \frac{\text{rolling\_mean}(ILLIQ, 72)_t}{\text{rolling\_median}(ILLIQ` | -0.787 | -1.401 | False |
| w5-rdagent-0029 | BTCUSDT | skew_72 | `skew\_72_t = \frac{\frac{1}{72} \sum_{i=1}^{72} (r_{t-i+1} - \bar{r}_t)^3}{\left(\frac{1}{` | 0.079 | -0.157 | False |
| w5-rdagent-0030 | BTCUSDT | asym_120 | `asym\_120_t = \frac{\text{downside\_semivol}_t(120)}{\text{upside\_semivol}_t(120)} - 1, \` | -1.571 | -0.918 | False |
| w5-rdagent-0031 | ETHUSDT | MR_F7_12 | `\text{MR\_F7\_12}_t = -\frac{1}{12}\sum_{i=0}^{11} F7_{t-i}` | -0.764 | -0.174 | False |
| w5-rdagent-0032 | ETHUSDT | MR_F7_6 | `\text{MR\_F7\_6}_t = -\frac{1}{6}\sum_{i=0}^{5} F7_{t-i}` | -1.711 | -1.291 | False |
| w5-rdagent-0033 | ETHUSDT | MR_F7_24 | `\text{MR\_F7\_24}_t = -\frac{1}{24}\sum_{i=0}^{23} F7_{t-i}` | -0.439 | -0.625 | True |
| w5-rdagent-0034 | ETHUSDT | MOM_F2_4 | `\text{MOM\_F2\_4}_t = F2_t` | -4.031 | -3.501 | False |
| w5-rdagent-0035 | ETHUSDT | MOM_F1_4 | `\text{MOM\_F1\_4}_t = F1_t` | -6.186 | -5.575 | False |
| w5-rdagent-0036 | ETHUSDT | MOM_F3_4 | `\text{MOM\_F3\_4}_t = F3_t` | -2.781 | -1.742 | False |
| w5-rdagent-0037 | ETHUSDT | MOM_F4_4 | `\text{MOM\_F4\_4}_t = F4_t` | -1.833 | -0.971 | False |
| w5-rdagent-0038 | ETHUSDT | VOLSHOCK_24 | `\text{VOLSHOCK\_24}_t = \log\left(\frac{V_t}{\frac{1}{24}\sum_{i=0}^{23} V_{t-i}}\right)` | -6.954 | -4.988 | False |
| w5-rdagent-0039 | ETHUSDT | VOLSHOCK_12 | `\text{VOLSHOCK\_12}_t = \log\left(\frac{V_t}{\frac{1}{12}\sum_{i=0}^{11} V_{t-i}}\right)` | -7.404 | -5.550 | False |
| w5-rdagent-0040 | ETHUSDT | VOLSHOCK_48 | `\text{VOLSHOCK\_48}_t = \log\left(\frac{V_t}{\frac{1}{48}\sum_{i=0}^{47} V_{t-i}}\right)` | -6.352 | -4.892 | False |
| w5-rdagent-0041 | ETHUSDT | RANGE_F10_4 | `\text{RANGE\_F10\_4}_t = F10_t` | -7.878 | -7.191 | False |
| w5-rdagent-0042 | ETHUSDT | RANGE_F11_4 | `\text{RANGE\_F11\_4}_t = F11_t` | -3.777 | -2.647 | False |
| w5-rdagent-0043 | ETHUSDT | RANGE_F12_4 | `\text{RANGE\_F12\_4}_t = F12_t` | -0.871 | -0.067 | False |
| w5-rdagent-0044 | ETHUSDT | VS_7D | `\text{VS\_7D}_t = \log\left(\frac{V_t}{\frac{1}{7}\sum_{d=1}^{7} V_{t-24d}}\right)` | -6.048 | -4.048 | False |
| w5-rdagent-0045 | ETHUSDT | VOLREV_F7_12 | `\text{VOLREV\_F7\_12}_t = \text{MR\_F7\_12}_t \times \text{VS\_7D}_t = \left(-\frac{1}{12}` | -3.149 | -2.945 | False |
| w5-rdagent-0046 | ETHUSDT | VOLREG_F12 | `\text{VOLREG\_F12}_t = F12_t \times \left(\frac{\sigma_{12,t}}{\sigma_{48,t}} - 1\right)` | -0.989 | -1.425 | True |
| w5-rdagent-0047 | BTCUSDT | mr_F7_12 | `\mathrm{mr\_F7\_12}_t = -\frac{1}{W}\sum_{k=0}^{W-1} F7_{t-k}, \quad W = 12` | -0.711 | -2.749 | True |
| w5-rdagent-0048 | BTCUSDT | mom_8_vol24 | `\mathrm{mom\_8\_vol24}_t = \frac{\dfrac{C_t}{C_{t-8}} - 1}{\sigma_{24}(r_t) + \varepsilon}` | -3.245 | -5.135 | False |
| w5-rdagent-0049 | BTCUSDT | vol_surprise_24 | `\mathrm{vol\_surprise\_24}_t = \ln\!\left(\frac{V_t}{\dfrac{1}{W}\sum_{k=0}^{W-1} V_{t-k} ` | -7.947 | -7.643 | False |
| w5-rdagent-0050 | BTCUSDT | range_rev_4 | `\mathrm{range\_rev\_4}_t = -\frac{1}{W}\sum_{k=0}^{W-1} \frac{C_{t-k} - O_{t-k}}{H_{t-k} -` | -7.114 | -7.091 | False |

## Surprises (for `.field-guide/wave5-rdagent.md`)

1. **`KeyError: 'Current Result'` is not a yukaCTA bug.** RD-Agent's
   `process_results` does `pd.DataFrame(result)` then
   `rename(columns={"0": "Current Result"})`, which only matches a Series (or
   one-column frame) whose *name* is the **string** `"0"`. `None`, a nameless
   Series (column label `0`, an int) and a dict all make the rename a no-op and
   the formatter then raises. The stock qlib path only survives by accident: the
   mlflow metrics are round-tripped through `qlib_res.csv`, whose header is
   `0`. Reproduced and fixed in `yuka_rdagent.bridge.process_results_robust`,
   installed at runtime (`install_feedback_patch`) so it survives a fresh clone.
2. **A second, independent metric-name contract kills round 2.**
   `scenarios.qlib.prompts:{hypothesis_and_feedback,last_hypothesis_and_feedback,
   sota_hypothesis_and_feedback}` index `experiment.result` with
   `1day.excess_return_without_cost.*`. Our evaluator only emitted the
   `with_cost` names, so round 1 worked and round 2 died with a jinja
   `UndefinedError` before the LLM was called. Wave 3 never saw it because it
   only completed one iteration. Fixed by emitting the gross (without-cost)
   OOS aliases.
3. **Round 1 has no SOTA, so "beats the incumbent" was vacuously true.** The
   ported model was only ever measured as a based experiment from round 2 on
   and never entered `state.json`. `seed_incumbent` now measures the port up
   front and makes it the round-0 incumbent; the pre-fix runs are kept and
   flagged above.
4. **RD-Agent writes the API key into the driver log.** Its litellm backend
   logs the whole settings object, `openai_api_key='sk-...'` included.
   `run_loop.sh` now redacts the driver log, and the reports written before
   that were scrubbed; `tools/check_no_secrets.py` passes.
5. **Every round is cost-dominated.** Some factors have a positive *gross*
   Sharpe (e.g. w5c BTC iter 2 gross > 0) that turns negative at the declared
   5 bp fee + 2 bp slippage. ICs are 0.002–0.017, far too small to survive the
   cost ladder; Credal rejects all 10 rounds on deflated Sharpe, credal bounds,
   sample size, cost sensitivity and stability.
6. **The ported baseline itself is net-negative on this window** (BTC OOS net
   Sharpe −0.991, ETH −0.145), so "beat the incumbent" is a low bar that no
   mined factor cleared in the seeded runs.
