# Data Preparation Checklist

- [ ] Canonical lake path resolved; legacy data rejected.
- [ ] Bars indexed by UTC close, sorted, unique, no NaT, no future bars.
- [ ] `ts_init - ts_event == timeframe` for every bar.
- [ ] Funding/OI joined point-in-time; multi-settlement bars summed.
- [ ] Symbols share a verified grid before matrix comparison.
- [ ] Timeframe annualisation factor computed from bar minutes.
- [ ] Holdout bounds frozen; train/val artifact physically excludes holdout.
- [ ] Dataset manifest has sha256, rows, symbols, timeframe, feature list, rule hash.
- [ ] Feature coverage and label NaN rates reported per fold.
- [ ] Data contract script exits 0; negative test fails loudly.
