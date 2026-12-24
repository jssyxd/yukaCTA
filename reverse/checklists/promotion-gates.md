# Promotion Gates

A strategy is never live from a backtest. Promotion ladder:

| Gate | Requirement |
|---|---|
| G0 source | license/access documented; no protected code redistributed |
| G1 port | causal port tests pass; no lookahead |
| G2 data | contract passes; holdout sealed; correct annualisation |
| G3 matrix | strategy × asset × timeframe × rolling folds complete; failures visible |
| G4 execution | Nautilus/share-ledger reconciliation passes |
| G5 costs | survives 2x base costs; break-even reported; funding included |
| G6 statistics | pooled OOS meets minimum power; per-fold stability acceptable |
| G7 Credal | `accept` or `accept_with_caution` with warnings resolved; `S_worst > 0` |
| G8 generalization | survives another asset/timeframe/regime or is explicitly scoped |
| G9 holdout | separate untouched holdout protocol opened only now |
| G10 forward | paper/prospective run, then small live size with kill switches |

Never skip G2–G7 by doing a bigger parameter search.
