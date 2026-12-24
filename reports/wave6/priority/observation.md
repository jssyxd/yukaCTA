# Wave 6 Observation — Priority Matrix with Validation-Only Selection

Research iteration only. Nothing is promoted. The sealed holdout `2025-12-20T00:00:00Z` is never read; every fold window is asserted to end before it and the bars are cut at the holdout boundary.

## Scope and pre-registered grids

| family | strategy | timeframe | candidates |
|---|---|---|---:|
| market_regime_1h | `market-regime-transition-map-strategy` | 1h | 4 |
| smart_trend_4h | `smart-trend-candles-strategy` | 4h | 4 |
| market_regime_4h | `market-regime-transition-map-strategy` | 4h | 4 |
| smart_trend_1h | `smart-trend-candles-strategy` | 1h | 4 |

Candidates (validated before test):

- **market_regime_1h**: `default (default)`={"fast_len": 12, "slow_len": 34}, `fast`={"fast_len": 8, "slow_len": 24}, `slow`={"fast_len": 16, "slow_len": 48}, `x_loose`={"x_eff": 55.0, "x_gap": 52.0}
- **smart_trend_4h**: `balanced (default)`={"sens_opt": "Balanced"}, `fast`={"sens_opt": "Fast"}, `smooth`={"sens_opt": "Smooth"}, `swing`={"sens_opt": "Swing"}
- **market_regime_4h**: `default (default)`={"fast_len": 12, "slow_len": 34}, `fast`={"fast_len": 8, "slow_len": 24}, `slow`={"fast_len": 16, "slow_len": 48}, `x_loose`={"x_eff": 55.0, "x_gap": 52.0}
- **smart_trend_1h**: `balanced (default)`={"sens_opt": "Balanced"}, `fast`={"sens_opt": "Fast"}, `smooth`={"sens_opt": "Smooth"}, `swing`={"sens_opt": "Swing"}

Selection rule: for each fold, candidates are scored by net Sharpe on that fold's validation window (`sizing=full`, Bybit baseline cost + funding); the winner (ties prefer the default row) is then replayed on the test window. Candidate evaluation and test slicing are separate and causal.

## Folds and holdout boundary

| timeframe | folds | first test start | last test end | holdout start | all end before holdout |
|---|---:|---|---|---|---|
| 1h | 12 | 2022-07-23T23:00:00Z | 2025-12-19T18:00:00Z | 2025-12-20T00:00:00Z | True |
| 4h | 9 | 2022-08-05T08:00:00Z | 2025-12-19T08:00:00Z | 2025-12-20T00:00:00Z | True |

## Validation selection summary

| family | symbol | folds | selected candidates |
|---|---|---:|---|
| market_regime_1h | BTCUSDT | 12 | default:2, fast:5, slow:5 |
| market_regime_1h | ETHUSDT | 12 | default:2, fast:4, slow:2, x_loose:4 |
| market_regime_1h | BNBUSDT | 12 | default:5, fast:4, slow:1, x_loose:2 |
| market_regime_1h | SOLUSDT | 12 | default:2, fast:3, slow:3, x_loose:4 |
| market_regime_1h | XRPUSDT | 12 | default:3, fast:4, slow:1, x_loose:4 |
| market_regime_1h | DOGEUSDT | 12 | default:3, fast:3, slow:4, x_loose:2 |
| market_regime_1h | ADAUSDT | 12 | default:5, fast:2, slow:3, x_loose:2 |
| market_regime_1h | LINKUSDT | 12 | default:2, fast:4, slow:6 |
| market_regime_1h | AVAXUSDT | 12 | default:2, fast:4, slow:2, x_loose:4 |
| smart_trend_4h | BTCUSDT | 9 | balanced:1, fast:2, smooth:1, swing:5 |
| smart_trend_4h | ETHUSDT | 9 | balanced:2, fast:3, smooth:1, swing:3 |
| smart_trend_4h | BNBUSDT | 9 | balanced:3, fast:4, swing:2 |
| smart_trend_4h | SOLUSDT | 9 | balanced:5, fast:2, smooth:1, swing:1 |
| smart_trend_4h | XRPUSDT | 9 | balanced:1, fast:4, smooth:1, swing:3 |
| smart_trend_4h | DOGEUSDT | 9 | balanced:3, fast:2, smooth:3, swing:1 |
| smart_trend_4h | ADAUSDT | 9 | balanced:3, fast:3, smooth:2, swing:1 |
| smart_trend_4h | LINKUSDT | 9 | balanced:2, fast:2, smooth:4, swing:1 |
| smart_trend_4h | AVAXUSDT | 9 | fast:3, smooth:5, swing:1 |
| market_regime_4h | BTCUSDT | 9 | default:4, fast:3, x_loose:2 |
| market_regime_4h | ETHUSDT | 9 | default:4, fast:2, slow:2, x_loose:1 |
| market_regime_4h | BNBUSDT | 9 | default:5, fast:2, slow:1, x_loose:1 |
| market_regime_4h | SOLUSDT | 9 | default:5, fast:2, slow:2 |
| market_regime_4h | XRPUSDT | 9 | default:3, fast:4, slow:1, x_loose:1 |
| market_regime_4h | DOGEUSDT | 9 | default:4, slow:3, x_loose:2 |
| market_regime_4h | ADAUSDT | 9 | default:3, fast:2, slow:2, x_loose:2 |
| market_regime_4h | LINKUSDT | 9 | default:2, fast:2, slow:3, x_loose:2 |
| market_regime_4h | AVAXUSDT | 9 | default:5, slow:1, x_loose:3 |
| smart_trend_1h | BTCUSDT | 12 | balanced:1, fast:4, smooth:1, swing:6 |
| smart_trend_1h | ETHUSDT | 12 | balanced:3, fast:2, smooth:4, swing:3 |
| smart_trend_1h | BNBUSDT | 12 | balanced:4, fast:1, smooth:2, swing:5 |
| smart_trend_1h | SOLUSDT | 12 | balanced:3, fast:4, swing:5 |
| smart_trend_1h | XRPUSDT | 12 | balanced:4, fast:4, smooth:1, swing:3 |
| smart_trend_1h | DOGEUSDT | 12 | balanced:3, fast:2, smooth:3, swing:4 |
| smart_trend_1h | ADAUSDT | 12 | balanced:2, fast:3, smooth:4, swing:3 |
| smart_trend_1h | LINKUSDT | 12 | balanced:1, fast:2, smooth:5, swing:4 |
| smart_trend_1h | AVAXUSDT | 12 | balanced:2, fast:5, smooth:2, swing:3 |

## Nautilus slices and reconciliation

| family | sizing | slices | ok | reconciled | errors | pooled records |
|---|---|---:|---:|---:|---:|---:|
| market_regime_1h | full | 108 | 108 | 108 | 0 | 9 |
| market_regime_1h | vol_target | 108 | 108 | 108 | 0 | 9 |
| smart_trend_4h | full | 81 | 81 | 81 | 0 | 9 |
| smart_trend_4h | vol_target | 81 | 81 | 81 | 0 | 9 |
| market_regime_4h | full | 81 | 81 | 81 | 0 | 9 |
| market_regime_4h | vol_target | 81 | 81 | 81 | 0 | 9 |
| smart_trend_1h | full | 108 | 108 | 108 | 0 | 9 |
| smart_trend_1h | vol_target | 108 | 108 | 108 | 0 | 9 |

No slice failed and every slice reconciled against the share ledger.

## Risk overlay and cost ladder

- `full`: default `sizing="full"` (no risk scaling).
- `vol_target`: `sizing="vol_target"`, target_vol=0.1, vol_window={'1h': 720, '4h': 180}, max_leverage=1.0.
- `vol_target_guard`: `vol_target` plus the causal drawdown breaker (max_drawdown=0.2, recover_at=0.05, cooldown_bars=0) applied to the signal using a shadow equity path. The helper is implemented and tested in `src/yuka/test_wave6_priority.py`; the main 4-family matrix was run with `full` and `vol_target` to bound runtime.
- Cost ladder: event-driven share ledger at 0.5x/1x/1.5x/2x/3x Bybit baseline fee+slippage plus a gross zero-cost reference.

## Pooled OOS results (9 assets)

| family | sizing | asset | point Sharpe | LCB Sharpe | clusters | S_worst | DSR | adj p | verdict | n_trades | max DD | PF |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| market_regime_1h | full | ADAUSDT | 0.24386757161458572 | -0.5039045102128918 | 35 | -3.410859 | 0.000834 | 1.0 | reject | 304 | -0.2223305811455133 | 1.0221535413811025 |
| market_regime_1h | full | AVAXUSDT | 0.17809514706296722 | -0.9349482076013652 | 35 | -3.48603 | 0.000572 | 1.0 | reject | 310 | -0.27706512870405275 | 1.0158092229725628 |
| market_regime_1h | full | BNBUSDT | 0.4721033227644276 | -0.8767572453920162 | 35 | -3.132969 | 0.002699 | 1.0 | reject | 329 | -0.26122148062886885 | 1.0437850574567542 |
| market_regime_1h | full | BTCUSDT | 1.441630914343482 | 0.35894151620148723 | 35 | -2.096488 | 0.086679 | 1.0 | reject | 289 | -0.22930729407663553 | 1.1334674405168572 |
| market_regime_1h | full | DOGEUSDT | 0.7658741536538994 | -0.3880379822755144 | 35 | -2.867653 | 0.008245 | 1.0 | reject | 315 | -0.28299237082211015 | 1.0742731780933805 |
| market_regime_1h | full | ETHUSDT | 1.4627949272249687 | 0.42331806760991286 | 35 | -2.102818 | 0.087942 | 1.0 | reject | 318 | -0.22681323195576586 | 1.1362728722828306 |
| market_regime_1h | full | LINKUSDT | 0.9814944629912131 | 0.1400889995003358 | 35 | -2.636516 | 0.017844 | 1.0 | reject | 294 | -0.18414336635827455 | 1.0947990344186012 |
| market_regime_1h | full | SOLUSDT | 1.0213897903156093 | -0.05702926298665765 | 35 | -2.550875 | 0.02276 | 1.0 | reject | 299 | -0.2100448566061741 | 1.096688556175633 |
| market_regime_1h | full | XRPUSDT | 0.850122683939753 | -0.5687965978971417 | 35 | -2.62199 | 0.013326 | 1.0 | reject | 327 | -0.25235184249736176 | 1.088668609832853 |
| market_regime_1h | vol_target | ADAUSDT | 0.11418285613003318 | -0.5824221108766218 | 35 | -3.542006 | 0.00044 | 1.0 | reject | 1880 | -0.028483368198980896 | 1.0110287524600192 |
| market_regime_1h | vol_target | AVAXUSDT | 0.01473792208104289 | -1.1277502896468814 | 35 | -3.651602 | 0.000249 | 1.0 | reject | 1873 | -0.02945952204811253 | 1.0014190651987358 |
| market_regime_1h | vol_target | BNBUSDT | 0.480927399715591 | -0.7474419834210193 | 35 | -3.132242 | 0.00279 | 1.0 | reject | 1981 | -0.05170317534245972 | 1.0469141819058365 |
| market_regime_1h | vol_target | BTCUSDT | 1.5070333281423278 | 0.19713186835356486 | 35 | -1.975353 | 0.10875 | 1.0 | reject | 2210 | -0.037776891387314104 | 1.15339537242256 |
| market_regime_1h | vol_target | DOGEUSDT | 0.9507842402159288 | -0.17999127243507299 | 35 | -2.672001 | 0.01645 | 1.0 | reject | 1804 | -0.04276412189080803 | 1.1014696916730007 |
| market_regime_1h | vol_target | ETHUSDT | 1.0803264688801795 | 0.12859478088386456 | 35 | -2.494288 | 0.028529 | 1.0 | reject | 2142 | -0.031114574659860228 | 1.1069069793648623 |
| market_regime_1h | vol_target | LINKUSDT | 0.7113730121201486 | -0.25537383893393667 | 35 | -2.927755 | 0.006385 | 1.0 | reject | 1820 | -0.026468253834961986 | 1.0704743752978088 |
| market_regime_1h | vol_target | SOLUSDT | 1.1601026572458377 | 0.07931651566868218 | 35 | -2.407423 | 0.035969 | 1.0 | reject | 1986 | -0.028608579820978863 | 1.117883113129991 |
| market_regime_1h | vol_target | XRPUSDT | 0.6311483912868499 | -0.5315740447128687 | 35 | -2.915301 | 0.005254 | 1.0 | reject | 1951 | -0.041406840594258365 | 1.0678781170434293 |
| smart_trend_4h | full | ADAUSDT | -0.41028548474057613 | -1.8308957645604886 | 28 | -4.684678 | 2.7e-05 | 1.0 | reject | 105 | -0.7262388977417986 | 0.9637438832136248 |
| smart_trend_4h | full | AVAXUSDT | 1.4319576556107738 | -0.4655536492260183 | 28 | -2.762257 | 0.037709 | 1.0 | reject | 89 | -0.43153933707121783 | 1.139274045210344 |
| smart_trend_4h | full | BNBUSDT | 0.1407347452055934 | -0.8295618438996183 | 28 | -4.108994 | 0.000405 | 1.0 | reject | 99 | -0.2926059371447445 | 1.0122569642724095 |
| smart_trend_4h | full | BTCUSDT | 0.2306641233769986 | -1.4141117304043513 | 28 | -4.009457 | 0.000622 | 1.0 | reject | 74 | -0.4373590659371194 | 1.02103858503836 |
| smart_trend_4h | full | DOGEUSDT | 0.25866681894946264 | -1.2204843116148096 | 28 | -4.003652 | 0.000636 | 1.0 | reject | 85 | -0.39589793864886047 | 1.02348003145411 |
| smart_trend_4h | full | ETHUSDT | 0.12330540546104758 | -1.1373499954384114 | 28 | -4.119478 | 0.000383 | 1.0 | reject | 88 | -0.488832565288863 | 1.0103727013035833 |
| smart_trend_4h | full | LINKUSDT | 1.0863307285197938 | 0.12935364190685963 | 28 | -3.129454 | 0.013576 | 1.0 | reject | 76 | -0.3824289020828181 | 1.0956198546080855 |
| smart_trend_4h | full | SOLUSDT | 1.740537636766189 | 0.3408001708028272 | 28 | -2.414739 | 0.0869 | 1.0 | reject | 86 | -0.403176800504931 | 1.17100080298184 |
| smart_trend_4h | full | XRPUSDT | 0.46157530697054394 | -0.8097963624864686 | 28 | -3.63877 | 0.001595 | 1.0 | reject | 106 | -0.38811227922480085 | 1.0476888759362701 |
| smart_trend_4h | vol_target | ADAUSDT | 0.16933909482637718 | -1.2647639592272775 | 28 | -4.081892 | 0.000426 | 1.0 | reject | 1338 | -0.08607058719888416 | 1.0174840837608556 |
| smart_trend_4h | vol_target | AVAXUSDT | 0.9205900461065568 | -1.1308100273432082 | 28 | -3.245562 | 0.00811 | 1.0 | reject | 1372 | -0.07963265333779068 | 1.0983534908040202 |
| smart_trend_4h | vol_target | BNBUSDT | 0.18650025014583582 | -0.9539844451745012 | 28 | -4.064183 | 0.000494 | 1.0 | reject | 1462 | -0.049457598703602 | 1.0174262350720051 |
| smart_trend_4h | vol_target | BTCUSDT | 1.1855865700540984 | -0.9317362506257643 | 28 | -2.975843 | 0.020642 | 1.0 | reject | 1545 | -0.07343936525829708 | 1.1242915898152575 |
| smart_trend_4h | vol_target | DOGEUSDT | -0.060513598731444976 | -1.6616258901928007 | 28 | -4.318275 | 0.000153 | 1.0 | reject | 1377 | -0.0761779593039541 | 0.9939550940456113 |
| smart_trend_4h | vol_target | ETHUSDT | -0.03876776985827519 | -1.828981736985987 | 28 | -4.283791 | 0.000184 | 1.0 | reject | 1602 | -0.12639374348109111 | 0.9963771652141814 |
| smart_trend_4h | vol_target | LINKUSDT | 1.0207278415747463 | -0.07029058214587053 | 28 | -3.219943 | 0.010793 | 1.0 | reject | 1500 | -0.04178255765787575 | 1.095209168277316 |
| smart_trend_4h | vol_target | SOLUSDT | 1.0662547288194757 | -0.24531469421311958 | 28 | -3.170102 | 0.013052 | 1.0 | reject | 1347 | -0.052258721345362025 | 1.1104488186524766 |
| smart_trend_4h | vol_target | XRPUSDT | 0.7002194764629356 | -0.6827470200198098 | 28 | -3.375106 | 0.004118 | 1.0 | reject | 1648 | -0.060298377896255584 | 1.0765210377782086 |
| market_regime_4h | full | ADAUSDT | 0.24427734313235894 | -1.3612384937677249 | 28 | -4.033912 | 0.000508 | 1.0 | reject | 62 | -0.3105103914297427 | 1.0485545715912512 |
| market_regime_4h | full | AVAXUSDT | -0.05243274880648161 | -1.1274530461597652 | 28 | -4.363151 | 0.000128 | 1.0 | reject | 61 | -0.36632538647429 | 0.990065828952994 |
| market_regime_4h | full | BNBUSDT | 0.12940782733439066 | -0.6863470489185977 | 28 | -4.170511 | 0.000325 | 1.0 | reject | 48 | -0.21443060247567058 | 1.0259171338067783 |
| market_regime_4h | full | BTCUSDT | 0.9398871777395738 | -0.7644207027599039 | 28 | -3.398529 | 0.007545 | 1.0 | reject | 52 | -0.11426509085197256 | 1.2093981768478579 |
| market_regime_4h | full | DOGEUSDT | 0.5886814105303346 | -0.61644190156375 | 28 | -3.641873 | 0.002163 | 1.0 | reject | 52 | -0.23797128871564166 | 1.137678650499147 |
| market_regime_4h | full | ETHUSDT | 1.052671419971067 | -0.6805178775633928 | 28 | -3.122468 | 0.012249 | 1.0 | reject | 38 | -0.1720417420281536 | 1.249630476497483 |
| market_regime_4h | full | LINKUSDT | 0.45978010910465084 | -0.4779640956160479 | 28 | -3.797026 | 0.001248 | 1.0 | reject | 56 | -0.32437527667529586 | 1.0902515836443831 |
| market_regime_4h | full | SOLUSDT | 1.1394665036848528 | -0.07129906341875596 | 28 | -3.131303 | 0.01464 | 1.0 | reject | 50 | -0.2475203986959087 | 1.2320346709031094 |
| market_regime_4h | full | XRPUSDT | 0.16529506551455625 | -1.0590732063385482 | 28 | -4.118256 | 0.00037 | 1.0 | reject | 70 | -0.3059902494496086 | 1.030154015277533 |
| market_regime_4h | vol_target | ADAUSDT | 0.3158559023913213 | -1.5231679198784254 | 28 | -3.894593 | 0.000705 | 1.0 | reject | 321 | -0.042688630317255116 | 1.0709798026298216 |
| market_regime_4h | vol_target | AVAXUSDT | -0.03272513548754048 | -1.204602405856751 | 28 | -4.342294 | 0.00014 | 1.0 | reject | 313 | -0.044228745692115545 | 0.9935456134515375 |
| market_regime_4h | vol_target | BNBUSDT | 0.6231187864133401 | -0.48288990687222705 | 28 | -3.733322 | 0.002391 | 1.0 | reject | 264 | -0.04140145415384844 | 1.151154860941717 |
| market_regime_4h | vol_target | BTCUSDT | 1.1200625191331586 | -1.0179682919009918 | 28 | -2.941691 | 0.016887 | 1.0 | reject | 344 | -0.02398870749537141 | 1.3074907455865112 |
| market_regime_4h | vol_target | DOGEUSDT | 0.43794380506936803 | -0.8217727764548971 | 28 | -3.812607 | 0.001174 | 1.0 | reject | 221 | -0.03845171840926598 | 1.105273569814678 |
| market_regime_4h | vol_target | ETHUSDT | 1.142899370941932 | -0.792969743861662 | 28 | -2.730594 | 0.021394 | 1.0 | reject | 294 | -0.023898885422703242 | 1.313715722235226 |
| market_regime_4h | vol_target | LINKUSDT | 0.01564874188483685 | -0.8681879013966219 | 28 | -4.288416 | 0.000178 | 1.0 | reject | 343 | -0.04367105053098774 | 1.003015064092311 |
| market_regime_4h | vol_target | SOLUSDT | 0.6759613511801277 | -0.666118712608317 | 28 | -3.605461 | 0.002999 | 1.0 | reject | 311 | -0.033678435871507095 | 1.1482073108154556 |
| market_regime_4h | vol_target | XRPUSDT | 0.2821392045783215 | -0.8143621792717846 | 28 | -4.006672 | 0.000613 | 1.0 | reject | 374 | -0.03441360713192887 | 1.0559343800143461 |
| smart_trend_1h | full | ADAUSDT | 0.3110415196460001 | -0.5760879077549623 | 35 | -3.446372 | 0.000704 | 1.0 | reject | 428 | -0.41146089653266815 | 1.0136230321654136 |
| smart_trend_1h | full | AVAXUSDT | 0.6761232405963993 | -0.49479348880639806 | 35 | -3.078305 | 0.0036 | 1.0 | reject | 503 | -0.5197467596485597 | 1.0309388003527982 |
| smart_trend_1h | full | BNBUSDT | 0.3186746982550989 | -0.8484851031909285 | 35 | -3.420742 | 0.000784 | 1.0 | reject | 408 | -0.42398176143627886 | 1.0141469830509147 |
| smart_trend_1h | full | BTCUSDT | 1.502243762340428 | 0.33318356376096186 | 35 | -2.206197 | 0.070142 | 1.0 | reject | 434 | -0.2694728308697292 | 1.075701767353091 |
| smart_trend_1h | full | DOGEUSDT | 0.4849326793839276 | -0.6895923405628832 | 35 | -3.24968 | 0.001639 | 1.0 | reject | 435 | -0.7087525456417166 | 1.023626160394856 |
| smart_trend_1h | full | ETHUSDT | 1.2986765614507705 | 0.11304404664342801 | 35 | -2.402399 | 0.038999 | 1.0 | reject | 435 | -0.35419155745245556 | 1.0638710411753725 |
| smart_trend_1h | full | LINKUSDT | 1.0238638804597477 | 0.10182001167715954 | 35 | -2.730923 | 0.01409 | 1.0 | reject | 375 | -0.42180599936464314 | 1.0454251235705794 |
| smart_trend_1h | full | SOLUSDT | 0.7220932552094357 | -0.1210986858405222 | 35 | -3.014842 | 0.004683 | 1.0 | reject | 462 | -0.4202568143849702 | 1.0355510382533348 |
| smart_trend_1h | full | XRPUSDT | 0.9702121544992245 | 0.03665217254879969 | 35 | -2.682382 | 0.013163 | 1.0 | reject | 503 | -0.3118042050528703 | 1.051259486812859 |
| smart_trend_1h | vol_target | ADAUSDT | 0.532095260130072 | -0.3903836255633776 | 35 | -3.223723 | 0.001973 | 1.0 | reject | 7745 | -0.05358173421140766 | 1.024797648891332 |
| smart_trend_1h | vol_target | AVAXUSDT | 0.18665035580018863 | -0.9222577054819251 | 35 | -3.575344 | 0.000367 | 1.0 | reject | 7466 | -0.10303630649438156 | 1.009118656905158 |
| smart_trend_1h | vol_target | BNBUSDT | 0.5016931705397158 | -0.6338587138384213 | 35 | -3.230402 | 0.001846 | 1.0 | reject | 8332 | -0.08651167374075219 | 1.023728028984042 |
| smart_trend_1h | vol_target | BTCUSDT | 1.5331921609845394 | 0.29135152228480854 | 35 | -2.160519 | 0.077459 | 1.0 | reject | 7710 | -0.04674122680354109 | 1.0815307369233733 |
| smart_trend_1h | vol_target | DOGEUSDT | 0.480892277694226 | -0.762311329723221 | 35 | -3.226355 | 0.001635 | 1.0 | reject | 7441 | -0.09735030217866703 | 1.0258606609786567 |
| smart_trend_1h | vol_target | ETHUSDT | 1.2738931890901868 | 0.003108856035928733 | 35 | -2.411419 | 0.036736 | 1.0 | reject | 7486 | -0.06313616104058839 | 1.066555612859827 |
| smart_trend_1h | vol_target | LINKUSDT | 1.0098848054581064 | -0.01671845818771469 | 35 | -2.745778 | 0.013387 | 1.0 | reject | 7851 | -0.05729075173055698 | 1.0479354342532272 |
| smart_trend_1h | vol_target | SOLUSDT | 0.3929593589377383 | -0.5559051694374473 | 35 | -3.347172 | 0.001099 | 1.0 | reject | 7218 | -0.05540870822428434 | 1.019622463613816 |
| smart_trend_1h | vol_target | XRPUSDT | 0.48854311242160264 | -0.5034850418358953 | 35 | -3.155944 | 0.001784 | 1.0 | reject | 7655 | -0.06248231207421773 | 1.027419215737183 |

## 9-asset summary versus Wave 5/5b baseline (default params, 4+5 assets)

Wave 5 baseline values are read from `reports/wave5` (BTC/ETH/BNB/SOL) and `reports/wave5b` (XRP/DOGE/ADA/LINK/AVAX) pooled summaries.

| family | variant | mean point Sharpe | positive/9 | mean LCB | LCB>0 | mean max DD | mean PF |
|---|---|---:|---:|---:|---:|---:|---:|
| market_regime_1h | wave5_baseline | 0.7539 | 9/9 | -0.3322 | 4/9 | - | - |
| market_regime_1h | full | 0.8242 | 9/9 | -0.2675 | 3/9 | -0.2385 | 1.0887 |
| market_regime_1h | vol_target | 0.7390 | 9/9 | -0.3355 | 3/9 | -0.0353 | 1.0705 |
| smart_trend_4h | wave5_baseline | 0.6133 | 8/9 | -0.6462 | 2/9 | - | - |
| smart_trend_4h | full | 0.5626 | 8/9 | -0.8042 | 2/9 | -0.4385 | 1.0235 |
| smart_trend_4h | vol_target | 0.5722 | 7/9 | -0.9745 | 0/9 | -0.0717 | 1.0765 |
| market_regime_4h | wave5_baseline | 0.6656 | 8/9 | -0.6221 | 0/9 | - | - |
| market_regime_4h | full | 0.5186 | 8/9 | -0.7605 | 0/9 | -0.2548 | 1.0903 |
| market_regime_4h | vol_target | 0.5090 | 8/9 | -0.9102 | 0/9 | -0.0363 | 1.1053 |
| smart_trend_1h | wave5_baseline | 0.4708 | 8/9 | -0.6354 | 0/9 | - | - |
| smart_trend_1h | full | 0.8120 | 9/9 | -0.2384 | 4/9 | -0.4268 | 1.0356 |
| smart_trend_1h | vol_target | 0.7111 | 9/9 | -0.3878 | 2/9 | -0.0695 | 1.0259 |

## Cost ladder (mean pooled net Sharpe across assets)

| family | variant | 0.5x | 1x | 1.5x | 2x | 3x | gross |
|---|---|---:|---:|---:|---:|---:|---:|
| market_regime_1h | full | 1.0373 | 0.8242 | 0.6111 | 0.3983 | -0.0257 | 1.2502 |
| market_regime_1h | vol_target | 0.9580 | 0.7390 | 0.5200 | 0.3014 | -0.1337 | 1.1768 |
| smart_trend_4h | full | 0.6056 | 0.5626 | 0.5196 | 0.4766 | 0.3907 | 0.6486 |
| smart_trend_4h | vol_target | 0.6225 | 0.5722 | 0.5219 | 0.4716 | 0.3710 | 0.6728 |
| market_regime_4h | full | 0.5687 | 0.5186 | 0.4684 | 0.4183 | 0.3180 | 0.6187 |
| market_regime_4h | vol_target | 0.5605 | 0.5090 | 0.4574 | 0.4058 | 0.3026 | 0.6119 |
| smart_trend_1h | full | 0.9776 | 0.8120 | 0.6465 | 0.4811 | 0.1509 | 1.1431 |
| smart_trend_1h | vol_target | 0.8934 | 0.7111 | 0.5288 | 0.3466 | -0.0171 | 1.0756 |

## Key findings

- **All 756 test slices (378 folds x 2 sizing variants) passed Nautilus
  reconciliation against the share ledger; 0 error rows.** All 72 pooled
  records are `reject` under the Credal deflation with 1,796 prior trials plus
  the Wave 6 trial rows (4,136 total at finish); no candidate is promoted.
-   **Priority 1 (`market_regime_1h`)** improved mean 9-asset point Sharpe from
  the Wave 5/5b default baseline 0.7539 to 0.8242 under `full` (9/9 positive,
  LCB-positive assets 3/9 vs 4/9), and to 0.7390 under `vol_target` (9/9
  positive, 3/9 positive LCB). The vol-target overlay cut mean max drawdown
  from -0.2385 to -0.0353; this is largely mechanical de-leveraging (target
  volatility 0.10 against high realized crypto volatility), not evidence by
  itself of a better return/risk edge.
- **Priority 2 (`smart_trend_4h`)** was roughly flat in mean point Sharpe
  (baseline 0.6133 -> 0.5626 `full`, 0.5722 `vol_target`; 8/9 positive under
  `full`, 7/9 under `vol_target`) and worsens mean LCB (-0.6462 -> -0.8042 /
  -0.9745). Vol-target cuts mean max drawdown from -0.4385 to -0.0717 but the
  4h sample has only 9 folds / 28 monthly clusters, so the LCB is fragile.
- **Priority 3 (`market_regime_4h`)** did not improve: mean point Sharpe
  0.6656 baseline -> 0.5186 `full`, 0.5090 `vol_target` (8/9 positive both),
  0/9 positive LCB; mean max drawdown falls from -0.2548 to -0.0363 with
  vol-target.
- **Priority 4 (`smart_trend_1h`)** improved the most: mean point Sharpe
  0.4708 baseline -> 0.8120 `full` (9/9 positive, 4/9 positive LCB vs 0/9
  baseline) and 0.7111 `vol_target` (9/9 positive, 2/9 positive LCB). Mean LCB
  improves from -0.6354 to -0.2384 (`full`) / -0.3878 (`vol_target`).
- **Validation-only selection does not rescue the 4h families.** Selection
  picks are spread across all four candidates rather than collapsing on one
  winner (e.g. `smart_trend_4h`: fast 25, balanced 20, smooth 18, swing 18
  across 81 fold-selections), which is consistent with validation noise on
  180-bar 4h validation windows.
- **Zero-trade folds are real and left visible.** 27 of 756 per-fold rows have
  `n_trades = 0` (all in `market_regime_4h`) and therefore an undefined
  `profit_factor` (blank CSV cell); they are still `status=ok`,
  `reconciled=true` rows and are not dropped from the pooled totals.

## Files and provenance

- Runner: `tools/run_wave6_priority.py`
- Risk helper: `src/yuka/risk.py`; tests: `src/yuka/test_wave6_priority.py`
- Pre-registered grids/selection: `src/yuka/wave6/priority.py`
- Per-fold rows: `reports/wave6/priority/stage_table.csv`
- Pooled rows: `reports/wave6/priority/pooled_summary.csv`
- Selection rows: `reports/wave6/priority/selection_table.csv`
- Round records and verdicts: `reports/wave6/priority/rounds/`
- Append-only trial ledger: `spec/trials/wave6_priority.jsonl` (prior trials=1796, total at finish=4136)

  Pooled Credal verdicts: 72 (72 reject).

  ## Independent review corrections (2026-12-24)

  - **N_eff undercount (P1):** this wave and Wave 6 ML ran concurrently, so
    each used prior=1,796 without the other's rows. The true total after both
    waves is **4,343** trial rows (1,796 prior + 2,340 priority + 207 ML), not
    4,136. Existing DSR/S_worst values are therefore mildly optimistic on the
    search-size axis; the verdict direction is unchanged (all 72 reject).
    Recompute the prior dynamically over all `spec/trials/*.jsonl` before a
    future promotion review.
  - **Risk overlay framing:** the vol-target drawdown reduction is mainly
    exposure scaling, as noted above; `vol_target_guard` is implemented and
    unit-tested but was **not** run in the main 4-family matrix (the run used
    `full` and `vol_target` only).
  - **Zero-trade folds:** 27 market-regime 4h fold rows have `n_trades=0` and
    undefined profit factor; they remain visible and are not dropped.
  - **Metadata caveats:** `signal_lag_bars` is recorded as 0 in some records
    even though the causal signal already implies next-open execution (so the
    effective lag is conservative); `sharpe_is_annual` is the validation
    mean Sharpe in this runner.
