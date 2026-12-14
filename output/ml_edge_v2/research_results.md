# Forex ML research results — 4 November 2026

**Highest-ranked research comparator in 2023–2024 validation: lstm.**
**No model passed the positive-validation gate. The approved research decision is no trade; the highest-ranked model is evaluated for diagnosis only.**
Later-year results were not used to replace this selection. All history has been available to the project before this experiment.

## What ran
20 model configurations: two each for Ridge, Decision Tree, Random Forest, Extra Trees, LightGBM, XGBoost, ANN, CNN, LSTM and GRU. Each configuration used two chronological validation folds and three trade thresholds. A fixed four-model hybrid added three threshold trials: 63 configurations/threshold combinations in total.
Each of the ten selected family configurations was then refitted annually for 2025 and 2026. Total: 60 model training runs (40 validation and 20 annual evaluation); each tree wrapper may fit two target estimators. Seeds were fixed, not searched.
No random time split, no future features, no tuning on 2025–2026, and no fabricated trades on missing labels.

## Comparable later-year performance
2025 is the full year; 2026 ends 30 October. Returns are cumulative, not annualized. Risk is fixed at 0.5% of initial capital per trade, max two positions per session. These are unconstrained signal-P&L sums before lot rounding and margin checks; they deliberately continue beyond challenge breach or bankruptcy thresholds for diagnosis. A real challenge account would stop earlier. Values below -100% are therefore not executable account returns.

| Model | 2025 % | 2026 % | Combined % | Daily Sharpe | Realized daily DD % | Double-cost combined % |
|---|---:|---:|---:|---:|---:|---:|
| ridge | -3.15 | 0.54 | -2.61 | -0.55 | -6.13 | -4.65 |
| decision_tree | -13.04 | -19.27 | -32.31 | -2.98 | -34.45 | -46.65 |
| random_forest | -4.37 | 0.00 | -4.37 | -1.84 | -4.90 | -4.83 |
| extra_trees | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| lightgbm | -4.53 | -1.73 | -6.27 | -1.50 | -6.39 | -7.34 |
| xgboost | -4.13 | -0.32 | -4.44 | -1.93 | -4.49 | -5.02 |
| ann | 1.16 | -1.29 | -0.14 | -0.01 | -8.37 | -7.99 |
| cnn | -6.19 | 1.02 | -5.16 | -0.79 | -8.52 | -10.07 |
| lstm **preselected** | -19.27 | 3.25 | -16.01 | -1.09 | -25.86 | -35.82 |
| gru | -22.54 | 2.08 | -20.45 | -1.69 | -25.01 | -37.41 |
| hybrid | -5.88 | 0.43 | -5.45 | -1.04 | -6.04 | -7.12 |
| momentum | -49.27 | -22.69 | -71.96 | -2.50 | -83.63 | -171.28 |
| reversal | -49.66 | -62.17 | -111.83 | -4.00 | -114.69 | -211.13 |
| no_trade | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Decision
The preselected candidate does not pass all the research gates. This run has not established a deployable profitable strategy.
- Positive returns in both later years: False.
- Positive mean-daily-return 95% block-bootstrap lower bound: False.
- Positive combined return under doubled costs: False.
- Positive worst-year validation Sharpe: False.
- Combined mean-daily-return interval: [-0.0855%, 0.0153%] at the modeled risk.
These intervals do not correct the project’s prior strategy searches. Repeatedly choosing a later-year winner would invalidate the selection protocol.

## Coverage sensitivity (no retuning)
Sixteen pairs have a 758-hour gap between 28 September and 30 October 2026. The following diagnostic stops BEFORE that outage, on 28 September exclusive; it does not change model selection or parameters.

| Model | Jan 2025–25 Sep 2026 return % | Trades |
|---|---:|---:|
| ridge | -2.50 | 64 |
| decision_tree | -32.12 | 273 |
| random_forest | -4.37 | 13 |
| extra_trees | 0.00 | 0 |
| lightgbm | -6.16 | 27 |
| xgboost | -4.44 | 14 |
| ann | -0.40 | 200 |
| cnn | -4.99 | 105 |
| lstm | -16.37 | 455 |
| gru | -21.41 | 334 |
| hybrid | -5.63 | 44 |
| momentum | -75.73 | 1799 |
| reversal | -94.21 | 1799 |
| no_trade | 0.00 | 0 |

## Your $5,000 challenge
Public two-step targets checked in this chat: $400 then $300 (8% / 6%), not 8% / 5%; daily loss allowance starts at $250, overall loss allowance $500. Three qualifying $50 days are required per phase. Public daily reset: 00:00 UTC. Your one-month preference is modeled as 30 calendar days per phase.
The preselected model returned a modeled $-800.72 over the entire later-year period, not per month.
Historical overlapping sequential scenarios: 435; phase-one outcomes {'timeout': 435}; both phases within their 30-day windows: 0.
These are approximate scenario counts, not independent success probabilities. Exact entry-balance per-trade limits, lot rounding, margin and broker bid/ask replay remain unverified. Realized daily drawdown understates possible intraday floating drawdown. No account was opened or traded.

## Data quality and limitations
54 opportunities have logged data issues: {'missing_entry_conversion': 47, 'missing_future_label': 7}. Future-label omissions mean results are provisional. See data_issues.csv for exact pair/time.
16 long source-data gaps are separately listed in long_data_gaps.csv; session_coverage.csv measures available scheduled entries. Missing sessions do not appear among labeled opportunities.
Hourly spreads are proxies, not executable bid/ask quotes. H1 bars cannot reveal intrabar sequencing, so simultaneous bracket touches resolve to stop. USD conversion at hourly boundaries is approximate. All trades end intraday.
The sequence networks are deliberately compact. Adding Transformers or more hybrids without evidence from these comparisons would expand the search rather than demonstrate an edge.

## Model roles and chosen settings
| Family | Purpose | Selected variant | Predicted net-R threshold | Worst validation-year Sharpe |
|---|---|---:|---:|---:|
| ridge | Regularized linear baseline | 0 | 0.05 | -1.057 |
| decision_tree | Small interpretable nonlinear rules | 0 | 0.05 | -0.804 |
| random_forest | Averages bagged nonlinear trees | 0 | 0.05 | -0.712 |
| extra_trees | Averages randomized tree splits | 0 | 0.05 | -1000.000 |
| lightgbm | Boosted trees with small leaf counts | 1 | 0.15 | -1.911 |
| xgboost | Regularized boosted trees | 0 | 0.05 | -0.704 |
| ann | Two hidden layers for tabular interactions | 0 | 0.05 | -0.556 |
| cnn | Local 24-bar patterns plus tabular context | 1 | 0.3 | -0.760 |
| lstm | Gated 24-bar sequence memory plus context | 0 | 0.05 | -0.320 |
| gru | Compact gated 24-bar sequence memory plus context | 0 | 0.05 | -0.729 |
| hybrid | Equal average: LightGBM + XGBoost + Random Forest + LSTM | None | 0.05 | -1.111 |

## Finer execution sensitivity
Replayed 463 of 464 preselected-model trades with M15 bars, keeping signals and parameters fixed. On that same matched subset, H1 returned -16.44% and M15 returned -16.55%. The finer replay does not reverse the loss conclusion.
Unresolved M15 issues: [{'pair': 'GBPAUD', 'issue': 'missing_entry', 'entry_time': '2026-10-29 08:00:00'}].
This is a bar-resolution sensitivity check, not tick execution or a repair of the month-long source-data gap.

Variant settings are defined in ml_edge_research.py. Full tuning trials, predictions, trade tapes, daily returns, fitted models and input hashes are saved alongside this report.

## Reproduction
Run with python: test_ml_edge_research.py, ml_edge_research.py, then ml_research_report.py. Existing predictions are cached for resuming this exact experiment; a changed experiment needs a new output directory.

## Sources
- https://fundedhive.com/blog/1-step-vs-2-step-prop-firm-challenge-which-one-fits
- https://fundedhive.com/pay_from_profits
- https://scikit-learn.org/stable/common_pitfalls
- https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf
