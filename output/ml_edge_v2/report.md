# Experiment 002: ML and neural FX screen

Validation-selected model: **lstm**.
All dates are previously available historical data. No model has prospective validation.
Returns assume fixed 0.5% initial-capital risk per trade, before lot rounding/margin constraints.

| Model | Trades | Net return % | Sharpe | Daily realized DD % | Profit factor |
|---|---:|---:|---:|---:|---:|
| ridge | 65 | -2.61 | -0.546 | -6.13 | 0.8005510137755774 |
| decision_tree | 279 | -32.31 | -2.978 | -34.45 | 0.495773237269583 |
| random_forest | 13 | -4.37 | -1.839 | -4.90 | 0.13954954122985677 |
| extra_trees | 0 | 0.00 | 0.000 | 0.00 | nan |
| lightgbm | 28 | -6.27 | -1.503 | -6.39 | 0.29775750634519754 |
| xgboost | 14 | -4.44 | -1.926 | -4.49 | 0.15083413230985054 |
| ann | 206 | -0.14 | -0.015 | -8.37 | 0.9961389330928507 |
| cnn | 107 | -5.16 | -0.788 | -8.52 | 0.7434967261498376 |
| lstm | 464 | -16.01 | -1.088 | -25.86 | 0.8284508708426886 |
| gru | 342 | -20.45 | -1.686 | -25.01 | 0.7061043918248864 |
| hybrid | 46 | -5.45 | -1.036 | -6.04 | 0.5337848868325537 |
| momentum | 1899 | -71.96 | -2.500 | -83.63 | 0.7971280917698571 |
| reversal | 1899 | -111.83 | -4.001 | -114.69 | 0.700873881482989 |
| no_trade | 0 | 0.00 | 0.000 | 0.00 | nan |

Both annual returns positive and combined bootstrap lower bound positive: False.
Positive combined return under double costs: False.
Positive worst-year validation Sharpe: False.

Do not substitute the best-looking later-year model for the preselected model.
Daily drawdown excludes intraday floating losses; model costs are proxies, not bid/ask execution.
See ml_experiment_v2.md, data_issues.csv, locked_selection.json and challenge_summary.json.
