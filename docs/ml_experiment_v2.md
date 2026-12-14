# Experiment 002: cost-aware intraday ML, registered 2026-11-04

Purpose: test whether nonlinear relationships or short price sequences improve
the choice between long, short, and no trade. This is a new hypothesis family,
not repeated optimization of the failed Asia breakout.

## Frozen trading design
- 28 available major-currency crosses; no selection using pair profitability.
- Entry opportunities at 08:00 and 13:00 UTC; features use completed prior bars.
- Stop distance = 0.35 times mean range of the preceding 20 covered weekdays.
- Target = 1.5 initial risk; exit after four hours. Process entry bar and gaps;
  stop first if both brackets touch. No overnight financing assumption is needed.
- Reject estimated costs above 0.15 R using information available at entry.
- Commission $7 per standard lot round turn; 0.3 pip slippage per side;
  historical spread proxy floored at 1 pip (USD pairs) or 2 pips (other crosses).
- Rank predictions, accept at most two positions per session; each currency
  appears at most twice. No adaptive risk, martingale, or compounding.
- Primary reporting: 0.5% of initial capital per position; stress costs at 1.5x/2x.
  This is a research setting, not a recommendation to risk that amount live.

## Learning and validation
- Regression targets: long and short net R, including trading costs.
- Tabular features: past returns, volatility, range location, skew, session/day,
  volume ratios, gap and entry cost; fixed pair indicators. No rate series used.
- Sequence features: 24 completed H1 bars of normalized returns/ranges/bodies,
  relative volume and time gaps, never future bars.
- Training before 2023 -> validate 2023; training before 2024 -> validate 2024.
  Purge seven calendar days before each validation boundary, across ALL pairs.
- Tune two configurations each for Ridge, Decision Tree, Random Forest,
  Extra Trees, LightGBM, XGBoost, ANN, CNN, LSTM and GRU. Neural models combine
  sequence encoders with tabular context where applicable; ANN uses tabular only.
- Tune entry thresholds from {0.05, 0.15, 0.30} predicted net R.
- Selection objective: worst of the two validation-year daily Sharpes, requiring
  at least 30 accepted trades in each validation year. Inactive weekdays included.
- Fixed hybrid: equal average of the validation-selected LightGBM, XGBoost,
  Random Forest and LSTM predictions; threshold selected in validation only.
- Winner and all hyperparameters/thresholds are locked before reporting 2025–26.
- 2025 predictions fit on pre-2025 data; 2026 predictions refit annually on
  pre-2026 data. Hyperparameters and thresholds remain frozen. Train-only scaling.
- All model-family test results are disclosed. The ex-post test winner must NOT
  replace the validation-selected strategy. No-trade and simple momentum/reversal
  rules are baselines. No indefinite search until one model shows profit.

## Decision and limitations
Only a validation-selected model positive in both later years, surviving cost
stress with positive block-bootstrap lower bound, is a candidate for further
verification. Historical data has already been inspected in this project, so
even such a result is not fresh prospective evidence or a guarantee.
Missing future bars are flagged as unavailable labels, not profitable trades.
Source-data availability, stale quotes, historical bid/ask, lot rounding and
margin remain limitations. Intrabar exit timestamps and USD conversion are
approximations at H1 resolution; inspect any survivor using finer data.
Challenge rolling windows are indicative historical scenarios, not independent
probability estimates; enforce targets, profitable days and loss limits, and
distinguish two sequential phases from two independent single-phase trials.

Model rationale: trees capture nonlinear feature interactions; bagged trees reduce
variance; boosting adds successive corrections; ANN learns smooth interactions;
CNN detects local sequences; LSTM/GRU retain sequence context. Complementarity
is a hypothesis tested by the fixed hybrid, not assumed from model complexity.
No Transformer or encoder-decoder is required for this fixed two-output task;
larger architectures require evidence that compact sequence models add value.

References consulted:
- https://scikit-learn.org/stable/common_pitfalls
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
- https://lightgbm.readthedocs.io/en/latest/Parameters.html
- https://xgboost.readthedocs.io/en/release_3.3.0/parameter.html
- https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html
