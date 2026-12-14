# Experiment 003: paper-inspired Tube strategy

**Result: no tested variant qualifies as a profitable strategy for deployment.**
The new strategy was implemented and run. It is an adaptation of the disclosed methods, not a reproduction of the papers’ headline returns.

## Design and data
Pairs: EURUSD, GBPUSD, AUDUSD, USDCAD. 10,426 causal candidate signals. M1 execution paths and 5-minute decisions, 12:00–16:00 UTC.
Train: November 2025–23 April 2026, with a seven-day purge before validation. Validate: May–June 2026. Evaluate once: July–October 2026. Existing historical data has already been available to this project, so these are not prospective results.
Initial balance $5,000; risk budget $12.50 per trade including estimated costs, lots rounded down to 0.01. Maximum two concurrent positions. Modeled round-turn commission $7/lot and 0.5-pip slippage on each side, plus historical M1 spread proxies. Internal daily-equity stop 1.5%; overall internal stop 8%; no martingale or overnight trades.

## Comparison
| Variant | Training % | Validation % | Later test % | Test trades | Overall stop activated |
|---|---:|---:|---:|---:|---|
| Tube alone | -7.98 | -8.02 | -8.02 | 232 | True |
| Tube + equal rules | -7.99 | -8.08 | -8.04 | 213 | True |
| Tube + GA rules | -7.99 | -7.99 | -7.88 | 193 | True |
| Tube + ANN | 5.02 | -0.53 | -0.44 | 10 | False |
| Tube + GA + ANN | 3.69 | -0.17 | -0.08 | 3 | False |

The similar losses near 8% are caused by the predeclared overall safety stop. They do not mean the unguarded strategies had identical performance. Losses may exceed the threshold because execution occurs at the next observable price, after a conservative minute-level breach check.
The ANN-filtered version made +5.02% in training but lost in validation and later evaluation. All six ANN configuration/threshold choices failed the minimum of 30 validation trades. The retained ANN is a diagnostic fallback, not a successfully validated filter. The full GA+ANN combination only traded three times in the later period; its small loss is mostly inactivity, not evidence of a superior edge.

## Cost attribution
For Tube alone, the accepted later-period trades earned $88.30 from bid-price movements before modeled charges, then incurred $489.41 in spread, slippage and commissions, leaving $-401.11 net.
This is attribution on the same accepted trades, not a separately optimized cost-free strategy. Costs are model assumptions; actual broker bid/ask replay is still necessary.

| Variant | Base costs % | 1.5x costs % | 2x costs % |
|---|---:|---:|---:|
| Tube alone | -8.02 | -8.02 | -8.02 |
| Tube + equal rules | -8.04 | -8.10 | -8.00 |
| Tube + GA rules | -7.88 | -7.99 | -8.03 |
| Tube + ANN | -0.44 | -0.58 | -0.73 |
| Tube + GA + ANN | -0.08 | -0.13 | -0.19 |

Cost stress reruns the portfolio with fixed signals and entry sizes. Higher charges can activate circuit breakers earlier, so accepted trade counts can change.

## What was used from each paper
| Paper | Implemented contribution | Important boundary |
|---|---|---|
| Tube Oscillator | Signed crossing geometry; 600-second bandwidth; disclosed grid heuristic; 0.8/0.2 thresholds with multiplier 50 | Table 1 on p.13 withholds exact grid and slope parameters. M5 decisions differ from second-by-second execution. |
| Off-the-Shelf ANN comparison | Compact ANN trained to filter candidates using indicator inputs | The paper refers to earlier work for the specialized architecture. Its 81.13% signal-success statistic is not an after-cost trade win rate. This ANN is an adaptation. |
| Cont/Kukanov/Stoikov | Data requirement and timing audit; OFI intentionally disabled | Quote prices lack bid/ask queue sizes. Contemporaneous impact in US equities is not automatically a predictive FX signal. |
| GA-MSSR | 16 ternary indicators and 312 recorded GA fitness evaluations on training only | Normalize weights; fixed risk; net daily Sharpe/drawdown objective replaces scale-dependent SSR. Correct same-bar return timing. |
| Decomposable rewards / RL | Causal fills, cost decomposition and deterministic entry/risk masks | No DDQN claim. Supplied paper evaluates training trajectories only. Risk masks cannot guarantee limits through gaps. |

The uniform Tube formula telescopes: all intermediate signed crossings cancel, leaving endpoint differences on the fixed line grid. This identity was verified against explicit crossings. It does not imply that the signal is useless; it limits what extra path information the uniform formula contains.

## Data and execution limitations
19 candidate paths could not be priced because M1 observations were missing. Exact timestamps are saved in data_issues.csv. Such rows are omitted from the supervised dataset; performance is therefore provisional.
M1 spreads are not timestamped executable quotes; short ask-side extremes are approximated from bid bars and spreads. Intraminute equity is a conservative simultaneous-extreme bound, not an observed portfolio tick path. Force-close decisions fill at the next minute opening quote and can overshoot limits. Margin uses an approximate 1:50 cap.
The four chosen USD pairs avoid the broad 16-pair month-long gap identified in experiment 002, but still contain smaller M1 gaps. Local tick files provide only a short recent window and no order-book sizes.
No exact FundedHive two-phase pass probability is claimed. Public 8%/6% targets and the user’s one-month preference remain goals; actual bot permissions, balance references and account-specific terms require verification before deployment. No bot was deployed or trade placed.

## Reproducibility
Run with python: test_paper_strategy_v3.py; paper_strategy_v3.py; paper_strategy_v3_report.py. Six new behavior tests pass. Source/input hashes, all GA trials, ANN validation results, learned weights, fitted model, trade tapes, cash-account daily series and stress results are saved in this output folder.
Use a new experiment/output directory if modifying code, parameters or inputs; cached candidates belong to this fixed experiment.

## Source files reviewed (unchanged)
- Zafeiriou & Kalles, "Off-the-Shelf Neural Network Architectures for Forex Time Series"
- Katic & Richter, "Financial Market Geometry: The Tube Oscillator"
- Cont, Kukanov & Stoikov (2014), "The Price Impact of Order Book Events"
- Saidd, "Decomposable Reward Modeling and Realistic Environment Design"
- Zhang & Khushi, "Genetic Algorithm Maximizing Sharpe"
- user-supplied proposal notes (not redistributed) text.txt
