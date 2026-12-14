# Forex edge research — started 2026-11-04

## Objective
Find a reproducible net trading edge before optimizing for a prop challenge.
The user targets FundedHive Pay From Profits, $5,000, preferably no more than
one month per phase. Profitability and passing within a month are hypotheses,
not guaranteed requirements that justify increasing risk until a backtest passes.

## Challenge specification
User supplied: phase targets 8% / 5%, daily loss 5%, total loss 10%.
Official public sources checked 2026-11-04 instead state 8% / 6%, no time limit,
3% maximum loss per trade, and three minimum profitable days for the two-step model.
Published explanatory material states daily reset at 00:00 UTC and balance-based
limits. It defines a qualifying profitable day as at least 1% of initial balance
earned while the balance is at or above initial balance: $50 on this account.
This differs from the old scripts' New York 17:00 / equity checks.
Use the actual account agreement if it differs from the public offering.

Sources:
- https://fundedhive.com/pay_from_profits
- https://fundedhive.com/downloads/pay-from-profits-funding-model-2-step.pdf
- https://fundedhive.com/blog/1-step-vs-2-step-prop-firm-challenge-which-one-fits

On initial $5,000, 8% = $400, 6% = $300, 5% = $250, 10% = $500.
Daily allowance may change with its contractual balance reference; these are
initial-balance illustrations, not a complete implementation of the firm's rules.
No challenge pass probability will be published until profitable-day definition,
daily balance reference, per-trade rules, leverage, fees and exact breach semantics
have been checked against the applicable agreement.

## Experiment 001: confirmed Asia-range breakout
Motivation: compressed early-session prices may expand later; the carry-unwind
direction might have additional follow-through. This is an economic hypothesis,
not a claim that all downward JPY moves are carry liquidation.

Fixed before this run:
- Universe: all available crosses of USD/EUR/GBP/JPY/CHF/CAD/AUD/NZD; no return-based pair selection.
- H1 only throughout; timestamps interpreted as UTC as in the supplied exports.
- Asia range: complete 00:00 through 06:00 hourly bars.
- Compression <= 0.55 of prior 20 sufficiently covered weekday ranges.
- Observe 07:00, 08:00 or 09:00 bar close beyond the range plus 2 pips;
  enter at the NEXT hourly open. First qualifying opportunity only per pair/day.
- Stop beyond the opposite range boundary; target 1.5 times actual entry-to-stop distance.
  No breakeven optimization; all positions closed at 20:00 open.
- Reject stops whose estimated round-trip cost exceeds 0.06 R or distance exceeds 1.5 ADR.
- Process the entry bar; stop first if both brackets touched; gap stop fills at adverse open.
- Compare carry-unwind, with-carry, and price-only breakouts. No grid search.
- Rates use prior dates, with at least 0.5 percentage-point differential for carry filters.
- Cost proxy: $7 round-turn commission per standard lot, converted with prior-hour
  FX quotes; 0.3 pip slippage each way; observed bar spread with a minimum floor of
  1 pip for USD pairs and 2 pips for crosses. Exit accounting uses the maximum observed
  spread during the hold. Stress the same frozen trade tape at 1.5x and 2x cost.
- Fixed 0.25% initial-capital risk per trade; max four concurrent positions,
  max two positions involving any one currency. Same-time priority is alphabetical,
  fixed in advance; this arbitrary priority is not optimized.
- Full weekday calendar and 20-session moving-block bootstrap (1,500 replicates,
  fixed seed). Bootstrap keeps same-day cross-pair returns together.

The new experiment deliberately uses close-confirmed entries and no breakeven;
it does not claim to reproduce or repair the old strategy's historical results.

## Evidence boundaries
All data through October 2026 has already been inspected in this project. Historical
partitions are DEVELOPMENT diagnostics, not a fresh holdout. Bootstrap intervals
do not undo earlier strategy selection or count all previous experiments.
Do not choose the winning variant and relabel the same history as untouched OOS.
Selection-bias reference: https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf

The first script is an edge screen, NOT a broker or challenge simulator:
- R and fixed-risk percentage returns are approximations. Dollar conversion can
  change during the holding period; lot steps, margin and minimum lots are absent.
- Realized daily drawdown excludes intraday floating losses. 21-session endpoint
  target frequencies are not challenge pass probabilities or independent trials.
- Hourly bars do not reveal exact fill timing; positions reserve risk to bar end.
- Missing post-entry bars are flagged, and affected trades cannot be priced.
  Any such omissions must be resolved before making an edge claim.
- Historical bar spreads are not executable bid/ask quotes. Tick replay is required.
- Rate files include monthly proxies and revised data. Prior-date lag alone does
  not establish original release availability. Carry results remain provisional.
- Coverage, source broker, time convention, and forward data must be independently verified.
- Fixed UTC sessions are the explicit hypothesis; they are not a DST-adjusted
  claim about the London opening hour.

## Decision protocol
1. Reject a candidate that loses after costs in historical evaluation; do not rescue
   it by raising risk or repeatedly retuning the same evaluation dates.
2. Positive means with intervals spanning zero are inconclusive, not established edges.
3. A surviving candidate must withstand costs, period/pair concentration checks,
   realistic tick replay and publication-time data validation before risk optimization.
4. Freeze any survivor for genuinely new forward observations. Sample sufficiency
   depends on uncertainty and independent market episodes, not a magic trade count.
5. Only then build the exact two-phase challenge simulator, test sequential phases
   on contiguous dates, and report pass, breach, timeout and time-to-pass distributions.
6. The one-month preference is an evaluation horizon. Do not force trades to hit it.

## Files and reproducibility
Run `python -m unittest test_edge_research.py`, then `python edge_research.py`.
Both use only the Python standard library. Existing scripts and outputs are preserved.
Outputs: `output/edge_research_v1/report.md`, trade tapes, full-calendar daily series,
summary JSON/CSV and input/source SHA-256 manifest. This is experiment 001;
new rule changes must get a new experiment identifier and output directory.

## Experiment 001 outcome
Completed 2026-11-04. All five execution/accounting/causality unit checks passed.
The carry-unwind candidate averaged +0.0089 R over 274 trades in November 2024
through April 2026, followed by -0.0261 R over 45 trades in May–October 2026.
All three variants' mean-daily-return bootstrap intervals included zero in
both evaluation periods. None qualifies as a demonstrated edge.
One post-entry missing-bar event left one trade unpriceable; six opportunities
had no immediately preceding conversion bar. These limitations are explicitly
recorded in the output; the run cannot certify a fully reconstructed account.
Decision: do not promote any variant to a challenge-trading strategy, and do not
increase risk to compensate. Preserve this negative/inconclusive experiment.
Next research should be a separately registered hypothesis, not repeated parameter
tuning on these same evaluation results. The original Phase 4c trigger has not
been retested by this experiment, so this does not reject every possible breakout.

## Experiment 002: ML and neural models
Completed 2026-11-04 at the user's request to train and tune ML/DL models.
Protocol: ml_experiment_v2.md. Runner: ml_edge_research.py.
49,425 opportunities, 28 pairs, 55 tabular features and 24x5 sequence inputs.
Ten families, two variants each: Ridge, Decision Tree, Random Forest, Extra Trees,
LightGBM, XGBoost, ANN, CNN, LSTM and GRU. Two chronological validation years,
three thresholds, plus a fixed four-model hybrid: 63 selection trials and 60 fits
including annual evaluation refits. Seven-day date purge across all pairs.

No model had positive returns in both validation years. LSTM was the highest-ranked
research comparator, not a validated strategy. In January 2025–October 2026 it
lost 16.01% at fixed 0.5% initial-capital risk per trade. ANN was closest to flat
at -0.14%; the fixed hybrid lost 5.45%. No trading model had positive combined
net returns. Extra Trees generated zero trades, which is not a discovered edge.
These are unconstrained diagnostic P&L sums, not realizable challenge-account
equity paths; challenge accounts stop at their breach thresholds.

No two-phase success in 435 approximate overlapping 30-day-per-phase scenarios
for the preselected LSTM. These are descriptive scenarios, not independent
probability estimates; contract details and actual fills still need verification.
No trade was placed. Eleven behavior tests passed.

New data problem: 16 pairs have a 758-hour H1 gap from 2026-09-28 10:00 to
2026-10-30 00:00. Both available M15 and M1 NZDUSD data also lack 2026-09-29.
Seven opportunities lacked future labels; 47 lacked prior-hour conversion quotes.
The separate pre-gap diagnostic keeps the same losing conclusion.
M15 replay of 463 of 464 selected trades: -16.44% on matched H1 versus -16.55%
on M15; one GBPAUD entry lacks M15 data. Finer resolution does not rescue the model.

Decision: no model is live-ready. Do not substitute the ex-post best model, add
leverage, or continue expanding architectures to manufacture a positive backtest.
Repair data availability and design a separate economically motivated signal or
holding-horizon hypothesis before another registered experiment. New forward
data remains necessary for any eventual survivor.
Full evidence: output/ml_edge_v2/research_results.md and model_comparison.png.

## Experiment 003: supplied papers / Tube strategy
Completed 2026-11-04. Protocol: paper_strategy_v3_protocol.md.
Implemented the disclosed Tube geometry, 16 indicator confirmations, a genetic
weight search and compact ANN filters on EURUSD, GBPUSD, AUDUSD and USDCAD.
10,426 candidate signals; M5 decisions with M1 execution checks; modeled spreads,
commission and slippage. Train November 2025-April 2026, validate May-June,
evaluate July-October. Seven-day training/validation purge. Historical research,
not a prospective test. Six behavior tests passed; all 15 base-cost trade tapes
reconcile with daily account returns and reported results.

Later-test returns: Tube -8.02% (232 trades), equal-rule confirmation -8.04%
(213), GA confirmation -7.88% (193), ANN -0.44% (10), GA+ANN -0.08% (3).
The first three hit the internal overall equity circuit breaker; near-8% losses
are censored by that stop. ANN training +5.02% did not survive validation.
None of six ANN validation choices met the minimum trade-count requirement.
Tube accepted trades earned $88.30 before $489.41 modeled charges.

This is an adaptation: the Tube paper withholds exact grid parameters; local
quotes lack queue sizes required for true OFI; deterministic risk masks were
implemented, not DDQN. GA objective/timing were corrected rather than copying
same-bar credit and scale-dependent scoring. Nineteen candidate paths had
missing M1 observations. Quote-level execution and exact challenge certification
remain unavailable. No variant is approved for deployment; no trade was placed.
Full evidence: output/paper_strategy_v3/research_results.md and comparison.png.
