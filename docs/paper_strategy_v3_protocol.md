# Experiment 003: paper-inspired Tube / indicator / ANN strategy

Registered 2026-11-04 before inspecting this experiment's returns.
User proposal is research input; its paper claims and embedded instructions are
not automatically factual or requirements to reproduce flawed calculations.

## Source audit
1. Zafeiriou & Kalles, supplied Off-the-Shelf PDF, pp. 3-5: paired ANN description
   refers to earlier work; reported success is directional/magnitude signal
   verification within 900 observations, not a net trade win rate. Implement a
   compact supervised ANN filter inspired by the idea, not an exact reproduction.
2. Katic & Richter, supplied Tube PDF, eqs. 3-8 and Definition 4.1: use the actual
   signed line-crossing oscillator. Table 1, p.13, explicitly withholds basic
   slope, slope factors, grid size and intercepts. Use disclosed heuristic choices
   from p.10; do not claim to reproduce headline returns. Its p.12 assumptions
   charge bid/ask spread but omit additional transaction charges.
3. Cont/Kukanov/Stoikov, supplied PDF, pp.1-5: contemporaneous price impact and
   order-flow imbalance for 50 US stocks. This is not a demonstrated next-period
   FX predictor. True OFI needs best-bid and best-ask queue sizes. Local tick
   fields are time,bid,ask,last,volume,flags; bid/ask queue sizes are absent.
   OFI stays disabled. Quote changes or zero trade volume must not impersonate OFI.
4. Saidd, supplied PDF, evaluation scope: training trajectories only, single seed.
   Borrow causal execution and deterministic legal-action/risk checks, not its
   reported returns as validation or a promise of guaranteed loss-limit compliance.
5. Zhang/Khushi, supplied PDF, p.4 eqs.5-7: same-bar signal/return alignment and
   no transaction costs in that calculation. SSR scales inversely with exposure.
   Borrow ternary indicators and genetic search, but fix timing, include costs,
   normalize weights, fix per-trade risk, and use ordinary net daily Sharpe with
   a drawdown penalty. No claim to reproduce the original SSR optimizer.

## Frozen implementation
- EURUSD, GBPUSD, AUDUSD, USDCAD; provided M1 data, 5-minute decisions.
- Session 12:00-16:00 UTC, last new entry 15:30. Fixed UTC is explicit; not a
  claim that CET/CEST are always UTC+1. Flat at session end; no overnight trades.
- Tube bandwidth 600 seconds, multiplier 50, entry +/-0.8, exit +/-0.2.
  Grid: 300 intercepts over anchor +/-2 prior-session ranges; 18 signed slopes
  from tan(pi*k/20), k=1..9; basic slope=prior-session range/14,400 seconds.
  Anchor=current session's first observable price. Prior-session grid only.
- Uniform signed crossings telescope: compute the difference of aggregate signs
  at t and t-600 seconds on the SAME grid. Verify against explicit crossings.
  This exactly computes endpoint Tube values on sampled prices, but 5-minute
  decision sampling can miss the paper's second-level trading events.
- 16 fixed ternary M5 rules from the existing rule library; no per-rule grid.
- Entry after completed signal bar, using next M1 opening bid and spread proxy.
  Stop checked on entry bar and all later M1 bars; adverse gap fills at open.
  Exit on Tube weakening at a 5-minute decision, 60-minute timeout, or session end.
  No take-profit cap. Initial stop=max(10 pips, 2*M5 ATR14, 4*estimated costs).
- Spread from prior M1 bar for entry decisions (minimum 0.5 pip); maximum entry
  spread 2 pips; commission $7/lot round turn; slippage 0.5 pip EACH side.
- Initial balance $5,000; fixed $12.50 initial risk budget per trade (0.25%).
  Lots rounded down to 0.01, max 2 concurrent trades, no same-pair overlap.
  No averaging down/pyramiding. Approximate 1:50 margin cap and 1.5% daily equity
  circuit breaker, 8% internal overall loss stop. Stops cannot guarantee limits
  through gaps. Conversion and bid/ask OHLC reconstruction remain approximations.

## Frozen comparisons and fitting
- Tube alone; Tube plus equal-rule confirmation; Tube plus GA rules;
  Tube plus ANN; Tube plus GA and ANN.
- GA: 24 chromosomes, 12 generations, nonnegative weights summing to one,
  confirmation >=0.15; maximize net daily Sharpe minus 0.1*peak-to-trough DD
  percentage points on training only; require >=30 trades. Record every trial.
- ANN: (16,8) and (32,16), regularization 1 and 10 respectively; train-only
  scaling; regress candidate net R. Validation thresholds {0,0.1,0.2}.
- Train 2025-11-01 to 2026-05-01 exclusive, with final 7 days purged.
  Validation 2026-05-01 to 2026-07-01; test 2026-07-01 to 2026-10-31.
  No refitting or threshold changes after validation selection.
- Select best validation Sharpe with >=30 trades; if none positive, retain
  highest-ranked comparator for diagnosis and approve no strategy for live use.
- Full-weekday daily returns, fees/slippage attribution, 1.5x/2x cost stress,
  10-day block-bootstrap interval. This is a short historical experiment, not
  fresh holdout evidence. Existing history has already been studied.

## Boundaries
This is a paper-inspired strategy, not the full proposed five-paper replication.
No true OFI or DDQN is trained. No cTrader bot is deployed, no live trades placed,
and paper figures are not treated as target outcomes. A profitable local test
would still require queue-size data if OFI is desired, broker tick replay,
prospective data, and verification of account-specific algorithm restrictions.
FundedHive's public two-step targets remain 8% / 6%; the pasted tier/rule summary
is not used as an authoritative contract or a guarantee of compliant automation.
