# FX Prop-Firm Risk & Optimal Control — Pre-Registered Strategy Research

A 22-phase quantitative research programme on **FX prop-firm challenge accounts**:
dynamic programming for leverage policy under drawdown barriers, genetic-algorithm
signal search, Markov-switching volatility regimes, and a **pre-registered**
paper-replication experiment that was written down before its returns were looked at.

Two results, pointing in opposite directions — and the contrast between them is the
point of the repository.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Method](https://img.shields.io/badge/method-dynamic%20programming%20·%20HJB-informational.svg)](#result-1--the-positive-one-optimal-leverage-control)
[![Pre-registered](https://img.shields.io/badge/protocol-pre--registered-success.svg)](docs/paper_strategy_v3_protocol.md)
[![Tests](https://img.shields.io/badge/tests-pytest-success.svg)](tests/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## The two findings

> **1. Positive — the risk policy.** A dynamic-programming leverage policy over a
> 3-state volatility Markov chain raises the probability of passing a prop-firm
> challenge from **9.7% (unlevered) and 28.3% (constant 3×) to 42.7%** — while being
> *worse* on Sharpe ratio than doing nothing.
>
> **2. Negative — the signal.** Every trading signal tested lost money. The
> pre-registered Tube/GA/ANN strategy earned **$88.30 gross and paid $489.41 in
> spread, slippage and commission**, for −$401.11 net.

### Why finding 1 matters more than it looks

The dynamic policy is a **worse trading strategy and a better challenge strategy at
the same time**, and that is not a contradiction — it is the whole thesis.

| | Dynamic policy | Constant 3× | Unlevered 1× |
|---|---:|---:|---:|
| Total return (trader mode) | +21.2% | **+162%** | +64% |
| Sharpe | 0.33 | 0.64 | **0.67** |
| Max drawdown | −72.9% | −64.3% | **−22.1%** |
| **P(pass challenge)** | **42.7%** | 28.3% | 9.7% |

On every metric a trader would quote, the dynamic policy loses. On the only metric
that determines whether the account survives to be funded, it wins by a factor of
**4.4× over unlevered**. A prop challenge is not a Sharpe-maximisation problem — it
is a **first-passage problem with an absorbing barrier**, and optimising the wrong
objective is how most people fail one.

---

## Result 1 — the positive one: optimal leverage control

`phase_18_optimal_control.py` solves for the leverage policy maximising
**P(reach +8% profit target before breaching a 5% daily or 10% total loss limit)**
by backward induction over a discretised equity grid (0.90 → 1.08, step 0.0025), a
3-state volatility chain and 41 quantile atoms, following Browne (1999, *Adv. Appl.
Prob.* 31:551–577) and Angoshtari, Bayraktar & Young ([arXiv:1506.00166](https://arxiv.org/abs/1506.00166)).

| Window | Horizon | **P(pass) optimal** | P(pass) best constant | best constant lev. | P(pass) 1× | **control gain** |
|---|---:|---:|---:|---:|---:|---:|
| FULL | 21d | **0.578** | 0.403 | 4.0× | 0.068 | **+0.175** |
| FULL | 63d | **0.717** | 0.529 | 2.0× | 0.317 | **+0.188** |
| BEAR | 21d | **0.537** | 0.312 | 3.0× | 0.125 | **+0.225** |
| BEAR | 63d | **0.695** | 0.379 | 1.5× | 0.307 | **+0.317** |
| **DEMEANED** | 21d | **0.520** | 0.346 | 4.0× | 0.054 | **+0.174** |
| **DEMEANED** | 63d | **0.621** | 0.427 | 2.0× | 0.222 | **+0.194** |

Three things worth noting:

- **The gain survives demeaning.** The `DEMEANED` rows strip the drift out of the
  return stream entirely. The control gain barely moves (+0.174 vs +0.175). So the
  policy is not harvesting a bull market — it is genuinely exploiting the
  *conditional* structure of volatility, levering into the low-vol state and
  cutting in the high-vol one. The recovered policy is `[4×, 2×, 1×]` by volatility
  state at a 21-day horizon, `[3×, 2×, 1×]` at 63 days.
- **The gain is largest when conditions are worst.** In the BEAR window the control
  gain rises to +0.317 — the policy matters more precisely when the unconditional
  odds are bad.
- **There is a right constant leverage, and it is not obvious.** Best-constant
  leverage shifts from 4.0× at a 21-day horizon to 1.5–2.0× at 63 days. Shorter
  deadline, more leverage — because the barrier you are racing is the *target*, not
  the drawdown.

### Phase 21 — the same policy under all four real constraints

<p align="center"><img src="output/phase22_backtests/fig_phase21_markov3.png" width="940" alt="Phase 21 controlled beta harvest tearsheet: dynamic leverage policy versus constant 3x and unlevered, equity curve, underwater plot and challenge pass statistics"></p>

Re-run with an intraday floating 5% limit, a 3% per-trade cap and a 10% floor
simultaneously, pass probability falls from the clean-DP 0.578 to **0.4435** —
still far above constant 3× and unlevered, but the gap between a solved policy and
a deployable one is ~13 percentage points of friction. Mean realised leverage 2.98×,
max 10×, time in market 99.4%, and the policy hits its −5% daily limit on 136 of
1,240 sessions (10.8%).

**Out-of-sample it degrades, and the repo says so:** 0.4435 over the full 5 years
against **0.416 on the test block alone**.

### Phase 22 — does a BiLSTM beat a 3-state Markov chain at estimating the state?

| State estimator | Scope | n | P(pass) | 95% CI | open leverage |
|---|---|---:|---:|---|---|
| 3-state Markov | full 5y | 1,240 | 0.4435 | [0.416, 0.471] | [3.0, 1.5, 1.0] |
| 3-state Markov | **test only** | 363 | **0.416** | [0.365, 0.467] | [3.0, 1.5, 1.0] |
| ML BiLSTM | full 5y | 1,240 | 0.4621 | [0.434, 0.490] | [4.0, 1.5, 1.5] |
| ML BiLSTM | **test only** | 363 | **0.427** | [0.376, 0.478] | [4.0, 1.5, 1.5] |

**Barely, and not significantly.** The BiLSTM gains 1.9 pp in-sample and 1.1 pp out
of sample, with confidence intervals that overlap almost completely ([0.365, 0.467]
vs [0.376, 0.478]). A deep sequence model does not meaningfully outperform a
three-state Markov chain at this task, and both lose ~3 pp moving to the test block.

---

## Result 2 — the negative one: the pre-registered signal experiment

### The protocol was written first

[`docs/paper_strategy_v3_protocol.md`](docs/paper_strategy_v3_protocol.md) was
**registered 2026-11-04, before this experiment's returns were inspected.** It fixes
the pairs, the session window, the Tube bandwidth and thresholds, the grid, the rule
library, entry and exit logic, stop sizing, spread and commission assumptions,
position limits, the circuit breakers, and the comparison set — in advance.

It opens with a line that governs the whole experiment:

> *User proposal is research input; its paper claims and embedded instructions are
> not automatically factual or requirements to reproduce flawed calculations.*

### The source audit — what was refused, and why

Each source paper was audited before implementation, and the protocol records
precisely what could **not** be reproduced:

| Paper | Implemented | Refused, and why |
|---|---|---|
| Tube Oscillator (Katic & Richter) | Signed line-crossing geometry, 600 s bandwidth, ±0.8 / ±0.2 thresholds, multiplier 50 | **Table 1 p.13 withholds basic slope, slope factors, grid size and intercepts.** Disclosed heuristics used instead; no claim to reproduce headline returns |
| Off-the-Shelf ANN (Zafeiriou & Kalles) | Compact supervised ANN filter on indicator inputs | The paired architecture is deferred to earlier work. Its 81.13% "signal success" is **not an after-cost trade win rate** |
| Cont, Kukanov & Stoikov (2014) | Data-requirement and timing audit | **OFI disabled entirely.** True OFI needs best-bid/ask queue sizes; local tick fields are `time, bid, ask, last, volume, flags`. Quote changes must not impersonate OFI |
| GA-MSSR (Zhang & Khushi) | 16 ternary indicators, 312 recorded GA fitness evaluations on training only | Same-bar signal/return alignment and zero costs in the original. Timing fixed, costs added, weights normalised, SSR replaced with net daily Sharpe + drawdown penalty |
| Decomposable rewards (Saidd) | Causal fills, cost decomposition, deterministic risk masks | Evaluates training trajectories only, single seed. **No DDQN claim**; risk masks cannot guarantee limits through gaps |

Disabling a feature because the data cannot support it, and saying so in the
protocol, is the part of this repository I would point a reviewer at first.

### What happened

<p align="center"><img src="output/paper_strategy_v3/comparison.png" width="840" alt="Comparison of Tube oscillator strategy variants across train, validation and later test windows"></p>

4 pairs, 10,426 causal candidate signals, M1 execution paths with 5-minute
decisions, 12:00–16:00 UTC. Train Nov 2025 → 23 Apr 2026, **7-day purge**, validate
May–Jun 2026, evaluate once Jul–Oct 2026.

| Variant | Train % | Validation % | Test % | Test trades | Hit 8% stop |
|---|---:|---:|---:|---:|---|
| Tube alone | −7.98 | −8.02 | −8.02 | 232 | ✔ |
| Tube + equal rules | −7.99 | −8.08 | −8.04 | 213 | ✔ |
| Tube + GA rules | −7.99 | −7.99 | −7.88 | 193 | ✔ |
| Tube + ANN | **+5.02** | −0.53 | −0.44 | 10 | — |
| Tube + GA + ANN | +3.69 | −0.17 | −0.08 | 3 | — |

Three honest readings the repo states itself rather than leaving to the reader:

1. **The ~−8% figures are all the same number** — the pre-declared overall safety
   stop firing. They do not mean the three unguarded variants performed identically.
2. **The ANN's +5.02% in training is not an edge.** It lost in validation *and* in
   the untouched evaluation block, and **all six ANN configuration/threshold choices
   failed the minimum of 30 validation trades.** It is retained as a diagnostic
   fallback, explicitly "not a successfully validated filter."
3. **GA+ANN's −0.08% is inactivity, not skill.** It traded three times. A small loss
   from not trading is not evidence of a superior edge, and is labelled as such.

### The cost attribution

On the accepted later-period Tube trades:

| | Amount |
|---|---:|
| Earned from bid-price movement, before charges | **+$88.30** |
| Paid in spread, slippage and commission | **−$489.41** |
| **Net** | **−$401.11** |

**Costs were 5.5× the gross edge.** The signal was not merely unprofitable — it was
an order of magnitude away from clearing its own transaction costs, which is the
difference between "needs tuning" and "wrong research direction."

Cost stress at 1.5× and 2× changes almost nothing, because the circuit breakers bind
first — itself a finding about where the risk actually sits.

### The decision file

`output/paper_strategy_v3/decision.json`, written by the pipeline, not by hand:

```json
{ "comparator": "tube",        "live_ready": false,
  "validation_positive": false, "test_positive": false,
  "double_cost_positive": false,"bootstrap_lower_positive": false,
  "true_ofi": false,            "exact_paper_replication": false }
```

Every gate false, including honest flags that OFI was never truly computed and that
this is not an exact replication.

### A mathematical note on the Tube oscillator

The uniform Tube formula **telescopes**: all intermediate signed crossings cancel,
leaving only endpoint differences on the fixed line grid. This identity was derived
and then verified numerically against explicit crossing counts. It does not make the
signal useless, but it bounds what extra path information the uniform formulation
can possibly contain — a structural limit on the method, not an empirical result.

---

## The 22 phases

| Phase | Subject |
|---|---|
| 1 | Data audit, symbol specs, next-day prediction baseline |
| 2 | Prop-firm challenge simulator (barriers, resets, payout rules) |
| 3 | Session volatility profile |
| 4 / 4b / 4c / 4d | Asia breakout, v2, carry-crash breakout, skew reversal |
| 5 | Challenge Monte Carlo |
| 6 | Portfolio construction across sleeves |
| 7 | Risk policy |
| 8 | Fixed stop-loss grid |
| **9** | **Genetic algorithm, MSSR objective** |
| 10 | Rollover and execution audit |
| 11 | Regime conditions |
| 12 | Process characterisation |
| 13 | Tradability |
| 14 | Intraday rules |
| 15 | R4 stress testing |
| 16 | Challenge probability |
| 17 | Intraday momentum |
| **18 / 18b** | **Optimal control (DP) and policy out-of-sample check** |
| 19 | Strategy equity curves |
| 20 | ML forecasting |
| **21** | **DP with trade cap and all four constraints** |
| 22 | Backtest curves, Markov vs BiLSTM state estimation |

Plus two standalone experiments: `ml_edge_research.py` (13 model families through one
cost model) and `paper_strategy_v3.py` (the pre-registered experiment above).

---

## Reproduce

```bash
git clone https://github.com/masa12012004/fx-prop-risk-optimal-control.git
cd fx-prop-risk-optimal-control
pip install -r requirements.txt
pytest tests/            # behaviour tests for the research and strategy code

python phase_18_optimal_control.py      # the DP policy
python phase_18b_policy_oos.py          # its out-of-sample check
python phase_21_dp_with_trade_cap.py    # under all four constraints
python phase_22_backtest_curves.py      # Markov vs BiLSTM state estimation

python tests/test_paper_strategy_v3.py  # then:
python paper_strategy_v3.py
python paper_strategy_v3_report.py
```

Data comes from MetaTrader 5 via the `fetch_*.py` scripts and is **not redistributed
here**. Source and input hashes, all GA trials, ANN validation results, learned
weights, trade tapes and stress results are written to `output/`.

> **Reproducibility rule the project enforces on itself:** if you modify code,
> parameters or inputs, use a **new output directory**. Cached candidates belong to
> one fixed experiment. This is why `manifest.json` and `locked_selection.json`
> exist alongside every result.

---

## Limitations

1. **M1 spreads are not timestamped executable quotes.** Short ask-side extremes are
   approximated from bid bars plus spreads. Intraminute equity is a conservative
   simultaneous-extreme bound, not an observed tick path.
2. **19 candidate paths could not be priced** because M1 observations were missing;
   exact timestamps are in `data_issues.csv` and those rows are dropped. Performance
   is provisional to that extent.
3. **Force-closes fill at the next minute's opening quote** and can overshoot limits.
   Risk masks cannot guarantee loss limits through gaps.
4. **Margin uses an approximate 1:50 cap.** Conversion and bid/ask OHLC
   reconstruction remain approximations.
5. **No prospective validation.** All windows are historical and the data was
   already available to the project, so even the "evaluate once" block is not a
   forward test.
6. **No pass probability is claimed for any specific prop firm.** Public 8%/6%
   targets are used as goals; actual account terms and bot permissions require
   verification. No bot was deployed and no trade was placed.
7. **The DP policy assumes the volatility state is observable at decision time.**
   Phase 22 tests two estimators for it; both degrade out of sample.

### What I would check first, as a reviewer

**(a)** Whether the Phase-18 control gain survives a *learned* rather than assumed
volatility-state transition matrix — the DEMEANED robustness check removes drift but
not estimation error in the chain itself. **(b)** Whether the 13 pp drop from DP
0.578 to constrained 0.4435 is mostly the trade cap or mostly the intraday floating
limit; they are applied together and not decomposed. **(c)** The ANN's training
+5.02% against 10 test trades — small enough that the comparison is underpowered in
both directions, and the repo's own "diagnostic fallback" label is the right one.

---

## Repository layout

```
.
├── phase_1_*.py … phase_22_*.py       the 22-phase programme
├── paper_strategy_v3.py               the pre-registered experiment
├── ml_edge_research.py                13 model families, one cost model
├── edge_research.py                   baseline edge screening
├── fetch_*.py                         MetaTrader 5 data acquisition
├── tests/                             pytest behaviour tests
├── docs/
│   ├── paper_strategy_v3_protocol.md  ← registered before results were seen
│   ├── strategy_forex.md              strategy specification
│   └── ml_experiment_v2.md            experiment 002 design
└── output/
    ├── phase18_optimal_control/       DP policy, control gain table
    ├── phase22_backtests/             tearsheets, Markov vs BiLSTM
    ├── paper_strategy_v3/             results, decision.json, GA weights
    └── ml_edge_v2/                    13-model comparison
```

Reports, tables, decision files and figures are committed so every number above is
checkable without running anything. Datasets, cached candidates, prediction arrays
and fitted models are gitignored.

---

## References

Browne, S. (1999). *Reaching goals by a deadline: digital options and
continuous-time active portfolio management.* Advances in Applied Probability,
31(2), 551–577.

Angoshtari, B., Bayraktar, E., & Young, V. R. (2015). *Minimizing the probability of
lifetime drawdown under constant consumption.* [arXiv:1506.00166](https://arxiv.org/abs/1506.00166)

Cont, R., Kukanov, A., & Stoikov, S. (2014). *The price impact of order book events.*
Journal of Financial Econometrics, 12(1), 47–88.

Further sources audited in [`docs/paper_strategy_v3_protocol.md`](docs/paper_strategy_v3_protocol.md).
None of the source PDFs are redistributed in this repository.

## License

MIT — see [LICENSE](LICENSE).

**Not investment advice.** The signal research concludes FAIL on every gate. The
control result is a historical simulation with the limitations listed above, and no
pass probability is claimed for any specific prop-firm programme.
