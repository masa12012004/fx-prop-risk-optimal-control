"""Phase 9 - GA-MSSR (Zhang & Khushi 2021) replication, metric audit, and honest re-test.

THE PAPER
---------
"GA-MSSR: Genetic Algorithm Maximizing Sharpe and Sterling Ratio Method for
RoboTrading", Zezheng Zhang & Matloob Khushi, Univ. of Sydney.

Method: build 16 ternary (-1/0/+1) features from technical-indicator crossover
rules, grid-search each rule's parameters to maximise a novel fitness, then run a
genetic algorithm over feature WEIGHTS to produce a continuous position
v_t = sum_i w_i * s_i,t clipped to |v| <= 1.

Novel fitness, the "Sharpe and Sterling Ratio":

    SSR = sum(v*r) / [ std(v*r) * |sum(v*r) over the bars where v*r < 0| ]

Claimed results (2019 test, 5-minute bars, 1:1 leverage): 9.7-16.0% annual
return, "Sharpe" 6.68-8.85, max drawdown -0.01% to -0.13%. Headline: 320%
annually on AUDUSD at 1:20 leverage.

WHY THIS FILE EXISTS
--------------------
Those numbers are not believable, and before importing any of the method into our
book I need to know exactly which assumption produces them. There are three
candidate explanations, and they are separable:

  (A) LOOKAHEAD. The paper's return equation (5) is

          total = sum_t  signal_t * log(close_t / close_{t-1})

      signal_t is computed FROM close_t (every rule compares indicators evaluated
      at t, and the paper states positions are taken "at the close price of the
      latest candle"). So signal_t is multiplied by the return that ENDS at
      close_t - the signal is paid on the very bar it was derived from. That is
      textbook lookahead, and it is precisely the failure mode that the second
      paper in this folder (Saidd 2026) builds its whole framework to prevent
      with its "observe close_t -> fill open_t+1" contract.

  (B) ZERO COST. The paper states plainly: "We also assumed 0 transaction fees",
      and concedes it in the limitations. Our Phase 4a/4c work established the
      cost identity as the governing law of this project, and a rule that
      repositions continuously on intraday bars has enormous turnover.

  (C) BROKEN METRICS. Two of the three reported metrics are not what they are
      called:
        * "Sharpe" is defined in eq (11) as  accumulated_return / std(daily_ret).
          A real annualised Sharpe is  mean(daily)/std(daily) * sqrt(252).
          Over N days accumulated ~ N*mean(daily), so the paper's statistic is
          roughly sqrt(N) times a true Sharpe. For N=252 that is a ~15.9x
          inflation factor - which maps their 6.68-8.85 onto a true annualised
          Sharpe of about 0.42-0.56.
        * "Max drawdown" is defined in eq (12) as  min(balance)  - the minimum of
          the equity curve, NOT a peak-to-trough excursion. On a curve that never
          dips below its starting capital this reports a number near zero
          regardless of the real drawdown, which is why -0.01% appears next to a
          15% annual return (an implied Calmar of ~1000).

EXPERIMENT
----------
The method is implemented faithfully and then evaluated over a 2x2 of the two
assumptions that are actually load-bearing:

                        zero cost (paper)      measured cost (ours)
    exec_lag=0 (paper)        cell 1                  cell 2
    exec_lag=1 (correct)      cell 3                  cell 4

Cell 1 is the paper's own configuration. Cell 4 is reality. Reporting all four
attributes the gap to (A) and (B) separately instead of asserting a conclusion.

Alongside, every equity curve is scored with BOTH metric definitions - the
paper's and the standard one - so the inflation in (C) is measured rather than
argued.

A note on generosity: the paper used 5-minute bars. This file runs H1 as the
primary resolution and M15 as a sensitivity. Coarser bars mean far less
turnover, so H1 is the KINDEST possible treatment of the cost objection. If the
edge dies at H1 it is dead at M5.

PROTOCOL
--------
Rule parameters and GA weights are fitted on TRAIN ONLY. The |v|<=1 normaliser
is also taken from TRAIN and reused unchanged, since computing it over the whole
sample would itself be lookahead. Test and OOS are scored once.

Train: 2021-10-31 .. 2024-10-31 | Test: 2024-11-01 .. 2026-04-30
OOS  : 2026-05-01 .. 2026-10-31

Usage:
    python phase_9_ga_mssr.py                 # full 2x2 on H1, 6 major pairs
    python phase_9_ga_mssr.py --tf M15        # turnover/cost sensitivity
    python phase_9_ga_mssr.py --audit_only    # just the metric-inflation audit
    python phase_9_ga_mssr.py --alloc         # GA+SSR on our own sleeve weights
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "output" / "phase9_ga_mssr"

SPECS = pd.read_csv(ROOT / "output" / "phase1_audit" / "symbol_specs.csv").set_index("pair")
SPREADS = pd.read_csv(ROOT / "output" / "phase1_audit" / "spread_summary.csv").set_index("pair")

# The paper's exact universe.
UNIVERSE = ["EURUSD", "GBPUSD", "AUDUSD", "USDJPY", "USDCAD", "USDCHF"]

TRAIN_START = pd.Timestamp("2021-10-31", tz="UTC")
TRAIN_END = pd.Timestamp("2024-10-31", tz="UTC")
TEST_START = pd.Timestamp("2024-11-01", tz="UTC")
TEST_END = pd.Timestamp("2026-04-30", tz="UTC")
OOS_START = pd.Timestamp("2026-05-01", tz="UTC")
OOS_END = pd.Timestamp("2026-10-31", tz="UTC")

ANN_DAYS = 252


@dataclass
class Params:
    # cost model - identical to Phase 4c so results are comparable across phases
    commission_per_lot: float = 7.0      # USD round turn
    slippage_pips: float = 0.3           # per side
    # GA hyperparameters, exactly as published (Section III.D)
    pop_size: int = 10
    n_parents: int = 4
    n_generations: int = 200
    p_mutation: float = 0.5
    p_crossover: float = 0.4
    seed: int = 42


# --------------------------------------------------------------------------- #
# instrument plumbing (shared conventions with Phase 4c)
# --------------------------------------------------------------------------- #

def pip_size(pair: str) -> float:
    return SPECS.loc[pair, "point"] * 10.0


def pv_per_pip(pair: str) -> float:
    return SPECS.loc[pair, "trade_tick_value"] * 10.0


def spread_pips(pair: str) -> float:
    if pair in SPREADS.index:
        return float(SPREADS.loc[pair, "median_spread_pips"])
    return float(SPECS.loc[pair, "spread"]) * SPECS.loc[pair, "point"] / pip_size(pair)


def cost_pips(pair: str, p: Params) -> float:
    """Full round-turn cost in pips: commission + spread + slippage both ways."""
    comm_pips = p.commission_per_lot / pv_per_pip(pair)
    return comm_pips + spread_pips(pair) + 2 * p.slippage_pips


@lru_cache(maxsize=64)
def load_tf(pair: str, tf: str) -> pd.DataFrame:
    f = DATA / tf / f"{pair}_{tf}.csv"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_csv(f, index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize("UTC")
    return df[["open", "high", "low", "close"]]


# --------------------------------------------------------------------------- #
# technical indicators (paper Section II.B) - implemented locally, no TA dep
# --------------------------------------------------------------------------- #

def _sma(s, n):
    return s.rolling(n, min_periods=n).mean()


def _ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def _dema(s, n):
    e = _ema(s, n)
    return 2 * e - _ema(e, n)


def _tema(s, n):
    e1 = _ema(s, n)
    e2 = _ema(e1, n)
    e3 = _ema(e2, n)
    return 3 * e1 - 3 * e2 + e3


def _atr(df, n):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _rsi(s, n):
    d = s.diff()
    up = d.clip(lower=0.0)
    dn = (-d).clip(lower=0.0)
    au = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    ad = dn.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + au / ad.replace(0, np.nan))


def _stoch_k(df, n):
    ll = df["low"].rolling(n, min_periods=n).min()
    hh = df["high"].rolling(n, min_periods=n).max()
    return 100 * (df["close"] - ll) / (hh - ll).replace(0, np.nan)


def _vortex(df, n):
    pc, ph, pl = df["close"].shift(1), df["high"].shift(1), df["low"].shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    vmp = (df["high"] - pl).abs()
    vmm = (df["low"] - ph).abs()
    str_ = tr.rolling(n, min_periods=n).sum().replace(0, np.nan)
    return (vmp.rolling(n, min_periods=n).sum() / str_,
            vmm.rolling(n, min_periods=n).sum() / str_)


def _boll(df, n, k):
    mid = _sma(df["close"], n)
    sd = df["close"].rolling(n, min_periods=n).std()
    return mid - k * sd, mid, mid + k * sd


def _keltner(df, n, k):
    mid = _ema(df["close"], n)
    a = _atr(df, n)
    return mid - k * a, mid, mid + k * a


def _ichimoku(df, n1, n2):
    def mid(n):
        return (df["high"].rolling(n, min_periods=n).max()
                + df["low"].rolling(n, min_periods=n).min()) / 2
    tenkan, kijun = mid(n1), mid(n2)
    # Senkou spans are projected FORWARD, so at time t they carry only past data.
    a = ((tenkan + kijun) / 2).shift(n2)
    b = mid(2 * n2).shift(n2)
    return a, b


# --------------------------------------------------------------------------- #
# the 16 trading-rule features (paper Section II.C, four categories)
# --------------------------------------------------------------------------- #
# Category 1 - two series crossing        -> {-1,+1}, never neutral
# Category 2 - one series vs a threshold  -> {-1,+1}, never neutral
# Category 3 - one series vs TWO thresholds -> {-1,0,+1}
# Category 4 - three series crossing        -> {-1,0,+1}
#
# Categories 1 and 2 hold a position at every single bar, which is the paper's
# own observation that such a rule keeps "100% of the capital invested all the
# time". That is exactly why turnover, and therefore cost, matters so much here.

def _cross2(a, b):
    """Category 1/2: +1 when a>b, -1 otherwise. No neutral state."""
    out = pd.Series(np.where(a > b, 1.0, -1.0), index=a.index)
    return out.where(a.notna() & b.notna())


def _band3(x, lo, hi):
    """Category 3/4: +1 above the upper level, -1 below the lower, else flat.

    `lo`/`hi` may be scalars (category 3, fixed thresholds) or series (category 4,
    moving bands); both are normalised to series so validity masks line up.
    """
    lo = pd.Series(float(lo), index=x.index) if np.isscalar(lo) else lo.reindex(x.index)
    hi = pd.Series(float(hi), index=x.index) if np.isscalar(hi) else hi.reindex(x.index)
    out = pd.Series(0.0, index=x.index)
    out[x > hi] = 1.0
    out[x < lo] = -1.0
    return out.where(x.notna() & lo.notna() & hi.notna())


# Each entry: name -> (callable(df, *params) -> ternary series, list of param grids)
RULES: dict = {
    # ---- category 1: two time series crossing ----
    "r01_close_sma":  (lambda d, n: _cross2(d["close"], _sma(d["close"], n)),
                       [[10, 20, 50, 100]]),
    "r02_sma_cross":  (lambda d, f, s: _cross2(_sma(d["close"], f), _sma(d["close"], s)),
                       [[5, 10, 20], [50, 100, 200]]),
    "r03_ema_cross":  (lambda d, f, s: _cross2(_ema(d["close"], f), _ema(d["close"], s)),
                       [[5, 12, 20], [26, 50, 100]]),
    "r04_dema_cross": (lambda d, f, s: _cross2(_dema(d["close"], f), _dema(d["close"], s)),
                       [[10, 20], [50, 100]]),
    "r05_tema_close": (lambda d, n: _cross2(d["close"], _tema(d["close"], n)),
                       [[10, 20, 50]]),
    "r06_vortex":     (lambda d, n: _cross2(*_vortex(d, n)),
                       [[14, 21, 34]]),
    # ---- category 2: one time series and a threshold ----
    "r07_rsi_thr":    (lambda d, n, t: _cross2(_rsi(d["close"], n),
                                               pd.Series(float(t), index=d.index)),
                       [[9, 14, 21], [45, 50, 55]]),
    "r08_stoch_thr":  (lambda d, n, t: _cross2(_stoch_k(d, n),
                                               pd.Series(float(t), index=d.index)),
                       [[9, 14, 21], [40, 50, 60]]),
    "r09_kelt_pos":   (lambda d, n, k: _cross2(d["close"], _keltner(d, n, k)[1]),
                       [[10, 20, 50], [1.0, 2.0]]),
    "r10_boll_mid":   (lambda d, n: _cross2(d["close"], _sma(d["close"], n)),
                       [[20, 50]]),
    # ---- category 3: one time series and two thresholds ----
    "r11_rsi_band":   (lambda d, n, lo, hi: _band3(_rsi(d["close"], n), lo, hi),
                       [[9, 14, 21], [30, 40], [60, 70]]),
    "r12_stoch_band": (lambda d, n, lo, hi: _band3(_stoch_k(d, n), lo, hi),
                       [[9, 14, 21], [20, 30], [70, 80]]),
    "r13_pctb_band":  (lambda d, n, k: _band3(
                           (d["close"] - _boll(d, n, k)[0])
                           / (_boll(d, n, k)[2] - _boll(d, n, k)[0]).replace(0, np.nan),
                           0.2, 0.8),
                       [[20, 50], [2.0, 2.5]]),
    # ---- category 4: three time series crossing ----
    "r14_boll_bands": (lambda d, n, k: _band3(d["close"], *(lambda b: (b[0], b[2]))(_boll(d, n, k))),
                       [[20, 50], [1.5, 2.0, 2.5]]),
    "r15_kelt_bands": (lambda d, n, k: _band3(d["close"], *(lambda b: (b[0], b[2]))(_keltner(d, n, k))),
                       [[10, 20, 50], [1.0, 1.5, 2.0]]),
    "r16_ichimoku":   (lambda d, n1, n2: _band3(d["close"],
                                                *(lambda ab: (pd.concat(ab, axis=1).min(axis=1),
                                                              pd.concat(ab, axis=1).max(axis=1)))
                                                 (_ichimoku(d, n1, n2))),
                       [[9, 18], [26, 52]]),
}


# --------------------------------------------------------------------------- #
# fitness functions
# --------------------------------------------------------------------------- #

def ssr(pnl: np.ndarray) -> float:
    """The paper's Sharpe-and-Sterling Ratio, eq (7)/(12).

    SSR = sum(pnl) / [ std(pnl) * |sum of the negative pnl| ]

    Note the denominator uses the SUM of drawdown bars, not the max - the paper's
    stated reason is outlier robustness. That choice happens to suit us: our own
    Phase 7 work found the prop firm's 5% DAILY limit binds long before the 10%
    max-drawdown limit, so an objective that penalises MANY medium losing periods
    is better aligned with the rule we actually have to survive than one that
    penalises a single worst excursion.
    """
    pnl = pnl[np.isfinite(pnl)]
    if pnl.size < 10:
        return -np.inf
    tot = float(pnl.sum())
    sd = float(pnl.std(ddof=1))
    neg = float(np.abs(pnl[pnl < 0].sum()))
    if sd <= 0 or neg <= 0:
        return -np.inf          # degenerate: no variation or no losses at all
    return tot / (sd * neg)


def total_return(pnl: np.ndarray) -> float:
    """The GA-MR benchmark objective, eq (10)."""
    pnl = pnl[np.isfinite(pnl)]
    return float(pnl.sum()) if pnl.size else -np.inf


def ssr_scale_invariance_test() -> pd.DataFrame:
    """SSR is NOT scale-invariant, and that disqualifies it as an objective.

    Scale a return stream by k. Numerator sum(pnl) scales as k; in the
    denominator both std(pnl) and |sum of negatives| also scale as k. So

        SSR(k*pnl) = k / (k * k) * SSR(pnl) = SSR(pnl) / k

    SSR is inversely proportional to position size. A Sharpe ratio is invariant -
    it measures the QUALITY of a return stream. SSR measures quality divided by
    size, so maximising it is partly just an instruction to trade smaller,
    regardless of signal quality. Under the paper's own |v| <= 1 constraint the
    optimiser is therefore pushed to the smallest feasible exposure.

    This predicts an artefact visible in the paper's own Table I: GA-MSSR reports
    systematically LOWER average position than GA-MR (0.31-0.45 vs 0.46-0.93) on
    every single pair. The paper reads that as successful risk management -
    "similar level of returns with much less capital invested". It is more simply
    the objective's degenerate behaviour, and it also inflates the reported
    drawdown advantage, since a smaller book mechanically draws down less.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(0.02, 1.0, 5000)
    rows = []
    for k in (0.25, 0.5, 1.0, 2.0, 4.0):
        p = k * x
        sd = p.std(ddof=1)
        rows.append({"scale_k": k, "SSR": round(ssr(p), 6),
                     "k_times_SSR": round(k * ssr(p), 6),
                     "sharpe": round(float(p.mean() / sd * np.sqrt(ANN_DAYS)), 4)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# metric audit: the paper's definitions vs the standard ones
# --------------------------------------------------------------------------- #

def paper_sharpe(daily: pd.Series) -> float:
    """Paper eq (11): accumulated return / std(daily return). NOT a Sharpe ratio."""
    sd = daily.std(ddof=1)
    return float(daily.sum() / sd) if sd > 0 else np.nan


def true_sharpe(daily: pd.Series) -> float:
    """Standard annualised Sharpe: mean/std * sqrt(252)."""
    sd = daily.std(ddof=1)
    return float(daily.mean() / sd * np.sqrt(ANN_DAYS)) if sd > 0 else np.nan


def paper_maxdd(daily: pd.Series) -> float:
    """Paper eq (12): min(balance). The minimum of the equity curve, which is NOT
    a peak-to-trough drawdown - on a curve that stays above its starting value it
    reports ~0 no matter how deep the real excursions were."""
    eq = daily.cumsum()
    return float(min(0.0, eq.min()))


def true_maxdd(daily: pd.Series) -> float:
    """Standard peak-to-trough drawdown of the cumulative curve."""
    eq = daily.cumsum()
    return float((eq - eq.cummax()).min())


def metric_inflation_audit() -> pd.DataFrame:
    """Quantify (C) analytically, then restate the paper's own Table I.

    The inflation factor between the two 'Sharpe' definitions is derived rather
    than asserted:  paper = N*mean/sd  and  true = sqrt(252)*mean/sd,  so
    paper/true = N/sqrt(252), where N is the number of daily observations in the
    accumulation window. The paper's test set is calendar year 2019, N~=252,
    giving N/sqrt(252) = sqrt(252) ~= 15.87.
    """
    n = ANN_DAYS
    factor = n / np.sqrt(n)
    # Table I of the paper, GA-MSSR row, 2019 test split, 1:1 leverage.
    reported = {
        "EURUSD": (9.68, 6.68, -0.03),
        "GBPUSD": (12.98, 4.85, -0.08),
        "AUDUSD": (15.95, 5.97, -0.13),
        "USDCAD": (14.98, 8.85, -0.01),
        "USDCHF": (11.74, 7.53, -0.09),
        "USDJPY": (5.04, 2.91, -0.12),
    }
    rows = []
    for pair, (roi, sr, md) in reported.items():
        implied_true = sr / factor
        rows.append({
            "pair": pair,
            "paper_ROI_pct": roi,
            "paper_SR": sr,
            "implied_true_sharpe": round(implied_true, 3),
            "paper_maxDD_pct": md,
            "implied_calmar": round(roi / abs(md), 1),
        })
    df = pd.DataFrame(rows)
    df.attrs["factor"] = factor
    return df


# --------------------------------------------------------------------------- #
# feature construction with train-only parameter selection
# --------------------------------------------------------------------------- #

def _grid(param_lists):
    out = [[]]
    for lst in param_lists:
        out = [c + [v] for c in out for v in lst]
    return out


def fit_rules(df: pd.DataFrame, ret: pd.Series, train_mask: np.ndarray,
              exec_lag: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Grid-search every rule's parameters on TRAIN by SSR (paper Algorithm 1).

    Returns the 16-column ternary feature frame plus the chosen-parameter log.
    """
    feats, chosen = {}, []
    for name, (fn, grids) in RULES.items():
        best_score, best_sig, best_par = -np.inf, None, None
        for par in _grid(grids):
            try:
                sig = fn(df, *par)
            except Exception:
                continue
            if sig is None or sig.notna().sum() < 500:
                continue
            pnl = (sig.shift(exec_lag) * ret).to_numpy()
            sc = ssr(pnl[train_mask])
            if np.isfinite(sc) and sc > best_score:
                best_score, best_sig, best_par = sc, sig, par
        if best_sig is None:
            continue
        feats[name] = best_sig
        chosen.append({"rule": name, "params": str(best_par), "train_ssr": round(best_score, 6)})
    return pd.DataFrame(feats).fillna(0.0), pd.DataFrame(chosen)


# --------------------------------------------------------------------------- #
# genetic algorithm (paper Section II.F / Algorithm 2)
# --------------------------------------------------------------------------- #

def run_ga(S_train: np.ndarray, r_train: np.ndarray, p: Params,
           objective) -> np.ndarray:
    """Evolve feature weights w to maximise the objective on TRAIN.

    Position is the linear map of eq (9), v = sum_i w_i s_i, rescaled so that
    max|v| <= 1 as the paper requires. The rescaling divisor is taken from TRAIN
    and later reused unchanged on test/OOS - recomputing it over the full sample
    would leak the future into the position size.
    """
    rng = np.random.default_rng(p.seed)
    n_feat = S_train.shape[1]
    pop = rng.uniform(-1, 1, size=(p.pop_size, n_feat))

    def fit(w):
        v = S_train @ w
        m = np.abs(v).max()
        if m > 0:
            v = v / m
        return objective(v * r_train)

    scores = np.array([fit(w) for w in pop])
    for _ in range(p.n_generations):
        order = np.argsort(scores)[::-1]
        parents = pop[order[:p.n_parents]]
        children = []
        for _ in range(p.pop_size - p.n_parents):
            a, b = parents[rng.integers(0, p.n_parents, 2)]
            mask = rng.random(n_feat) < p.p_crossover
            c = np.where(mask, a, b)
            if rng.random() < p.p_mutation:
                idx = rng.integers(0, n_feat)
                c[idx] += rng.normal(0, 0.5)
            children.append(c)
        pop = np.vstack([parents, np.array(children)])
        scores = np.array([fit(w) for w in pop])
    return pop[int(np.argmax(scores))]


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #

def evaluate(pair: str, tf: str, p: Params, exec_lag: int, charge_cost: bool,
             objective=ssr) -> dict | None:
    """One cell of the 2x2 for one pair.

    exec_lag=0 reproduces the paper's eq (5), where signal_t multiplies the return
    that ends at close_t - the signal is paid on the bar it was computed from.
    exec_lag=1 is the causally correct version: the signal formed at close_t earns
    the return from close_t to close_t+1.
    """
    df = load_tf(pair, tf)
    if df.empty:
        return None
    df = df.loc[(df.index >= TRAIN_START) & (df.index <= OOS_END)]
    if len(df) < 2000:
        return None

    ret = np.log(df["close"]).diff()
    idx = df.index
    tr_m = np.asarray((idx >= TRAIN_START) & (idx < TRAIN_END))
    te_m = np.asarray((idx >= TEST_START) & (idx < TEST_END))
    oo_m = np.asarray((idx >= OOS_START) & (idx <= OOS_END))

    feats, chosen = fit_rules(df, ret, tr_m, exec_lag)
    if feats.empty:
        return None

    S = feats.reindex(idx).fillna(0.0).to_numpy()
    r = ret.to_numpy()
    r = np.nan_to_num(r, nan=0.0)

    w = run_ga(S[tr_m], r[tr_m], p, objective)

    v_raw = S @ w
    norm = np.abs(v_raw[tr_m]).max()           # TRAIN-only normaliser
    v = v_raw / norm if norm > 0 else v_raw
    v = np.clip(v, -1.0, 1.0)

    # Positions are held with exec_lag bars of delay before earning a return.
    v_eff = pd.Series(v, index=idx).shift(exec_lag).fillna(0.0).to_numpy()
    gross = v_eff * r

    # Cost is charged on the traded amount, |delta position|, at one-way cost.
    one_way_ret = (cost_pips(pair, p) / 2.0) * pip_size(pair) / df["close"].to_numpy()
    turn = np.abs(np.diff(v_eff, prepend=0.0))
    cost = turn * one_way_ret
    net = gross - cost if charge_cost else gross

    out = {"pair": pair, "tf": tf, "exec_lag": exec_lag,
           "cost": "charged" if charge_cost else "zero",
           "n_bars": int(len(df)), "avg_position": round(float(np.abs(v_eff).mean()), 4),
           "turnover_per_yr": round(float(turn.sum() / (len(df) / _bars_per_year(tf))), 1),
           "cost_drag_pct_yr": round(float(cost.sum() * 100 / (len(df) / _bars_per_year(tf))), 2)}

    for seg, m in (("train", tr_m), ("test", te_m), ("oos", oo_m)):
        s = pd.Series(net[m], index=idx[m])
        daily = s.groupby(s.index.date).sum()
        yrs = max(len(daily) / ANN_DAYS, 1e-9)
        out[f"{seg}_ret_pct_yr"] = round(float(s.sum() * 100 / yrs), 2)
        out[f"{seg}_sharpe_true"] = round(true_sharpe(daily), 3)
        out[f"{seg}_sharpe_paper"] = round(paper_sharpe(daily), 3)
        out[f"{seg}_maxdd_true_pct"] = round(true_maxdd(daily) * 100, 2)
        out[f"{seg}_maxdd_paper_pct"] = round(paper_maxdd(daily) * 100, 2)
    out["_chosen"] = chosen
    return out


def _bars_per_year(tf: str) -> float:
    return {"H1": 24 * 5 * 52, "M15": 4 * 24 * 5 * 52, "M1": 60 * 24 * 5 * 52}.get(tf, 6240)


# --------------------------------------------------------------------------- #
# the salvageable idea: GA + SSR applied to OUR sleeve allocation
# --------------------------------------------------------------------------- #

def allocate_sleeves(p: Params) -> pd.DataFrame | None:
    """Use the paper's GA+SSR machinery on the problem it actually suits.

    We already have two validated sleeves (4c carry-crash, 4d skew-reversal) and
    picked w=(1.0, 0.5) by a Sharpe grid in Phase 6. SSR is a different
    objective: it penalises the SUM of losing periods rather than their variance
    alone, which matches the prop firm's per-day loss limit more closely than
    Sharpe does. This checks whether the two objectives disagree about the mix.
    """
    tape = None
    for cand in [ROOT / "output" / "phase7_cb" / "tape.csv",
                 ROOT / "output" / "phase7_risk_policy" / "tape.csv",
                 ROOT / "output" / "phase7_fixed" / "tape.csv"]:
        if cand.exists():
            tape = pd.read_csv(cand)
            break
    if tape is None:
        return None
    tcol = "entry_time" if "entry_time" in tape.columns else tape.columns[0]
    tape[tcol] = pd.to_datetime(tape[tcol], utc=True, errors="coerce")
    tape = tape.dropna(subset=[tcol])
    if "sleeve" not in tape.columns or "r" not in tape.columns:
        return None

    daily = (tape.assign(d=tape[tcol].dt.date)
                 .pivot_table(index="d", columns="sleeve", values="r", aggfunc="sum")
                 .fillna(0.0).sort_index())
    sleeves = list(daily.columns)
    X = daily.to_numpy()

    rows = []
    for label, obj in (("SSR (paper)", ssr), ("total return (GA-MR)", total_return)):
        rng = np.random.default_rng(p.seed)
        pop = rng.uniform(0, 1, size=(p.pop_size, len(sleeves)))

        def fit(w):
            w = np.clip(w, 0, None)
            if w.max() <= 0:
                return -np.inf
            w = w / w.max()
            return obj(X @ w)

        sc = np.array([fit(w) for w in pop])
        for _ in range(p.n_generations):
            order = np.argsort(sc)[::-1]
            par = pop[order[:p.n_parents]]
            kids = []
            for _ in range(p.pop_size - p.n_parents):
                a, b = par[rng.integers(0, p.n_parents, 2)]
                mask = rng.random(len(sleeves)) < p.p_crossover
                c = np.where(mask, a, b)
                if rng.random() < p.p_mutation:
                    c[rng.integers(0, len(sleeves))] += rng.normal(0, 0.3)
                kids.append(np.clip(c, 0, None))
            pop = np.vstack([par, np.array(kids)])
            sc = np.array([fit(w) for w in pop])
        w = np.clip(pop[int(np.argmax(sc))], 0, None)
        w = w / w.max()
        d = (X @ w)
        rows.append({"objective": label,
                     **{f"w_{s}": round(float(x), 3) for s, x in zip(sleeves, w)},
                     "daily_sharpe": round(float(d.mean() / d.std(ddof=1) * np.sqrt(ANN_DAYS)), 3),
                     "ssr": round(ssr(d), 6),
                     "sum_r": round(float(d.sum()), 1),
                     "maxdd_r": round(true_maxdd(pd.Series(d)), 2)})

    # the Phase 6 incumbent, for reference
    w0 = np.array([1.0 if "4c" in s else 0.5 for s in sleeves])
    d0 = X @ w0
    rows.append({"objective": "Phase 6 incumbent",
                 **{f"w_{s}": round(float(x), 3) for s, x in zip(sleeves, w0)},
                 "daily_sharpe": round(float(d0.mean() / d0.std(ddof=1) * np.sqrt(ANN_DAYS)), 3),
                 "ssr": round(ssr(d0), 6),
                 "sum_r": round(float(d0.sum()), 1),
                 "maxdd_r": round(true_maxdd(pd.Series(d0)), 2)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="H1", choices=["H1", "M15"])
    ap.add_argument("--audit_only", action="store_true")
    ap.add_argument("--alloc", action="store_true")
    ap.add_argument("--pairs", nargs="*", default=UNIVERSE)
    args = ap.parse_args()
    p = Params()
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("PART A - METRIC AUDIT: the paper's own numbers under its own definitions")
    print("=" * 100)
    aud = metric_inflation_audit()
    print(f"\nInflation factor between the two 'Sharpe' definitions: N/sqrt(N) = "
          f"{aud.attrs['factor']:.2f}x  (N = {ANN_DAYS} daily obs in the 2019 test year)\n")
    print(aud.to_string(index=False))
    aud.to_csv(OUT / "metric_audit.csv", index=False)
    print("\nReading: the reported 'Sharpe' of 2.91-8.85 corresponds to a true annualised")
    print("Sharpe of roughly 0.18-0.56. The implied Calmar ratios of 90-1500 are the")
    print("signature of eq (12) measuring min(equity) rather than peak-to-trough drawdown.")

    print("\n" + "-" * 100)
    print("SSR SCALE-INVARIANCE TEST - is the paper's objective usable at all?")
    print("-" * 100)
    inv = ssr_scale_invariance_test()
    print(inv.to_string(index=False))
    inv.to_csv(OUT / "ssr_scale_invariance.csv", index=False)
    print("\nk*SSR is constant => SSR scales exactly as 1/k, while Sharpe is invariant.")
    print("SSR therefore measures edge quality DIVIDED BY position size, so maximising it")
    print("rewards trading smaller irrespective of signal quality. This predicts the")
    print("artefact in the paper's Table I: GA-MSSR shows a lower average position than")
    print("GA-MR on all six pairs, which the paper reads as risk management.")

    if args.audit_only:
        return

    if args.alloc:
        print("\n" + "=" * 100)
        print("PART C - GA + SSR APPLIED TO OUR OWN SLEEVE WEIGHTS")
        print("=" * 100)
        al = allocate_sleeves(p)
        if al is None:
            print("No Phase 7 tape found - run phase_7_risk_policy.py first.")
        else:
            print(al.to_string(index=False))
            al.to_csv(OUT / "sleeve_allocation.csv", index=False)
        return

    print("\n" + "=" * 100)
    print(f"PART B - 2x2 REPLICATION ON OUR DATA  ({args.tf}, {len(args.pairs)} pairs)")
    print("=" * 100)
    print("  exec_lag=0 : paper's eq (5), signal_t paid on the return ending at close_t")
    print("  exec_lag=1 : causally correct, signal_t paid on close_t -> close_t+1")

    rows, chosen_all = [], []
    for exec_lag in (0, 1):
        for charge in (False, True):
            tag = f"lag{exec_lag}_{'cost' if charge else 'free'}"
            print(f"\n--- cell {tag} ---")
            for pair in args.pairs:
                r = evaluate(pair, args.tf, p, exec_lag, charge)
                if r is None:
                    print(f"  {pair}: no data")
                    continue
                ch = r.pop("_chosen")
                ch.insert(0, "pair", pair)
                ch.insert(1, "cell", tag)
                chosen_all.append(ch)
                r["cell"] = tag
                rows.append(r)
                print(f"  {pair}: train {r['train_ret_pct_yr']:>7.2f}%/yr  "
                      f"test {r['test_ret_pct_yr']:>7.2f}%/yr  oos {r['oos_ret_pct_yr']:>7.2f}%/yr "
                      f"| true Sharpe tr {r['train_sharpe_true']:>6.2f} te {r['test_sharpe_true']:>6.2f} "
                      f"| cost drag {r['cost_drag_pct_yr']:>6.2f}%/yr")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"grid_{args.tf}.csv", index=False)
    if chosen_all:
        pd.concat(chosen_all).to_csv(OUT / f"chosen_params_{args.tf}.csv", index=False)

    print("\n" + "=" * 100)
    print("CELL SUMMARY - mean across pairs")
    print("=" * 100)
    agg = (res.groupby("cell")
              .agg(train_ret=("train_ret_pct_yr", "mean"),
                   test_ret=("test_ret_pct_yr", "mean"),
                   oos_ret=("oos_ret_pct_yr", "mean"),
                   train_sharpe=("train_sharpe_true", "mean"),
                   test_sharpe=("test_sharpe_true", "mean"),
                   oos_sharpe=("oos_sharpe_true", "mean"),
                   cost_drag=("cost_drag_pct_yr", "mean"),
                   turnover=("turnover_per_yr", "mean"),
                   avg_pos=("avg_position", "mean"))
              .round(3))
    print(agg.to_string())
    agg.to_csv(OUT / f"cell_summary_{args.tf}.csv")

    def cell(c, col):
        s = res.loc[res.cell == c, col]
        return float(s.mean()) if len(s) else np.nan

    print("\n" + "=" * 100)
    print("ATTRIBUTION - decomposing the paper's claim")
    print("=" * 100)
    base = cell("lag0_free", "test_ret_pct_yr")
    no_look = cell("lag1_free", "test_ret_pct_yr")
    full = cell("lag1_cost", "test_ret_pct_yr")
    print(f"  paper's own configuration (lookahead + zero cost) : {base:>8.2f} %/yr")
    print(f"  remove the lookahead only                         : {no_look:>8.2f} %/yr"
          f"   (delta {no_look - base:+.2f})")
    print(f"  remove the lookahead AND charge our real cost     : {full:>8.2f} %/yr"
          f"   (delta {full - no_look:+.2f})")
    print(f"\n  attribution: lookahead {base - no_look:+.2f} pts, "
          f"cost {no_look - full:+.2f} pts of the {base - full:+.2f} pt total gap")
    print(f"\nFull results: {OUT}")


if __name__ == "__main__":
    main()
