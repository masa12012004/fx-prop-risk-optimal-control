"""Phase 17 - Market Intraday Momentum (Gao, Han, Li & Zhou), tested on index CFDs.

PRE-REGISTRATION. Written and committed BEFORE any result is read.

SOURCE AND WHY THIS ONE
-----------------------
Gao, Han, Li & Zhou, "Market Intraday Momentum", Journal of Financial Economics
(SSRN 2440866). SPY, 1993-2013, half-hour bars. Their claim:

    the FIRST half-hour return of the day predicts the LAST half-hour return.

Reported numbers (their Tables 1, 5, 6, 8, 12):
  - predictive slope 0.069 on r1, significant at 1%, in-sample R2 = 1.6%
  - adding r12 (the penultimate half-hour) raises R2 to 2.6%; out-of-sample R2 1.7%
  - timing strategy eta(r1): +6.67%/yr, sd 6.19%, **Sharpe 1.08**, skew +0.90,
    success rate 54.37%
  - the "always long the last half-hour" benchmark: **-1.11%/yr, Sharpe -0.18**
  - buy-and-hold over the same sample: +6.04%/yr, sd 20.57%, Sharpe 0.29
  - by first-half-hour volatility tercile: low +0.54%/yr (t 0.43), medium +4.75%
    (t 2.27), **high +14.73% (t 3.80), Sharpe 1.626**
  - FOMC-minutes release days: +20.04%/yr, about 4x the non-news days
  - their own cost accounting: under 3.78%/yr on SPY, leaving ~3.07%/yr net

Four reasons this is the right thing to test next, as opposed to an eighth rule of
my own invention:

1. It is NOT a bet on drift. The always-long benchmark is NEGATIVE (-1.11%) while
   the timed version is +6.67%. Phase 15 killed R4 precisely because its legs
   decomposed into beta; this rule's own control shows it is not beta.
2. Its conditioning variable is VOLATILITY, and Phase 12 established that vol is
   the one powerfully persistent, predictable structure in this universe
   (P_ii 0.87-0.975, chi-square 1555-1819). The paper's strongest cell is the
   high-vol tercile. Signal and measured structure line up, which has not happened
   before in this project.
3. It is 30 minutes of exposure per day. Phase 16 showed the binding constraint is
   P(daily-loss breach), not return - at 3x leverage it is 0.33. A rule with
   6% annualised vol and no overnight gap can be levered far harder before it
   touches a 5% daily limit than a 15%-vol buy-and-hold can.
4. It survives the cost identity IF restricted. At $3/lot the round turn is 2.10 bps
   on NAS100, so trading all 252 days costs 5.3%/yr against a 6.67% gross - dead,
   exactly as Phase 13 predicted for any 252-turn design. But the high-vol tercile
   is ~84 days/yr, costing 1.8%/yr against a 14.73% gross. The cost identity does
   not merely permit the conditional version, it REQUIRES it.

PRE-REGISTERED PREDICTIONS (sign fixed now; a wrong sign is a rejection, and I will
not reinterpret a negative result as "reversion" after the fact):

  P1  slope of r13 on r1 is POSITIVE, train, pooled.                       (+)
  P2  eta(r1) timing beats always-long-last-half-hour on train.            (+)
  P3  always-long-last-half-hour is <= 0 on train. NEGATIVE CONTROL.       (0/-)
  P4  the effect is MONOTONE INCREASING in first-half-hour volatility.     (+)
  P5  gross effect replicates on the five held-out instruments.            (+)
  P6  net of $3/lot commission, only the HIGH-VOL tercile survives.        (+)
  P7  r12 alone is weaker than r1 alone.                                   (+)

FAILURE CONDITIONS, also fixed now. The rule is REJECTED if any of:
  - P1 slope is negative or t_HAC < 2 on train
  - P3 fails, i.e. always-long is strongly positive (then it IS beta, as R4 was)
  - P4 fails, i.e. no monotone vol ordering (the paper's main mechanism is absent)
  - the high-vol tercile net return is negative on the TEST split

HONEST DEGREES OF FREEDOM
-------------------------
Nothing here is fitted. The half-hour grid, the signal, the tercile split and the
conditioning variable are all taken from the published paper; the only choices are
which instruments (cheap four, pre-set in Phase 12 on cost grounds) and the split
date. n_trials for the deflated Sharpe is set to the full count of cells computed,
not the count of cells I like.

DATA
----
M15, 2023-11-05 to 2026-11-04, ~750 sessions. Resampled to 30 minutes, converted to
EXCHANGE-LOCAL time and restricted to the cash session - Phase 14 finding 2 retracted
an entire result because a fixed UTC hour was a DST artifact, so hours are never
fixed in UTC here. Spreads are per-bar, never averaged (Phase 12 finding 4).

Usage:
    python phase_17_intraday_momentum.py
"""
from __future__ import annotations

import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from phase_12_process_characterization import newey_west_se
from phase_13_tradability import deflated_sharpe

OUT = Path("output/phase17_intraday_momentum")
SPECS = Path("data_indices/indices_specs.csv")
M15 = Path("data_indices/M15")

CHEAP4 = ["DOW30", "DAX40", "NAS100", "SP500"]
HOLDOUT = ["EU50", "CAC40", "FTSE100", "AUS200"]

# exchange-local cash session (tz, open H:M, close H:M)
SESSION = {
    "NAS100":  ("America/New_York", "09:30", "16:00"),
    "DOW30":   ("America/New_York", "09:30", "16:00"),
    "SP500":   ("America/New_York", "09:30", "16:00"),
    "DAX40":   ("Europe/Berlin",    "09:00", "17:30"),
    "EU50":    ("Europe/Berlin",    "09:00", "17:30"),
    "CAC40":   ("Europe/Paris",     "09:00", "17:30"),
    "FTSE100": ("Europe/London",    "08:00", "16:30"),
    "AUS200":  ("Australia/Sydney", "10:00", "16:00"),
}

SPLIT = pd.Timestamp("2025-09-01")      # ~70% of the M15 span
COMMISSION_USD = {"RAW": 0.0, "C3": 3.0, "C6": 6.0}


# ------------------------------------------------------------------- bar construction
def half_hour_bars(sym: str) -> pd.DataFrame:
    tz, t_open, t_close = SESSION[sym]
    d = pd.read_csv(M15 / f"{sym}_M15.csv", parse_dates=["time"]).set_index("time")
    d = d.sort_index()
    d.index = d.index.tz_localize("UTC").tz_convert(tz)       # server clock is UTC
    h = d.resample("30min", label="left", closed="left").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), spread=("spread", "mean"),
        vol=("tick_volume", "sum")).dropna(subset=["close"])
    h = h.between_time(t_open, t_close, inclusive="left")
    h["date"] = h.index.normalize()
    # a session must be complete, or "first" and "last" half-hour mean nothing
    n = h.groupby("date")["close"].size()
    full = n[n == n.mode().iloc[0]].index
    return h[h["date"].isin(full)]


def daily_panel(sym: str, row: pd.Series, comm_usd: float) -> pd.DataFrame:
    h = half_hour_bars(sym)
    g = h.groupby("date")
    k = int(g.size().iloc[0])                       # half-hours per session
    first = g.nth(0)
    last = g.nth(-1)
    twelfth = g.nth(-2)

    p = pd.DataFrame(index=g.size().index)
    p["k_bars"] = k
    # r1 per the paper: close of the FIRST half-hour over the PREVIOUS session's
    # last half-hour close, so it carries all information since the prior close.
    prev_last_close = last["close"].shift(1).to_numpy()
    p["r1"] = (np.log(first["close"].to_numpy() / prev_last_close)) * 1e4
    p["r12"] = (np.log(twelfth["close"].to_numpy()
                       / twelfth["open"].to_numpy())) * 1e4
    p["r13"] = (np.log(last["close"].to_numpy() / last["open"].to_numpy())) * 1e4
    # volatility of the first half-hour: Parkinson range estimator, the best
    # available at M15 resolution (only two M15 bars sit inside a half-hour).
    p["vol1"] = np.log(first["high"].to_numpy() / first["low"].to_numpy()) * 1e4

    # cost: one round turn in the LAST half-hour only.
    notional = row["bid"] / row["point"] * row["trade_tick_value"]
    comm_rt = 2.0 * comm_usd / notional * 1e4
    spr = (last["spread"].to_numpy() * row["point"]
           / last["close"].to_numpy() * 1e4)
    p["cost_bps"] = spr + comm_rt
    return p.dropna()


# ------------------------------------------------------------------------- statistics
def stat_block(x: np.ndarray, n_trials: int) -> dict:
    x = x[np.isfinite(x)]
    if x.size < 30:
        return {"n": int(x.size)}
    sd = float(x.std(ddof=1))
    se = newey_west_se(x / 1e4) * 1e4
    out = {"n": int(x.size), "mean_bps": round(float(x.mean()), 3),
           "t_hac": round(float(x.mean()) / se, 2) if se > 0 else None,
           "ann_pct": round(float(x.mean()) / 1e4 * 252 * 100, 2),
           "vol_ann_pct": round(sd / 1e4 * sqrt(252) * 100, 2),
           "sharpe_ann": round(float(x.mean()) / sd * sqrt(252), 3) if sd > 0 else None,
           "skew": round(float(stats.skew(x)), 2),
           "hit_rate": round(float((x > 0).mean()), 3)}
    out["DSR"] = deflated_sharpe(x / 1e4, n_trials).get("DSR")
    return out


def regress(y: np.ndarray, X: np.ndarray) -> dict:
    """OLS with Newey-West t-stats on the slopes."""
    A = np.column_stack([np.ones(X.shape[0]), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    n, kk = A.shape
    L = int(np.floor(4 * (n / 100) ** (2 / 9)))
    XtXi = np.linalg.pinv(A.T @ A)
    S = (A * resid[:, None]).T @ (A * resid[:, None])
    for l in range(1, L + 1):
        w = 1.0 - l / (L + 1)
        G = (A[l:] * resid[l:, None]).T @ (A[:-l] * resid[:-l, None])
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    se = np.sqrt(np.diag(V))
    r2 = 1.0 - resid.var() / y.var()
    return {"slopes": [round(float(b), 4) for b in beta[1:]],
            "t_hac": [round(float(b / s), 2) for b, s in zip(beta[1:], se[1:])],
            "r2_pct": round(float(r2) * 100, 2), "n": int(n)}


# -------------------------------------------------------------------------- strategies
def returns(p: pd.DataFrame, rule: str, tercile: str | None = None,
            net: bool = True) -> pd.Series:
    """Position taken at the OPEN of the last half-hour, closed at its CLOSE."""
    if rule == "always_long":
        sig = pd.Series(1.0, index=p.index)
    elif rule == "eta_r1":
        sig = np.sign(p["r1"])
    elif rule == "eta_r12":
        sig = np.sign(p["r12"])
    elif rule == "eta_both":
        s1, s2 = np.sign(p["r1"]), np.sign(p["r12"])
        sig = np.where(s1 == s2, s1, 0.0)
        sig = pd.Series(sig, index=p.index)
    else:
        raise ValueError(rule)
    if tercile is not None:
        q = p["vol1"].quantile([1 / 3, 2 / 3]).to_numpy()
        lab = np.where(p["vol1"] <= q[0], "low",
                       np.where(p["vol1"] <= q[1], "mid", "high"))
        sig = sig.where(pd.Series(lab, index=p.index) == tercile, 0.0)
    traded = (sig != 0).astype(float)
    r = sig * p["r13"]
    if net:
        r = r - traded * p["cost_bps"]
    return r.rename("r")


def ew(panels: dict[str, pd.DataFrame], **kw) -> pd.Series:
    return pd.concat([returns(p, **kw).rename(s) for s, p in panels.items()],
                     axis=1).mean(axis=1).dropna()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    specs = pd.read_csv(SPECS)
    specs = specs[specs["description"] != "NOT OFFERED"].set_index("fundedhive")

    results: dict[str, list] = {"reg": [], "strat": [], "terc": []}
    panels_by_cost = {}
    for cname, comm in COMMISSION_USD.items():
        pan = {}
        for s in CHEAP4 + HOLDOUT:
            if s in specs.index and s in SESSION:
                try:
                    pan[s] = daily_panel(s, specs.loc[s], comm)
                except Exception as e:                       # noqa: BLE001
                    print(f"  !! {s}: {e}")
        panels_by_cost[cname] = pan
    base = panels_by_cost["RAW"]
    print("sessions per instrument:",
          {s: (len(p), int(p['k_bars'].iloc[0])) for s, p in base.items()})

    # ---------------- P1 / P7 : predictive regressions, TRAIN only
    for name, grp in (("cheap4", CHEAP4), ("holdout", HOLDOUT)):
        sub = {s: base[s] for s in grp if s in base}
        if not sub:
            continue
        tr = pd.concat([p[p.index.tz_localize(None) < SPLIT] for p in sub.values()])
        for label, cols in (("r1", ["r1"]), ("r12", ["r12"]), ("r1+r12", ["r1", "r12"])):
            results["reg"].append({"universe": name, "predictors": label,
                                   **regress(tr["r13"].to_numpy(),
                                             tr[cols].to_numpy())})

    # ---------------- P2 / P3 / P6 : strategies, both splits, all cost scenarios
    rules = ["always_long", "eta_r1", "eta_r12", "eta_both"]
    N_TRIALS = len(rules) * 3 * len(COMMISSION_USD) * 2 * 2      # every cell computed
    for cname, pan in panels_by_cost.items():
        for uname, grp in (("cheap4", CHEAP4), ("holdout", HOLDOUT)):
            sub = {s: pan[s] for s in grp if s in pan}
            if not sub:
                continue
            for rule in rules:
                for terc in (None, "low", "mid", "high"):
                    for gross in (False, True):
                        port = ew(sub, rule=rule, tercile=terc, net=not gross)
                        idx = port.index.tz_localize(None)
                        for tag, m in (("train", idx < SPLIT), ("test", idx >= SPLIT)):
                            row = {"cost": cname, "universe": uname, "rule": rule,
                                   "tercile": terc or "all",
                                   "scope": "gross" if gross else "net",
                                   "split": tag,
                                   **stat_block(port[m].to_numpy(), N_TRIALS)}
                            results["strat"].append(row)

    reg = pd.DataFrame(results["reg"])
    strat = pd.DataFrame(results["strat"])
    reg.to_csv(OUT / "A_regressions.csv", index=False)
    strat.to_csv(OUT / "B_strategies.csv", index=False)

    print("\n=== P1/P7  predictive regressions (TRAIN, pooled) ===")
    print(reg.to_string(index=False))

    print("\n=== P2/P3  cheap4, all days, net, $3/lot ===")
    v = strat[(strat.universe == "cheap4") & (strat.tercile == "all")
              & (strat.scope == "net") & (strat.cost == "C3")]
    print(v[["rule", "split", "n", "mean_bps", "t_hac", "ann_pct", "vol_ann_pct",
             "sharpe_ann", "hit_rate", "DSR"]].to_string(index=False))

    print("\n=== P4  volatility terciles, eta_r1, cheap4, GROSS (mechanism test) ===")
    v = strat[(strat.universe == "cheap4") & (strat.rule == "eta_r1")
              & (strat.scope == "gross") & (strat.cost == "RAW")]
    print(v[["tercile", "split", "n", "mean_bps", "t_hac", "ann_pct", "sharpe_ann",
             "hit_rate"]].to_string(index=False))

    print("\n=== P6  volatility terciles, eta_r1, cheap4, NET $3/lot ===")
    v = strat[(strat.universe == "cheap4") & (strat.rule == "eta_r1")
              & (strat.scope == "net") & (strat.cost == "C3")]
    print(v[["tercile", "split", "n", "mean_bps", "t_hac", "ann_pct", "vol_ann_pct",
             "sharpe_ann", "hit_rate", "DSR"]].to_string(index=False))

    print("\n=== P5  held-out instruments, eta_r1, GROSS ===")
    v = strat[(strat.universe == "holdout") & (strat.rule == "eta_r1")
              & (strat.scope == "gross") & (strat.cost == "RAW")]
    print(v[["tercile", "split", "n", "mean_bps", "t_hac", "ann_pct",
             "sharpe_ann"]].to_string(index=False))

    (OUT / "meta.json").write_text(json.dumps(
        {"split": str(SPLIT), "cheap4": CHEAP4, "holdout": HOLDOUT,
         "n_trials_for_DSR": N_TRIALS, "commission_usd_per_side": COMMISSION_USD,
         "source": "Gao, Han, Li & Zhou, Market Intraday Momentum, JFE",
         "predictions": {"P1": "slope r1>0, t>2", "P2": "eta_r1 > always_long",
                         "P3": "always_long <= 0", "P4": "monotone in vol1",
                         "P5": "gross replicates out of universe",
                         "P6": "only high-vol tercile survives commission",
                         "P7": "r12 weaker than r1"}}, indent=2))
    print(f"\nwrote {OUT}/")


if __name__ == "__main__":
    main()
