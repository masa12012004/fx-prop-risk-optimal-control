"""Phase 13 - is the Phase 12 intraday drift actually TRADABLE?

Phase 12 measured, on 9 of 9 indices, that the daily drift is positive intraday and
negative overnight, and that long overnight additionally pays ~2 bps/night of swap.
That is a property of the price series. It is NOT yet a strategy, because a strategy
has to pay the spread twice and has to hold a position over a definite clock window.

This phase prices every case at execution. There is no parameter to fit and no search:
the seven cases below are enumerated in advance with a predicted sign, so the honest
trial count is (cases x instruments) and the deflated Sharpe is computed against it.

THE SEVEN CASES, with the sign each must show to be called a success:

  1 intraday_long_D1    D1 open -> D1 close, long            predict +  (Phase 12 F1)
  2 overnight_long_D1   D1 close -> next D1 open, long, swap  predict -  (F1 + swap)
  3 buyhold_long_D1     D1 close -> close, long, swap         predict +  but < case 1
  4 session_long_H1     cash-session open -> close, long      predict +  THE MAIN TEST
  5 session_short_H1    same window, short                    predict -  (mirror of 4)
  6 offsession_long_H1  all hours OUTSIDE the session, long    predict <= 0
  7 overnight_short_D1  short overnight; swap_short = 0        predict +  (F1 mirror,
                        and the one case where financing is free rather than hostile)

Case 7 is the one genuinely new idea the Phase 12 table implies: the overnight leg has
a negative drift AND Exness charges nothing to hold a short. If that survives costs it
is an edge that does not exist on the long side at all.

Execution contract, identical to the FX work:
  - entry at the OPEN of the first bar of the window, exit at the CLOSE of the last
  - round-turn cost = (spread_entry + spread_exit)/2 x point, i.e. half the quoted
    spread each way (buy the ask, sell the bid). Per-bar spread, never a sample mean -
    Phase 12 finding 4 showed spreads fell 3-6x in 2025-26, so an average spread
    prices neither regime correctly.
  - swap applied per night held, tripled on the broker's rollover-3-days weekday.
  - gross and net are both reported so cost attribution stays visible.

Every case is reported on TRAIN and TEST, and separately on the CHEAP-SPREAD subperiod
(2025-05-01 on), because that is the cost regime that will actually apply forward.

Usage:
    python phase_13_tradability.py
    python phase_13_tradability.py --symbols NAS100 DAX40
"""
from __future__ import annotations

import argparse
import json
from math import e, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from phase_12_process_characterization import newey_west_se

DATA = Path("data_indices")
OUT = Path("output/phase13_tradability")
SPECS = DATA / "indices_specs.csv"

TRAIN_FRAC = 0.70
CHEAP_SPREAD_START = pd.Timestamp("2025-05-01")   # from Phase 12 finding 4

# Predicted sign per case, fixed BEFORE running. +1 / -1 / 0 ("must not be positive").
PREDICTED = {
    "intraday_long_D1": +1,
    "overnight_long_D1": -1,
    "buyhold_long_D1": +1,
    "session_long_H1": +1,
    "session_short_H1": -1,
    "offsession_long_H1": 0,
    "overnight_short_D1": +1,
}

SESSION_COVERAGE = 0.60   # shortest contiguous hour block holding 60% of daily range


# ------------------------------------------------------------------ data / session
def load(sym: str, tf: str) -> pd.DataFrame:
    f = DATA / tf / f"{sym}_{tf}.csv"
    if not f.exists():
        return pd.DataFrame()
    d = pd.read_csv(f, parse_dates=["time"]).set_index("time").sort_index()
    return d[~d.index.duplicated()]


def detect_session(h1: pd.DataFrame, coverage: float = SESSION_COVERAGE) -> list[int]:
    """Shortest contiguous block of hours holding `coverage` of the mean daily range.

    Data-driven rather than hard-coded, because the server clock offset and the DST
    convention are the broker's, not ours, and a wrong assumption here would silently
    trade an index outside its own cash hours - where Phase 12 shows the range is a
    third of session level while the spread is not.
    """
    rng = (np.log(h1["high"] / h1["low"])).groupby(h1.index.hour).mean()
    rng = rng.reindex(range(24), fill_value=0.0)
    total = float(rng.sum())
    if total <= 0:
        return list(range(24))
    best = None
    for length in range(1, 25):
        for start in range(24):
            hrs = [(start + i) % 24 for i in range(length)]
            if float(rng.loc[hrs].sum()) / total >= coverage:
                if best is None or length < len(best):
                    best = hrs
                break
        if best is not None:
            break
    return best or list(range(24))


# ------------------------------------------------------------------------ costing
def round_turn_bps(spr_entry: np.ndarray, spr_exit: np.ndarray,
                   point: float, price: np.ndarray) -> np.ndarray:
    """Half the quoted spread each way, in bps of price. Per-bar, never averaged."""
    cost_price = (spr_entry + spr_exit) / 2.0 * point
    return cost_price / price * 1e4


def swap_bps(nights: np.ndarray, swap_points: float,
             point: float, price: np.ndarray) -> np.ndarray:
    """Signed financing in bps. swap_points<0 is a charge; swap_short is 0 here."""
    return nights * swap_points * point / price * 1e4


def nights_for(dates: pd.DatetimeIndex, triple_weekday: int) -> np.ndarray:
    """Nights charged for a one-night hold starting on each date (triple on one day)."""
    wd = dates.weekday.to_numpy()
    return np.where(wd == triple_weekday, 3.0, 1.0)


# -------------------------------------------------------------------- the 7 cases
def build_trades(sym: str, spec: pd.Series) -> pd.DataFrame:
    """One row per (case, date) with gross_bps, cost_bps, swap_bps, net_bps."""
    d1, h1 = load(sym, "D1"), load(sym, "H1")
    if d1.empty or h1.empty:
        return pd.DataFrame()
    point = float(spec["point"])
    swap_l = float(spec["swap_long"]) if pd.notna(spec["swap_long"]) else 0.0
    swap_s = float(spec["swap_short"]) if pd.notna(spec["swap_short"]) else 0.0
    trip = int(spec["swap_rollover3days"]) if pd.notna(spec["swap_rollover3days"]) else 2
    # MT5 encodes rollover3days as a weekday index 0=Sunday..6=Saturday; pandas uses
    # Monday=0, so shift. Exness reports 5 => Friday.
    trip_pd = (trip - 1) % 7

    rows = []
    o, c, hi, sp = d1["open"], d1["close"], d1["high"], d1["spread"]

    # --- case 1: intraday, D1 bar open -> close, long
    g = np.log(c / o) * 1e4
    cost = round_turn_bps(sp.to_numpy(), sp.to_numpy(), point, c.to_numpy())
    rows.append(pd.DataFrame({"case": "intraday_long_D1", "time": d1.index,
                              "gross_bps": g.to_numpy(), "cost_bps": cost,
                              "swap_bps": 0.0}))

    # --- case 2: overnight long, D1 close -> next open, pays swap_long
    nxt_o = o.shift(-1)
    g = (np.log(nxt_o / c) * 1e4).dropna()
    idx = g.index
    n = nights_for(idx, trip_pd)
    cost = round_turn_bps(sp.loc[idx].to_numpy(), sp.loc[idx].to_numpy(),
                          point, c.loc[idx].to_numpy())
    rows.append(pd.DataFrame({"case": "overnight_long_D1", "time": idx,
                              "gross_bps": g.to_numpy(), "cost_bps": cost,
                              "swap_bps": swap_bps(n, swap_l, point, c.loc[idx].to_numpy())}))

    # --- case 7: overnight SHORT, same window, swap_short (zero on this broker)
    rows.append(pd.DataFrame({"case": "overnight_short_D1", "time": idx,
                             "gross_bps": -g.to_numpy(), "cost_bps": cost,
                             "swap_bps": swap_bps(n, swap_s, point, c.loc[idx].to_numpy())}))

    # --- case 3: buy and hold, close -> close, one night of swap per bar
    g = (np.log(c / c.shift(1)) * 1e4).dropna()
    idx = g.index
    n = nights_for(idx, trip_pd)
    # held continuously, so the spread is paid once at the start, not every day;
    # charge it amortised over the sample length to stay comparable per-bar
    cost = round_turn_bps(sp.loc[idx].to_numpy(), sp.loc[idx].to_numpy(),
                          point, c.loc[idx].to_numpy()) / max(len(idx), 1)
    rows.append(pd.DataFrame({"case": "buyhold_long_D1", "time": idx,
                              "gross_bps": g.to_numpy(), "cost_bps": cost,
                              "swap_bps": swap_bps(n, swap_l, point, c.loc[idx].to_numpy())}))

    # --- cases 4,5,6: H1 cash session vs outside it
    sess = detect_session(h1)
    h1 = h1.copy()
    h1["date"] = h1.index.normalize()
    h1["in_sess"] = h1.index.hour.isin(sess)

    for tag, mask in (("session", h1["in_sess"]), ("offsession", ~h1["in_sess"])):
        sub = h1[mask]
        if sub.empty:
            continue
        g = sub.groupby("date").agg(
            entry=("open", "first"), exit=("close", "last"),
            spr_in=("spread", "first"), spr_out=("spread", "last"), bars=("close", "size"))
        g = g[g["bars"] >= 2]
        if g.empty:
            continue
        gross = np.log(g["exit"] / g["entry"]).to_numpy() * 1e4
        cost = round_turn_bps(g["spr_in"].to_numpy(), g["spr_out"].to_numpy(),
                              point, g["exit"].to_numpy())
        if tag == "session":
            rows.append(pd.DataFrame({"case": "session_long_H1", "time": g.index,
                                      "gross_bps": gross, "cost_bps": cost, "swap_bps": 0.0}))
            rows.append(pd.DataFrame({"case": "session_short_H1", "time": g.index,
                                      "gross_bps": -gross, "cost_bps": cost, "swap_bps": 0.0}))
        else:
            # the off-session window straddles rollover, so a long there pays swap
            n = nights_for(pd.DatetimeIndex(g.index), trip_pd)
            rows.append(pd.DataFrame({"case": "offsession_long_H1", "time": g.index,
                                      "gross_bps": gross, "cost_bps": cost,
                                      "swap_bps": swap_bps(n, swap_l, point,
                                                           g["exit"].to_numpy())}))

    t = pd.concat(rows, ignore_index=True).dropna(subset=["gross_bps"])
    t["net_bps"] = t["gross_bps"] - t["cost_bps"] + t["swap_bps"]
    t["symbol"] = sym
    t["session_hours"] = ",".join(map(str, sess))
    return t


# ------------------------------------------------------------------------ stats
def deflated_sharpe(r: np.ndarray, n_trials: int) -> dict:
    """Bailey & Lopez de Prado (2014). SR here is PER TRADE, matching the FX work."""
    nd = NormalDist()
    r = r[np.isfinite(r)]
    T = r.size
    if T < 30:
        return {}
    sd = float(r.std(ddof=1))
    if sd <= 0:
        return {}
    sr = float(r.mean()) / sd
    g1 = float(pd.Series(r).skew())
    g2 = float(pd.Series(r).kurt()) + 3.0
    gamma = 0.5772156649                              # Euler-Mascheroni
    N = max(n_trials, 2)
    sr0 = ((1 - gamma) * nd.inv_cdf(1 - 1 / N)
           + gamma * nd.inv_cdf(1 - 1 / (N * e))) / sqrt(T)
    denom = sqrt(max(1e-12, 1 - g1 * sr + (g2 - 1) / 4 * sr ** 2))
    z = (sr - sr0) * sqrt(T - 1) / denom
    return {"SR_per_trade": round(sr, 5), "SR0_noise": round(sr0, 5),
            "DSR": round(nd.cdf(z), 4), "n_trials": N}


def summarise(x: np.ndarray, per_year: float) -> dict:
    x = x[np.isfinite(x)]
    if x.size < 30:
        return {"n": int(x.size)}
    mu = float(x.mean())
    sd = float(x.std(ddof=1))
    se = newey_west_se(x / 1e4) * 1e4
    return {"n": int(x.size),
            "mean_bps": round(mu, 3),
            "t_hac": round(mu / se, 3) if se > 0 else None,
            "ann_pct": round(mu / 1e4 * per_year * 100, 2),
            "ann_sharpe": round(mu / sd * sqrt(per_year), 3) if sd > 0 else None,
            "hit_rate": round(float((x > 0).mean()), 4),
            "std_bps": round(sd, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=None)
    args = ap.parse_args()

    specs = pd.read_csv(SPECS)
    specs = specs[specs["description"] != "NOT OFFERED"].set_index("fundedhive")
    syms = args.symbols or list(specs.index)
    OUT.mkdir(parents=True, exist_ok=True)

    tapes = []
    for s in syms:
        if s not in specs.index:
            continue
        t = build_trades(s, specs.loc[s])
        if t.empty:
            print(f"[skip] {s}")
            continue
        tapes.append(t)
        print(f"[ok] {s}: {len(t):,} case-days | session hours "
              f"{t['session_hours'].iloc[0]}", flush=True)
    tape = pd.concat(tapes, ignore_index=True)
    tape.to_csv(OUT / "phase13_trades.csv", index=False)

    # one split date for every instrument so cases stay comparable
    dates = np.sort(tape["time"].unique())
    split = pd.Timestamp(dates[int(len(dates) * TRAIN_FRAC)])
    n_trials = len(PREDICTED) * len(tapes)      # honest enumerated trial count

    recs = []
    for (case, sym), g in tape.groupby(["case", "symbol"]):
        g = g.sort_values("time")
        per_year = 252.0
        for tag, sl in (("train", g[g.time < split]),
                        ("test", g[g.time >= split]),
                        ("cheap_spread", g[g.time >= CHEAP_SPREAD_START])):
            if len(sl) < 30:
                continue
            rec = {"case": case, "symbol": sym, "split": tag,
                   "predicted_sign": PREDICTED[case]}
            rec.update({f"net_{k}": v for k, v in
                        summarise(sl["net_bps"].to_numpy(), per_year).items()})
            rec.update({f"gross_{k}": v for k, v in
                        summarise(sl["gross_bps"].to_numpy(), per_year).items()})
            rec["mean_cost_bps"] = round(float(sl["cost_bps"].mean()), 3)
            rec["mean_swap_bps"] = round(float(sl["swap_bps"].mean()), 3)
            if tag == "train":
                rec.update(deflated_sharpe(sl["net_bps"].to_numpy() / 1e4, n_trials))
            recs.append(rec)

    # equal-weight portfolio per case: average the per-instrument net across symbols
    for case, g in tape.groupby("case"):
        pv = g.pivot_table(index="time", columns="symbol", values="net_bps")
        port = pv.mean(axis=1).dropna()
        for tag, sl in (("train", port[port.index < split]),
                        ("test", port[port.index >= split]),
                        ("cheap_spread", port[port.index >= CHEAP_SPREAD_START])):
            if len(sl) < 30:
                continue
            rec = {"case": case, "symbol": "PORTFOLIO_EW", "split": tag,
                   "predicted_sign": PREDICTED[case],
                   "n_instruments": int(pv.shape[1])}
            rec.update({f"net_{k}": v for k, v in
                        summarise(sl.to_numpy(), 252.0).items()})
            if tag == "train":
                rec.update(deflated_sharpe(sl.to_numpy() / 1e4, n_trials))
            recs.append(rec)

    res = pd.DataFrame(recs)
    res.to_csv(OUT / "phase13_summary.csv", index=False)
    (OUT / "phase13_meta.json").write_text(json.dumps(
        {"split_date": str(split), "n_trials_enumerated": n_trials,
         "cheap_spread_start": str(CHEAP_SPREAD_START),
         "predicted_signs": PREDICTED,
         "sessions": {t["symbol"].iloc[0]: t["session_hours"].iloc[0] for t in tapes}},
        indent=2))
    print(f"\nsplit={split.date()}  enumerated trials={n_trials}")
    print(f"wrote {OUT / 'phase13_summary.csv'}")


if __name__ == "__main__":
    main()
