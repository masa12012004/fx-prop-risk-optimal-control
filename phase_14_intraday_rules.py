"""Phase 14 - intraday RULES, conditional long AND short.

Phase 13 tested unconditional direction. An unconditional short is the arithmetic
mirror of the long (-gross - cost), so it must lose wherever drift is positive; there
is nothing further to learn from it. The open question is CONDITIONAL direction: a
rule that decides, each day, which way to trade and for how long. That is where both
sides become live, and it is what this phase tests.

Everything is pre-registered. The rules, their predicted signs and the trial count are
fixed in RULES below before any result is read. Selection happens on TRAIN only;
TEST is read once, at the end, and never used to choose anything.

Constraints inherited from Phase 12/13, which rule out whole families in advance:
  - H1 variance ratios ~1.00 (martingale) -> no breakout rule on H1 autocorrelation.
    R7 is included anyway as a NEGATIVE CONTROL: it should fail, and if it passes,
    something is wrong with the harness rather than right about the market.
  - D1 VR < 1 on 45/45 -> reversion, not momentum, is the admissible daily family.
  - Vol regimes persist (P_ii 0.85-0.98) -> a vol filter is legitimate; a vol-based
    DIRECTION forecast is not (regime-conditional means were inconsistent).
  - Turnover is the binding cost: 252 round turns/yr = 4.1%/yr at current spreads.
    Rules that hold fewer hours are therefore favoured on cost before any signal.
  - N_eff = 1.28 -> the cross-sectional rule R5 is the only one with no net beta.

THE HOUR-SELECTION TRAP, handled explicitly: picking the best-paying hours on train
is a search over 24 candidates. Phase 12 found hours 0, 13, 14, 21 carry the same sign
on 6 of 6 instruments, which is cross-sectional replication rather than selection, so
R1 and R2 fix those hours a priori. `hour_scan()` separately reports ALL 24 hours with
a deflated Sharpe at n_trials=24, so the difference between a replicated structure and
a mined one stays visible.

Usage:
    python phase_14_intraday_rules.py
    python phase_14_intraday_rules.py --universe DOW30 DAX40 NAS100 SP500
"""
from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from phase_12_process_characterization import newey_west_se
from phase_13_tradability import deflated_sharpe, detect_session

DATA = Path("data_indices")
OUT = Path("output/phase14_intraday_rules")
SPECS = DATA / "indices_specs.csv"

SPLIT = pd.Timestamp("2025-05-06")          # same split as Phase 13
CHEAP4 = ["DOW30", "DAX40", "NAS100", "SP500"]

# Cash open/close hours in each index's OWN exchange timezone. The MT5 server clock
# is UTC - verified independently: DAX40 mean range peaks at 08:00 in January and
# 07:00 in July, which is Frankfurt 09:00 under both DST rules. Using exchange-local
# hours rather than fixed UTC hours is what makes these rules DST-proof; the fixed
# 21:00 UTC bar exists on only 217 of 1,290 days and would have been a silent bug.
EXCHANGE_TZ = {
    "NAS100": ("America/New_York", 9, 15), "DOW30": ("America/New_York", 9, 15),
    "SP500": ("America/New_York", 9, 15),
    "DAX40": ("Europe/Berlin", 9, 17), "EU50": ("Europe/Berlin", 9, 17),
    "CAC40": ("Europe/Paris", 9, 17), "FTSE100": ("Europe/London", 8, 16),
    "JPN225": ("Asia/Tokyo", 9, 14), "AUS200": ("Australia/Sydney", 10, 15),
}

# rule -> (predicted sign, one-line rationale). Fixed before any result is read.
RULES = {
    "R1_long_close_hour":   (+1, "cash close hour positive on 6/6 (Phase 12)"),
    "R2_short_open_hour":   (+1, "cash open hour negative on 6/6; short it"),
    "R3_gap_reversion":     (+1, "D1 VR<1 + negative overnight drift; fade the gap"),
    "R4_prevday_reversion": (+1, "D1 VR<1 on 45/45; fade yesterday"),
    "R5_xs_relative_value": (+1, "PC1=78.6%; dollar-neutral removes beta, fade spread"),
    "R6_vol_filtered_long": (+1, "vol regimes persist; avoid high-vol intraday long"),
    "R7_opening_range_bo":  (0,  "NEGATIVE CONTROL: H1 is a martingale, must fail"),
}


# --------------------------------------------------------------------------- data
def load(sym: str, tf: str) -> pd.DataFrame:
    f = DATA / tf / f"{sym}_{tf}.csv"
    if not f.exists():
        return pd.DataFrame()
    d = pd.read_csv(f, parse_dates=["time"]).set_index("time").sort_index()
    return d[~d.index.duplicated()]


def cost_bps_of(spr_in: np.ndarray, spr_out: np.ndarray, point: float,
                price: np.ndarray) -> np.ndarray:
    """Half the quoted spread each way, per bar. Never a sample average."""
    return (spr_in + spr_out) / 2.0 * point / price * 1e4


def hac_t(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size < 30:
        return float("nan")
    se = newey_west_se(x / 1e4) * 1e4
    return float(x.mean() / se) if se > 0 else float("nan")


def stat_block(x: np.ndarray, n_trials: int, per_year: float = 252.0) -> dict:
    x = x[np.isfinite(x)]
    if x.size < 30:
        return {"n": int(x.size)}
    sd = float(x.std(ddof=1))
    out = {"n": int(x.size), "mean_bps": round(float(x.mean()), 3),
           "t_hac": round(hac_t(x), 2),
           "ann_pct": round(float(x.mean()) / 1e4 * per_year * 100, 2),
           "sharpe_ann": round(float(x.mean()) / sd * sqrt(per_year), 3) if sd > 0 else None,
           "hit": round(float((x > 0).mean()), 4), "std_bps": round(sd, 1)}
    out.update(deflated_sharpe(x / 1e4, n_trials))
    return out


# -------------------------------------------------------------- per-symbol panel
def build_panel(sym: str, spec: pd.Series) -> pd.DataFrame:
    """Daily panel of everything a rule may condition on. All features are LAGGED or
    same-bar-open-known, so no rule can see its own outcome."""
    h1, d1 = load(sym, "H1"), load(sym, "D1")
    if h1.empty or d1.empty:
        return pd.DataFrame()
    point = float(spec["point"])
    h1 = h1.copy()
    h1["date"] = h1.index.normalize()
    h1["hour"] = h1.index.hour

    # one row per (date, hour) for the two fixed-hour rules
    hr = h1.set_index(["date", "hour"])

    # R1/R2 use the exchange's OWN local open and close hour, so daylight saving is
    # handled by the tz database instead of by a fixed UTC hour that silently drops
    # most of the sample.
    tzname, h_open, h_close = EXCHANGE_TZ.get(sym, ("UTC", 9, 15))
    local_hour = (h1.index.tz_localize("UTC").tz_convert(tzname)).hour
    rows = {}
    for tag, hh in (("open", h_open), ("close", h_close)):
        b = h1[local_hour == hh]
        if b.empty:
            continue
        b = b.groupby("date").agg(o=("open", "first"), c=("close", "last"),
                                  s=("spread", "first"))
        rows[f"{tag}hour_gross"] = np.log(b["c"] / b["o"]) * 1e4
        rows[f"{tag}hour_cost"] = pd.Series(
            cost_bps_of(b["s"].to_numpy(), b["s"].to_numpy(), point,
                        b["c"].to_numpy()), index=b.index)

    # full-session leg (the Phase 13 session window) for rules that hold all day
    sess = h1.groupby("date").agg(o=("open", "first"), c=("close", "last"),
                                  si=("spread", "first"), so=("spread", "last"),
                                  hi=("high", "max"), lo=("low", "min"),
                                  n=("close", "size"))
    sess = sess[sess["n"] >= 6]
    rows["day_gross"] = np.log(sess["c"] / sess["o"]) * 1e4
    rows["day_cost"] = pd.Series(
        cost_bps_of(sess["si"].to_numpy(), sess["so"].to_numpy(), point,
                    sess["c"].to_numpy()), index=sess.index)

    p = pd.DataFrame(rows)

    # ---- conditioning features, all strictly prior information
    d = d1.copy()
    d.index = d.index.normalize()
    d = d[~d.index.duplicated()]
    d1r = np.log(d["close"] / d["close"].shift(1)) * 1e4
    # d1r at date t is the return INTO t's close, so it is NOT known at t's open.
    # The last return available at today's open is the one dated yesterday: shift(1).
    # Without this shift, corr(prev_day_r, day_gross) = 0.9998 - the signal is the
    # outcome, which is the same same-bar-credit defect found in the GA-MSSR paper.
    p["prev_day_r"] = d1r.shift(1).reindex(p.index)
    p["gap_bps"] = (np.log(sess["o"] / d["close"].shift(1).reindex(sess.index)) * 1e4)
    # realised vol of the PREVIOUS 20 days, shifted so today is never included
    p["rv20_prev"] = (d1r.rolling(20).std().shift(1)).reindex(p.index)
    # opening-range: first 2 session hours, known before the rest of the day
    first2 = h1.groupby("date").head(2).groupby("date").agg(
        hi=("high", "max"), lo=("low", "min"), c=("close", "last"), o=("open", "first"))
    p["or_hi"] = first2["hi"]
    p["or_lo"] = first2["lo"]
    p["or_close"] = first2["c"]
    p["or_open"] = first2["o"]
    # remainder-of-day leg, entered after the opening range is complete
    rest = h1.groupby("date").apply(
        lambda g: pd.Series({"o": g["open"].iloc[2] if len(g) > 2 else np.nan,
                             "c": g["close"].iloc[-1],
                             "si": g["spread"].iloc[2] if len(g) > 2 else np.nan,
                             "so": g["spread"].iloc[-1]}), include_groups=False)
    p["rest_gross"] = np.log(rest["c"] / rest["o"]) * 1e4
    p["rest_cost"] = pd.Series(
        cost_bps_of(rest["si"].to_numpy(), rest["so"].to_numpy(), point,
                    rest["c"].to_numpy()), index=rest.index)
    p["symbol"] = sym
    return p


# ------------------------------------------------------------------------- rules
def apply_rules(p: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Each rule returns a net-bps series. Direction uses only prior information."""
    out = {}

    if "closehour_gross" in p:
        out["R1_long_close_hour"] = p["closehour_gross"] - p["closehour_cost"]
    if "openhour_gross" in p:
        out["R2_short_open_hour"] = -p["openhour_gross"] - p["openhour_cost"]

    # R3: fade the overnight gap, intraday. sign = -sign(gap); only act if gap is big
    thr = thresholds["gap"]
    sig = -np.sign(p["gap_bps"]).where(p["gap_bps"].abs() >= thr, 0.0)
    out["R3_gap_reversion"] = sig * p["day_gross"] - (sig != 0) * p["day_cost"]

    # R4: fade yesterday
    thr = thresholds["prev"]
    sig = -np.sign(p["prev_day_r"]).where(p["prev_day_r"].abs() >= thr, 0.0)
    out["R4_prevday_reversion"] = sig * p["day_gross"] - (sig != 0) * p["day_cost"]

    # R6: intraday long, but only when prior realised vol is below its train median
    thr = thresholds["rv"]
    sig = (p["rv20_prev"] <= thr).astype(float)
    out["R6_vol_filtered_long"] = sig * p["day_gross"] - sig * p["day_cost"]

    # R7 (negative control): opening-range breakout, both sides, rest of day
    up = p["or_close"] >= p["or_hi"] - 1e-12
    dn = p["or_close"] <= p["or_lo"] + 1e-12
    sig = np.where(up, 1.0, np.where(dn, -1.0, 0.0))
    sig = pd.Series(sig, index=p.index)
    out["R7_opening_range_bo"] = sig * p["rest_gross"] - (sig != 0) * p["rest_cost"]

    r = pd.DataFrame(out)
    r["symbol"] = p["symbol"]
    return r


def cross_sectional_rv(panels: dict[str, pd.DataFrame]) -> pd.Series:
    """R5: dollar-neutral intraday reversion ACROSS instruments.

    Rank the universe by yesterday's return; long the bottom half, short the top half,
    equal weight, held intraday only. Dollar-neutral means PC1 - which is 78.6% of all
    variance (Phase 12 finding 6) - is hedged out, so this is the one rule here with no
    net market beta. It is also the only defensible form of the user's hedging idea:
    a bet that the spread BETWEEN indices reverts, not a risk reduction.
    """
    prev = pd.DataFrame({s: p["prev_day_r"] for s, p in panels.items()}).dropna(how="all")
    gross = pd.DataFrame({s: p["day_gross"] for s, p in panels.items()})
    cost = pd.DataFrame({s: p["day_cost"] for s, p in panels.items()})
    idx = prev.index.intersection(gross.index).intersection(cost.index)
    prev, gross, cost = prev.loc[idx], gross.loc[idx], cost.loc[idx]
    # cross-sectional demeaning: weight = -(rank - mean rank), normalised to gross 1.0
    rk = prev.rank(axis=1)
    w = -(rk.sub(rk.mean(axis=1), axis=0))
    w = w.div(w.abs().sum(axis=1), axis=0).fillna(0.0)
    net = (w * gross).sum(axis=1) - (w.abs() * cost).sum(axis=1)
    valid = prev.notna().sum(axis=1) >= 3
    return net[valid]


def hour_scan(panels: dict[str, pd.DataFrame], specs: pd.DataFrame,
              universe: list[str]) -> pd.DataFrame:
    """Every hour, long and short, with a DSR at n_trials=48 (24 hours x 2 sides).

    Reported so the contrast is explicit: R1/R2 fix their hours from cross-sectional
    unanimity, whereas anything that only looks good HERE is a mined result.
    """
    recs = []
    for h in range(24):
        legs = []
        for s in universe:
            h1 = load(s, "H1")
            if h1.empty:
                continue
            point = float(specs.loc[s, "point"])
            b = h1[h1.index.hour == h]
            if len(b) < 200:
                continue
            b = b.copy()
            b.index = b.index.normalize()
            g = np.log(b["close"] / b["open"]) * 1e4
            c = cost_bps_of(b["spread"].to_numpy(), b["spread"].to_numpy(),
                            point, b["close"].to_numpy())
            legs.append(pd.Series(g.to_numpy() - c, index=b.index, name=s))
        if not legs:
            continue
        port = pd.concat(legs, axis=1).mean(axis=1).dropna()
        for side, series in (("long", port), ("short", -port - 0.0)):
            for tag, sl in (("train", series[series.index < SPLIT]),
                            ("test", series[series.index >= SPLIT])):
                if len(sl) < 100:
                    continue
                b = stat_block(sl.to_numpy(), 48)
                recs.append({"hour": h, "side": side, "split": tag, **b})
    return pd.DataFrame(recs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", nargs="*", default=CHEAP4)
    args = ap.parse_args()
    specs = pd.read_csv(SPECS)
    specs = specs[specs["description"] != "NOT OFFERED"].set_index("fundedhive")
    universe = [s for s in args.universe if s in specs.index]
    OUT.mkdir(parents=True, exist_ok=True)

    panels = {}
    for s in universe:
        p = build_panel(s, specs.loc[s])
        if not p.empty:
            panels[s] = p
            print(f"[panel] {s}: {len(p)} days", flush=True)

    # thresholds set on TRAIN ONLY, from the train distribution, not tuned for payoff
    tr_cat = pd.concat([p[p.index < SPLIT] for p in panels.values()])
    thresholds = {
        "gap": float(tr_cat["gap_bps"].abs().median()),
        "prev": float(tr_cat["prev_day_r"].abs().median()),
        "rv": float(tr_cat["rv20_prev"].median()),
    }
    print(f"[thresholds, train medians] {({k: round(v, 2) for k, v in thresholds.items()})}")

    rule_nets = {s: apply_rules(p, thresholds) for s, p in panels.items()}
    n_trials = len(RULES) * len(universe)

    recs = []
    for rule in RULES:
        legs = [r[rule].rename(s) for s, r in rule_nets.items() if rule in r]
        if not legs:
            continue
        port = pd.concat(legs, axis=1).mean(axis=1).dropna()
        for tag, sl in (("train", port[port.index < SPLIT]),
                        ("test", port[port.index >= SPLIT])):
            recs.append({"rule": rule, "predicted_sign": RULES[rule][0],
                         "rationale": RULES[rule][1], "scope": "PORTFOLIO_EW",
                         "split": tag, **stat_block(sl.to_numpy(), n_trials)})
        for s, r in rule_nets.items():
            if rule not in r:
                continue
            x = r[rule].dropna()
            for tag, sl in (("train", x[x.index < SPLIT]), ("test", x[x.index >= SPLIT])):
                recs.append({"rule": rule, "predicted_sign": RULES[rule][0],
                             "scope": s, "split": tag,
                             **stat_block(sl.to_numpy(), n_trials)})

    rv = cross_sectional_rv(panels)
    for tag, sl in (("train", rv[rv.index < SPLIT]), ("test", rv[rv.index >= SPLIT])):
        recs.append({"rule": "R5_xs_relative_value", "predicted_sign": +1,
                     "rationale": RULES["R5_xs_relative_value"][1],
                     "scope": "PORTFOLIO_DOLLAR_NEUTRAL", "split": tag,
                     **stat_block(sl.to_numpy(), n_trials)})

    res = pd.DataFrame(recs)
    res.to_csv(OUT / "phase14_rules.csv", index=False)
    scan = hour_scan(panels, specs, universe)
    scan.to_csv(OUT / "phase14_hour_scan.csv", index=False)
    (OUT / "phase14_meta.json").write_text(json.dumps(
        {"split": str(SPLIT), "universe": universe, "n_trials_rules": n_trials,
         "n_trials_hour_scan": 48, "thresholds_train": thresholds,
         "rules": {k: {"predicted_sign": v[0], "rationale": v[1]}
                   for k, v in RULES.items()}}, indent=2))
    print(f"\nwrote {OUT / 'phase14_rules.csv'} and phase14_hour_scan.csv")


if __name__ == "__main__":
    main()
