"""Phase 16 - P(pass FundedHive Phase 1) for the index book, under real costs.

This phase estimates NO new strategy. It takes the two return streams that Phases
12-15 actually established and asks the only remaining question: does either clear
the Step-1 barrier? Because nothing is being selected here, it costs no degrees of
freedom.

THE REGIME CHANGE THAT FORCES THIS REWRITE
------------------------------------------
FundedHive accounts are 100% SWAP-FREE (fundedhive.com, plus two independent
listings). The one result in this entire project that passed a deflated Sharpe
was "never hold these long overnight", worth +7-8%/yr - and Phase 13 decomposed it
exactly as:

    swap avoided (3.23 bps/day) - extra round turns (2.87) + negative gap (0.58)

On a swap-free account the first term is ZERO. The identity flips sign:

    0 - 2.87 + 0.58 = -2.29 bps/day  =  about -5.8%/yr

So on the challenge account the correct action is the OPPOSITE of the finding:
HOLD, do not go flat. The edge was a financing arbitrage against Exness's swap
book and it does not exist at the prop firm. Both streams are therefore simulated.

COSTS
-----
Raw spread is taken per-instrument from the live quotes (0.13-0.36 bps on the cheap
four). Commission is the binding term: FundedHive is listed at $3/lot and
trade_contract_size is 1.0 on every index, so the round turn in bps of notional is
2 * 3 / (bid/point * tick_value) * 1e4 - which is 1.12 bps on DOW30 but 7.78 on
SP500. Three cost scenarios are run because the per-lot figure is third-party and
unconfirmed:
    RAW   : spread only                (what Phases 13-15 assumed; optimistic)
    C3    : spread + $3/lot per side   (the cTrader listing)
    C6    : spread + $6/lot per side   (the review-site figure)

METHOD
------
Moving-block bootstrap (block = 10 trading days) of the realised equal-weight daily
net return series, so volatility clustering and the fat left tail are resampled as
they occurred rather than assumed Gaussian (Phase 12: Hill alpha 2.4-3.2, so a
normal approximation understates ruin). Three windows are reported separately:
FULL (5y), BEAR (2022) and BULL (the 2025-26 test window), because the headline
number is entirely a function of which one you believe.

Leverage is swept. For each leverage the simulator walks each path day by day and
applies the Step-1 rulebook; a path is a PASS only if it reaches the target with no
breach and with at least three qualifying profitable days.

Usage:
    python phase_16_challenge_probability.py --npaths 50000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("output/phase16_challenge_prob")
SPECS = Path("data_indices/indices_specs.csv")
D1 = Path("data_indices/D1")

CHEAP4 = ["DOW30", "DAX40", "NAS100", "SP500"]

# ----------------------------------------------------------------- FundedHive rules
# Official page (checked 2026-11-05) states 5% max daily loss, 10% STATIC overall
# loss, 3% max loss per trade. Phase-1 target is given as 8% by the review sites and
# 10% on the current official comparison table, so both are run.
RULES = dict(
    initial=5000.0,
    daily_loss_frac=0.05,      # of start-of-day balance
    total_loss_frac=0.10,      # STATIC: of initial balance
    max_trade_loss_frac=0.03,
    min_profit_days=3,
    profit_day_frac=0.01,      # a qualifying day is >= 1% of initial
)
TARGETS = {"8pct": 0.08, "10pct": 0.10}
HORIZONS = {"21d": 21, "63d": 63, "unlimited": 252}

BLOCK = 10
LEVERAGES = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]

WINDOWS = {
    "FULL": (pd.Timestamp("2021-10-27"), pd.Timestamp("2026-11-05")),
    "BEAR": (pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31")),
    "BULL": (pd.Timestamp("2025-05-06"), pd.Timestamp("2026-11-05")),
}


# --------------------------------------------------------------------------- returns
def load_d1(sym: str, ex: str) -> pd.DataFrame:
    f = D1 / f"{sym}_D1.csv"
    d = pd.read_csv(f, parse_dates=["time"]).set_index("time").sort_index()
    return d


def streams(specs: pd.DataFrame, comm_usd_per_side: float) -> dict[str, pd.DataFrame]:
    """Per-instrument daily net returns in bps for both candidate streams.

    hold    : log(close_t / close_{t-1}), ONE round turn amortised over the holding
              period is ignored (a buy-and-hold pays it once, not daily), so this is
              the gross daily return. Swap is zero by the firm's own rule.
    intraday: log(close_t / open_t) minus one full round turn EVERY day.
    """
    out = {}
    for sym, row in specs.iterrows():
        d = load_d1(sym, row["exness"])
        notional = row["bid"] / row["point"] * row["trade_tick_value"]
        comm_rt_bps = 2.0 * comm_usd_per_side / notional * 1e4
        # per-bar spread in bps of price, half the quote each way => one full
        # round turn costs (spread_entry+spread_exit)/2*point/price*1e4 ~= spread*point/price*1e4
        spr_bps = (d["spread"] * row["point"] / d["close"] * 1e4)
        rt_bps = spr_bps + comm_rt_bps
        hold = np.log(d["close"] / d["close"].shift(1)) * 1e4
        intraday = np.log(d["close"] / d["open"]) * 1e4 - rt_bps
        out[sym] = pd.DataFrame({"hold": hold, "intraday": intraday,
                                 "rt_bps": rt_bps}).dropna()
    return out


def portfolio(st: dict[str, pd.DataFrame], col: str) -> pd.Series:
    return pd.concat([v[col].rename(k) for k, v in st.items()], axis=1).mean(axis=1).dropna()


# ----------------------------------------------------------------------- simulator
def block_bootstrap(r: np.ndarray, npaths: int, nsteps: int, rng, block: int) -> np.ndarray:
    n = r.size
    nb = int(np.ceil(nsteps / block))
    starts = rng.integers(0, n, size=(npaths, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return r[idx.reshape(npaths, -1)[:, :nsteps]]


def simulate(daily_frac: np.ndarray, target: float, horizon: int, rules: dict) -> dict:
    """Walk each path under the Step-1 rulebook. daily_frac is P x T, fractional."""
    P, T = daily_frac.shape
    init = rules["initial"]
    eq = np.full(P, init)
    floor_total = init * (1.0 - rules["total_loss_frac"])
    alive = np.ones(P, bool)
    passed = np.zeros(P, bool)
    hit_target = np.zeros(P, bool)
    breach_daily = np.zeros(P, bool)
    breach_total = np.zeros(P, bool)
    prof_days = np.zeros(P, int)
    days_to_pass = np.full(P, -1)

    for t in range(min(T, horizon)):
        sod = eq.copy()
        step = daily_frac[:, t]
        eq = np.where(alive, sod * (1.0 + step), eq)
        # a qualifying profitable day
        prof_days += (alive & (eq - sod >= init * rules["profit_day_frac"])).astype(int)
        # daily loss limit, measured against start-of-day balance
        db = alive & (eq <= sod * (1.0 - rules["daily_loss_frac"]))
        tb = alive & (eq <= floor_total)
        breach_daily |= db
        breach_total |= tb
        alive &= ~(db | tb)
        newpass = alive & ~hit_target & (eq >= init * (1.0 + target))
        hit_target |= newpass
        days_to_pass = np.where(newpass, t + 1, days_to_pass)
        # once the target is hit the challenge is over; freeze the account
        alive &= ~hit_target

    passed = hit_target & (prof_days >= rules["min_profit_days"])
    return {
        "p_pass": round(float(passed.mean()), 4),
        "p_hit_target": round(float(hit_target.mean()), 4),
        "p_fail_min_days": round(float((hit_target & ~passed).mean()), 4),
        "p_breach_daily": round(float(breach_daily.mean()), 4),
        "p_breach_total": round(float(breach_total.mean()), 4),
        "p_timeout": round(float((~hit_target & ~breach_daily & ~breach_total).mean()), 4),
        "median_days_to_pass": (int(np.median(days_to_pass[hit_target]))
                                if hit_target.any() else None),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npaths", type=int, default=20000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261105)

    specs = pd.read_csv(SPECS)
    specs = specs[specs["fundedhive"].isin(CHEAP4)].set_index("fundedhive")

    cost_scen = {"RAW": 0.0, "C3": 3.0, "C6": 6.0}
    desc_rows, prob_rows = [], []

    for cname, comm in cost_scen.items():
        st = streams(specs, comm)
        for stream in ("hold", "intraday"):
            port = portfolio(st, stream)
            for wname, (a, b) in WINDOWS.items():
                s = port[(port.index >= a) & (port.index <= b)]
                if s.size < 60:
                    continue
                r = s.to_numpy() / 1e4
                mu, sd = float(r.mean()), float(r.std(ddof=1))
                desc_rows.append({
                    "cost": cname, "stream": stream, "window": wname, "n": int(r.size),
                    "ann_pct": round(mu * 252 * 100, 2),
                    "vol_ann_pct": round(sd * np.sqrt(252) * 100, 2),
                    "sharpe": round(mu / sd * np.sqrt(252), 3) if sd > 0 else None,
                    "worst_day_pct": round(float(r.min()) * 100, 2),
                    "mean_rt_bps": round(float(np.mean(
                        [v["rt_bps"].mean() for v in st.values()])), 3),
                })
                paths = block_bootstrap(r, args.npaths, max(HORIZONS.values()),
                                        rng, BLOCK)
                for lev in LEVERAGES:
                    lp = paths * lev
                    for tname, tgt in TARGETS.items():
                        for hname, hz in HORIZONS.items():
                            res = simulate(lp, tgt, hz, RULES)
                            prob_rows.append({
                                "cost": cname, "stream": stream, "window": wname,
                                "leverage": lev, "target": tname, "horizon": hname,
                                **res})

    desc = pd.DataFrame(desc_rows)
    prob = pd.DataFrame(prob_rows)
    desc.to_csv(OUT / "A_stream_descriptives.csv", index=False)
    prob.to_csv(OUT / "B_pass_probabilities.csv", index=False)

    print("\n=== STREAM DESCRIPTIVES (equal-weight cheap four) ===")
    print(desc.to_string(index=False))

    print("\n=== P(PASS) : target 8%, 21 sessions ===")
    v = prob[(prob.target == "8pct") & (prob.horizon == "21d")]
    print(v.pivot_table(index=["cost", "stream", "window"], columns="leverage",
                        values="p_pass").to_string())

    print("\n=== P(PASS) : target 8%, no time limit (252 sessions) ===")
    v = prob[(prob.target == "8pct") & (prob.horizon == "unlimited")]
    print(v.pivot_table(index=["cost", "stream", "window"], columns="leverage",
                        values="p_pass").to_string())

    print("\n=== best cell per cost scenario (8%, unlimited) ===")
    best = (prob[(prob.target == "8pct") & (prob.horizon == "unlimited")]
            .sort_values("p_pass", ascending=False)
            .groupby(["cost", "window"]).head(1))
    print(best.to_string(index=False))

    (OUT / "meta.json").write_text(json.dumps(
        {"rules": RULES, "targets": TARGETS, "horizons": HORIZONS,
         "block": BLOCK, "leverages": LEVERAGES, "npaths": args.npaths,
         "cost_scenarios": cost_scen, "universe": CHEAP4,
         "note": "FundedHive is swap-free; no financing term is applied to 'hold'."},
        indent=2))
    print(f"\nwrote {OUT}/")


if __name__ == "__main__":
    main()
