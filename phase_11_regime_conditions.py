"""Phase 11 - Regime-conditioned edge map: WHEN does each variant make money?

THE QUESTION
------------
Experiments 001-003 showed no unconditional edge. The natural follow-up is
whether an edge exists CONDITIONALLY - in high volatility, in a particular trend
state, when carry is crowded - so the book could be switched on and off by
regime instead of run always.

That is a legitimate question and also the single easiest way to fool yourself in
this entire project. With ~1,000 trades and a free choice of slices, profitable
subsets are guaranteed to appear: at 20 independent slices you expect one at
p<0.05 from luck alone. strategy_forex.md already forbids the naive version
("Do not choose the winning variant and relabel the same history as untouched
OOS"), so this file is built around three defences.

DEFENCE 1 - PRE-SPECIFICATION WITH ECONOMIC RATIONALE
Every condition below was written down with its predicted SIGN before any
returns were computed. A condition that works in the wrong direction is a
failure, not a discovery. H1 is special: it is derived algebraically rather than
guessed, so it acts as a positive control - if H1 fails to appear, the
measurement machinery itself is broken and nothing else here can be trusted.

DEFENCE 2 - MONOTONICITY, NOT BUCKET-PICKING
The headline test is not "is some bucket profitable" but "does mean net R change
monotonically across ordered buckets". A single winning bucket is cheap to get by
chance; a clean gradient across five is not. Significance comes from a
permutation test on the bucket-rank Spearman correlation, which holds the
realised trade outcomes fixed and reshuffles their bucket assignment. That is the
right null: it asks whether the observed gradient could arise from an arbitrary
relabelling of the same returns, which is exactly the data-mining failure mode.

DEFENCE 3 - EXPLICIT MULTIPLE-TESTING ACCOUNTING
Bucket edges are fitted on DEVELOPMENT only and carried unchanged into the later
periods. Every test is counted, a Bonferroni threshold is derived from that
count, and the Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) is computed
against the real number of project trials - the check repeatedly deferred until
now.

PRE-SPECIFIED HYPOTHESES
------------------------
H1  stop_pips          + : DERIVED. cost_in_R = cost_pips/stop_pips is an
                           identity, so for a constant gross edge net R must rise
                           with stop size. Positive control for the machinery.
H2  atr_ratio          + : vol expansion (ATR20/ATR100 > 1) means breakouts
                           follow through rather than mean-revert.
H3  dist_sma50         - : a carry unwind already underway (price below trend)
                           should cascade further than one starting from highs.
H4  abs_carry          + : a larger rate differential is a more crowded carry
                           position, so its unwind is more violent.
H5  xs_vol_pct         + : carry crashes are systemic. Broad FX vol high =
                           risk-off = stronger unwinds.
H6  compression        - : a tighter entry range relative to ADR stores more
                           energy for the break.
H7  weekday            ? : EXPLORATORY, weak rationale, reported but discounted.
                           Included because 4c skipped Mondays without testing it.

PROTOCOL
--------
Primary test set is the carry_unwind variant (7 hypotheses). with_carry and
price_only are reported as independent confirmation, NOT as extra search.
Development: 2021-11-01..2024-10-31 | Evaluation: 2024-11-01..2026-04-30
Recent:      2026-05-01..2026-10-31  (already inspected; weakest evidence)

Usage:
    python phase_11_regime_conditions.py
    python phase_11_regime_conditions.py --variant with_carry
    python phase_11_regime_conditions.py --nbuckets 3 --nperm 20000
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from math import e, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"
TAPES = ROOT / "output" / "edge_research_v1"
OUT = ROOT / "output" / "phase11_regime"

SPECS = pd.read_csv(ROOT / "output" / "phase1_audit" / "symbol_specs.csv").set_index("pair")

DEV_START, DEV_END = pd.Timestamp("2021-11-01"), pd.Timestamp("2024-10-31")
EVAL_START, EVAL_END = pd.Timestamp("2024-11-01"), pd.Timestamp("2026-04-30")
REC_START, REC_END = pd.Timestamp("2026-05-01"), pd.Timestamp("2026-10-31")

# name -> (predicted sign, rationale tag)
HYPOTHESES = {
    "stop_pips":   (+1, "H1 derived: cost_r = cost_pips/stop_pips identity"),
    "atr_ratio":   (+1, "H2 vol expansion -> breakout follow-through"),
    "dist_sma50":  (-1, "H3 unwind already underway cascades further"),
    "abs_carry":   (+1, "H4 crowded carry -> violent unwind"),
    "xs_vol_pct":  (+1, "H5 systemic risk-off -> stronger unwind"),
    "compression": (-1, "H6 tighter range stores more energy"),
    "weekday":     (0,  "H7 EXPLORATORY, weak rationale"),
}

MAJORS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCHF", "USDCAD", "NZDUSD"]


def pip_size(pair: str) -> float:
    return SPECS.loc[pair, "point"] * 10.0 if pair in SPECS.index else 0.0001


@lru_cache(maxsize=64)
def load_d1(pair: str) -> pd.DataFrame:
    f = DATA / "D1" / f"{pair}_D1.csv"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_csv(f, index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    return df[["open", "high", "low", "close"]]


def _atr(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=max(5, n // 2)).mean()


@lru_cache(maxsize=64)
def regime_frame(pair: str) -> pd.DataFrame:
    """Per-date regime features for one pair. Every column is shifted one day so
    only information available BEFORE the trading day can enter."""
    d = load_d1(pair)
    if d.empty:
        return pd.DataFrame()
    ps = pip_size(pair)
    out = pd.DataFrame(index=d.index)
    a20, a100 = _atr(d, 20), _atr(d, 100)
    out["atr20_pips"] = a20 / ps
    out["atr_ratio"] = a20 / a100
    out["atr_pct"] = a20.rolling(252, min_periods=60).rank(pct=True)
    out["dist_sma50"] = (d["close"] - d["close"].rolling(50, min_periods=25).mean()) / a20
    out["dist_sma200"] = (d["close"] - d["close"].rolling(200, min_periods=100).mean()) / a20
    out["rel_vol"] = a20 / d["close"]
    return out.shift(1)


@lru_cache(maxsize=1)
def xs_vol_series() -> pd.Series:
    """Cross-sectional mean relative volatility across the majors: a risk-off
    proxy, percentile-ranked against its own trailing year."""
    cols = {}
    for p in MAJORS:
        r = regime_frame(p)
        if not r.empty:
            cols[p] = r["rel_vol"]
    if not cols:
        return pd.Series(dtype=float)
    m = pd.DataFrame(cols).mean(axis=1)
    return m.rolling(252, min_periods=60).rank(pct=True)


def load_tape(variant: str) -> pd.DataFrame:
    t = pd.read_csv(TAPES / f"{variant}_trades.csv")
    t["entry_time"] = pd.to_datetime(t["entry_time"])
    t["date"] = t["entry_time"].dt.normalize()
    t["net_r"] = t["gross_r"] - t["cost_r"]
    t["abs_carry"] = t["carry"].abs()
    t["weekday"] = t["entry_time"].dt.weekday
    t = t.reset_index(drop=True)

    feats = []
    for pair, g in t.groupby("pair"):
        rf = regime_frame(pair)
        if rf.empty:
            feats.append(pd.DataFrame(index=g.index))
            continue
        block = rf.reindex(g["date"].to_numpy())
        block.index = g.index
        feats.append(block)
    t = pd.concat([t, pd.concat(feats).reindex(t.index)], axis=1)

    xs = xs_vol_series()
    t["xs_vol_pct"] = xs.reindex(t["date"].to_numpy()).to_numpy() if len(xs) else np.nan
    # The stop is the distance to the opposite range boundary, so stop/ADR is a
    # faithful proxy for the entry range's compression against normal vol.
    t["compression"] = t["stop_pips"] / t["atr20_pips"]
    return t


def period_of(d: pd.Timestamp) -> str:
    if DEV_START <= d <= DEV_END:
        return "development"
    if EVAL_START <= d <= EVAL_END:
        return "evaluation"
    if REC_START <= d <= REC_END:
        return "recent"
    return "other"


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #

def tstat(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2 or x.std(ddof=1) == 0:
        return np.nan
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(x.size)))


def _spearman(a, b) -> float:
    return float(pd.Series(np.asarray(a, dtype=float))
                 .corr(pd.Series(np.asarray(b, dtype=float)), method="spearman"))


def bucket_profile(df: pd.DataFrame, col: str, edges: np.ndarray) -> pd.DataFrame:
    b = pd.cut(df[col], bins=edges, labels=False, include_lowest=True, duplicates="drop")
    rows = []
    for k in sorted(pd.Series(b).dropna().unique()):
        m = (b == k).to_numpy()
        s = df.loc[m, "net_r"].to_numpy()
        if s.size == 0:
            continue
        rows.append({"bucket": int(k), "n": int(s.size), "mean_r": float(np.mean(s)),
                     "t": tstat(s)})
    return pd.DataFrame(rows)


def monotonicity_test(df: pd.DataFrame, col: str, edges: np.ndarray,
                      nperm: int, rng) -> tuple[float, float, pd.DataFrame]:
    """Spearman rho between bucket rank and mean net R, with a permutation null."""
    prof = bucket_profile(df, col, edges)
    if len(prof) < 3:
        return np.nan, np.nan, prof
    obs = _spearman(prof["bucket"], prof["mean_r"])

    b = pd.cut(df[col], bins=edges, labels=False, include_lowest=True, duplicates="drop")
    valid = b.notna().to_numpy()
    bv = b[valid].to_numpy().astype(int)
    rv = df.loc[valid, "net_r"].to_numpy()
    ks = np.unique(bv)
    masks = [bv == k for k in ks]
    ranks = np.arange(len(ks))
    null = np.empty(nperm)
    for i in range(nperm):
        perm = rng.permutation(rv)
        null[i] = _spearman(ranks, [perm[m].mean() for m in masks])
    null = null[np.isfinite(null)]
    p = float((np.abs(null) >= abs(obs)).mean()) if null.size else np.nan
    return obs, p, prof


def deflated_sharpe(r: np.ndarray, n_trials: int) -> dict:
    """Deflated Sharpe Ratio, Bailey & Lopez de Prado (2014).

    Corrects an observed Sharpe for (a) how many strategy variants were tried and
    (b) non-normality of the returns. SR0 is the Sharpe you would EXPECT as the
    best of n_trials pure-noise strategies, so a DSR below ~0.95 means the result
    is indistinguishable from the luckiest of that many coin flips.
    """
    nd = NormalDist()
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    T = r.size
    if T < 30:
        return {"error": "too few observations"}
    sd = r.std(ddof=1)
    if sd == 0:
        return {"error": "zero variance"}
    sr = r.mean() / sd
    g1 = float(pd.Series(r).skew())
    g2 = float(pd.Series(r).kurt()) + 3.0          # pandas kurt is excess
    gamma = 0.5772156649
    N = max(n_trials, 2)
    sr0 = ((1 - gamma) * nd.inv_cdf(1 - 1 / N)
           + gamma * nd.inv_cdf(1 - 1 / (N * e))) / sqrt(T)
    denom = sqrt(max(1e-12, 1 - g1 * sr + (g2 - 1) / 4 * sr ** 2))
    z = (sr - sr0) * sqrt(T - 1) / denom
    return {"n_obs": T, "sharpe_per_trade": round(sr, 5),
            "skew": round(g1, 3), "kurtosis": round(g2, 3),
            "n_trials": N, "SR0_expected_max_noise": round(sr0, 5),
            "DSR": round(nd.cdf(z), 4)}


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="carry_unwind",
                    choices=["carry_unwind", "with_carry", "price_only"])
    ap.add_argument("--nbuckets", type=int, default=5)
    ap.add_argument("--nperm", type=int, default=10000)
    args = ap.parse_args()
    rng = np.random.default_rng(20261104)
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 102)
    print(f"PHASE 11 - REGIME-CONDITIONED EDGE MAP   (primary variant: {args.variant})")
    print("=" * 102)

    tape = load_tape(args.variant)
    tape["period"] = tape["date"].map(period_of)
    dev = tape[tape.period == "development"]
    ev = tape[tape.period == "evaluation"]
    rec = tape[tape.period == "recent"]

    print(f"\nTape: {len(tape)} trades | development {len(dev)} | evaluation {len(ev)} "
          f"| recent {len(rec)}")
    for nm, d in (("development", dev), ("evaluation", ev), ("recent", rec)):
        if len(d):
            print(f"  {nm:<12} unconditional mean net R = {d.net_r.mean():+.5f}  "
                  f"t = {tstat(d.net_r.to_numpy()):+.2f}")

    print("\n" + "=" * 102)
    print("STEP 1 - MONOTONICITY ON DEVELOPMENT ONLY  (bucket edges frozen here)")
    print("=" * 102)
    print(f"{'hypothesis':<13} {'pred':>5} {'rho':>7} {'perm p':>8} {'sign ok':>8} "
          f"{'n':>6}   rationale")
    print("-" * 102)

    results, edges_store = [], {}
    for col, (pred, why) in HYPOTHESES.items():
        if col not in dev.columns:
            continue
        sub = dev[np.isfinite(dev[col])]
        if len(sub) < 100:
            continue
        if col == "weekday":
            edges = np.array([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5])
        else:
            edges = np.unique(np.nanquantile(sub[col], np.linspace(0, 1, args.nbuckets + 1)))
        if len(edges) < 4:
            continue
        rho, p, _ = monotonicity_test(sub, col, edges, args.nperm, rng)
        ok = "n/a" if pred == 0 else ("YES" if np.sign(rho) == pred else "NO")
        edges_store[col] = edges
        results.append({"hypothesis": col, "predicted_sign": pred, "rho_dev": round(rho, 4),
                        "perm_p_dev": round(p, 5), "sign_correct": ok, "n_dev": len(sub),
                        "rationale": why})
        print(f"{col:<13} {pred:>+5} {rho:>+7.3f} {p:>8.4f} {ok:>8} {len(sub):>6}   {why}")

    res = pd.DataFrame(results)
    n_tests = len(res)
    bonf = 0.05 / max(n_tests, 1)
    print("-" * 102)
    print(f"{n_tests} hypotheses tested on the primary variant "
          f"=> Bonferroni threshold p < {bonf:.4f}")
    passed = res[(res.perm_p_dev < bonf) & (res.sign_correct != "NO")]
    print(f"Surviving development WITH the predicted sign: "
          f"{list(passed.hypothesis) if len(passed) else 'NONE'}")

    # every hypothesis gets its buckets carried forward, pass or fail, so the
    # full search is on the record rather than only the winners
    print("\n" + "=" * 102)
    print("STEP 2 - FROZEN DEVELOPMENT BUCKETS APPLIED TO THE LATER PERIODS")
    print("=" * 102)
    carried = []
    for col in res.hypothesis:
        e = edges_store[col]
        bd = pd.cut(dev[col], bins=e, labels=False, include_lowest=True, duplicates="drop")
        be = pd.cut(ev[col], bins=e, labels=False, include_lowest=True, duplicates="drop")
        br = pd.cut(rec[col], bins=e, labels=False, include_lowest=True, duplicates="drop")
        pe = bucket_profile(ev[np.isfinite(ev[col])], col, e)
        rho_e = _spearman(pe["bucket"], pe["mean_r"]) if len(pe) >= 3 else np.nan
        rho_d = float(res.loc[res.hypothesis == col, "rho_dev"].iloc[0])
        flag = "HOLDS" if (np.isfinite(rho_e) and np.sign(rho_e) == np.sign(rho_d)) else "breaks"
        print(f"\n--- {col}   dev rho {rho_d:+.3f} -> eval rho {rho_e:+.3f}   [{flag}]")
        print(f"  {'bucket':>7} {'range':>20} {'n_dev':>6} {'R_dev':>9} "
              f"{'n_eval':>7} {'R_eval':>9} {'n_rec':>6} {'R_rec':>9}")
        for k in range(len(e) - 1):
            dv = dev.loc[(bd == k).to_numpy(), "net_r"]
            evv = ev.loc[(be == k).to_numpy(), "net_r"]
            rcv = rec.loc[(br == k).to_numpy(), "net_r"]
            rs = f"[{e[k]:.2f},{e[k+1]:.2f}]"
            print(f"  {k:>7} {rs:>20} {len(dv):>6} "
                  f"{(dv.mean() if len(dv) else float('nan')):>+9.4f} {len(evv):>7} "
                  f"{(evv.mean() if len(evv) else float('nan')):>+9.4f} {len(rcv):>6} "
                  f"{(rcv.mean() if len(rcv) else float('nan')):>+9.4f}")
            carried.append({"hypothesis": col, "bucket": k, "range": rs,
                            "n_dev": len(dv), "r_dev": dv.mean() if len(dv) else np.nan,
                            "n_eval": len(evv), "r_eval": evv.mean() if len(evv) else np.nan,
                            "n_rec": len(rcv), "r_rec": rcv.mean() if len(rcv) else np.nan,
                            "rho_dev": rho_d, "rho_eval": rho_e, "status": flag})
    pd.DataFrame(carried).to_csv(OUT / f"carried_buckets_{args.variant}.csv", index=False)

    print("\n" + "=" * 102)
    print("STEP 3 - INDEPENDENT CONFIRMATION ON THE OTHER TWO VARIANTS")
    print("=" * 102)
    print("(same hypotheses, same predicted signs, same frozen edges - not a fresh search)")
    conf = []
    for variant in [v for v in ("carry_unwind", "with_carry", "price_only") if v != args.variant]:
        t2 = load_tape(variant)
        t2["period"] = t2["date"].map(period_of)
        d2 = t2[t2.period == "development"]
        print(f"\n  {variant}  (development n={len(d2)}, mean net R {d2.net_r.mean():+.5f})")
        for col, (pred, _) in HYPOTHESES.items():
            if col not in d2.columns or col not in edges_store:
                continue
            s2 = d2[np.isfinite(d2[col])]
            if len(s2) < 100:
                continue
            p2 = bucket_profile(s2, col, edges_store[col])
            if len(p2) < 3:
                continue
            rho2 = _spearman(p2["bucket"], p2["mean_r"])
            agree = "n/a" if pred == 0 else \
                    ("agrees" if np.sign(rho2) == pred else "disagrees")
            print(f"    {col:<13} rho {rho2:>+6.3f}   {agree}")
            conf.append({"variant": variant, "hypothesis": col, "rho": round(rho2, 4),
                         "predicted_sign": pred, "agreement": agree})
    if conf:
        pd.DataFrame(conf).to_csv(OUT / "confirmation_other_variants.csv", index=False)

    print("\n" + "=" * 102)
    print("STEP 4 - DEFLATED SHARPE RATIO")
    print("=" * 102)
    print("The trial count must cover the WHOLE project search, not just this file:")
    print("4a/4b/4c grids, 4d grids, ~150 configs across phases 4-8, 10 model families")
    print("x 2 configs x 3 thresholds (exp 002), 5 variants (exp 003), plus these 7.")
    print("200 is a conservative lower bound.\n")
    print(f"  {'period':<12} {'n_trials':>9} {'SR/trade':>10} {'SR0 noise':>11} {'DSR':>8}")
    rows = []
    for label, d in (("development", dev), ("evaluation", ev)):
        if len(d) < 30:
            continue
        for nt in (1, 20, 200):
            ds = deflated_sharpe(d.net_r.to_numpy(), nt)
            if "error" in ds:
                continue
            print(f"  {label:<12} {nt:>9} {ds['sharpe_per_trade']:>+10.4f} "
                  f"{ds['SR0_expected_max_noise']:>+11.4f} {ds['DSR']:>8.4f}")
            rows.append({"period": label, **ds})
    if rows:
        pd.DataFrame(rows).to_csv(OUT / f"deflated_sharpe_{args.variant}.csv", index=False)

    res.to_csv(OUT / f"hypothesis_tests_{args.variant}.csv", index=False)
    with open(OUT / f"summary_{args.variant}.json", "w") as f:
        json.dump({"variant": args.variant, "n_tests": n_tests,
                   "bonferroni_threshold": bonf,
                   "survived": list(passed.hypothesis) if len(passed) else [],
                   "unconditional_dev_mean_r": float(dev.net_r.mean()),
                   "unconditional_eval_mean_r": float(ev.net_r.mean())}, f, indent=2)
    print(f"\nOutputs: {OUT}")


if __name__ == "__main__":
    main()
