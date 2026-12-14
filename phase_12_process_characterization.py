"""Phase 12 - characterise the index-CFD return process BEFORE designing any rule.

This phase deliberately estimates NO strategy. It estimates the data-generating
process, because the admissible strategy class is a consequence of that process and
not a matter of taste. Phase 11 failed in a way that could not be diagnosed precisely
because seven rules were tested against an unmeasured process.

Nothing here is a search over signals, so nothing here spends a degree of freedom:
every quantity is an estimator of a population parameter with a stated standard error,
not the best of N trials. Strategy hypotheses come in Phase 13, informed by this.

Methods, all classical:
  A  Data audit and session geometry (what hours each instrument actually quotes)
  B  Moments, Jarque-Bera normality, Hill tail index -> risk model, stop placement
  C  Drift with Newey-West HAC errors, decomposed OVERNIGHT vs INTRADAY, then
     netted against the measured swap -> is the risk premium reachable at all?
  D  Lo-MacKinlay variance ratios, heteroskedasticity-robust -> trend vs reversion
  E  Hurst exponent by variance-of-aggregates scaling -> same, independently
  F  Ljung-Box on returns (predictability) and on squared returns (vol clustering)
  G  The cost identity in bps -> minimum admissible stop per instrument
  H  Markov chain on volatility states: transition matrix, stationary law, expected
     durations, chi-square test against independence -> is conditioning tradable?

Usage:
    python phase_12_process_characterization.py
    python phase_12_process_characterization.py --tf D1 --symbols NAS100 SP500
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA = Path("data_indices")
OUT = Path("output/phase12_process")
SPECS = DATA / "indices_specs.csv"

# Train fraction. Every estimate is reported on TRAIN and on TEST so that stability is
# visible; no parameter is ever chosen on TEST.
TRAIN_FRAC = 0.70

VR_LAGS = [2, 4, 8, 16, 32]
LB_LAGS = 10
HURST_SCALES = [1, 2, 4, 8, 16, 32, 64]
N_VOL_STATES = 3


# --------------------------------------------------------------------------- utils
def load(sym: str, tf: str) -> pd.DataFrame:
    f = DATA / tf / f"{sym}_{tf}.csv"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_csv(f, parse_dates=["time"]).set_index("time").sort_index()
    return df[~df.index.duplicated()]


def log_returns(close: pd.Series) -> pd.Series:
    """Log returns. Additive across time, which every scaling law below assumes."""
    return np.log(close / close.shift(1)).dropna()


def newey_west_se(x: np.ndarray, lags: int | None = None) -> float:
    """HAC standard error of the sample mean under serial correlation.

    Returns are serially correlated and heteroskedastic, so the iid se = s/sqrt(n)
    understates uncertainty - exactly the error that makes a drift look significant
    when it is not. Bartlett kernel, Newey-West (1987).
    """
    n = x.size
    if n < 10:
        return float("nan")
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))  # Newey-West plug-in rule
    e = x - x.mean()
    gamma0 = float(e @ e) / n
    s = gamma0
    for j in range(1, lags + 1):
        w = 1.0 - j / (lags + 1)                        # Bartlett weight
        gj = float(e[j:] @ e[:-j]) / n
        s += 2.0 * w * gj
    return float(np.sqrt(max(s, 0.0) / n))


# ------------------------------------------------------------------- B  moments
def moments(r: np.ndarray) -> dict:
    n = r.size
    sk = float(stats.skew(r, bias=False))
    ku = float(stats.kurtosis(r, fisher=False, bias=False))
    jb = n / 6.0 * (sk ** 2 + (ku - 3.0) ** 2 / 4.0)    # Jarque-Bera ~ chi2(2)
    # Hill estimator of the left-tail index on the worst 5%: alpha < 4 implies the
    # fourth moment does not exist, which is what makes a fixed stop behave quite
    # unlike the Gaussian case and is the reason stops are sized off ATR, not sigma.
    loss = np.sort(-r[r < 0])[::-1]
    k = max(10, int(0.05 * n))
    hill = float("nan")
    if loss.size > k and loss[k - 1] > 0:
        hill = 1.0 / np.mean(np.log(loss[:k] / loss[k - 1]))
    return {
        "n": n,
        "mean_bps": round(float(r.mean()) * 1e4, 3),
        "std_bps": round(float(r.std(ddof=1)) * 1e4, 2),
        "skew": round(sk, 3),
        "kurtosis": round(ku, 2),
        "JB": round(float(jb), 1),
        "JB_p": float(stats.chi2.sf(jb, 2)),
        "hill_alpha_left": round(hill, 2),
    }


# ------------------------------------------------------------------ C  drift
def drift(r: np.ndarray, per_year: float) -> dict:
    """Annualised drift with a HAC t-statistic. The t is the only honest headline."""
    if r.size < 30:
        return {}
    mu, se = float(r.mean()), newey_west_se(r)
    sd = float(r.std(ddof=1))
    return {
        "n": r.size,
        "mean_bps": round(mu * 1e4, 3),
        "hac_se_bps": round(se * 1e4, 3),
        "t_hac": round(mu / se, 3) if se and np.isfinite(se) and se > 0 else None,
        "ann_drift_pct": round(mu * per_year * 100, 2),
        "ann_vol_pct": round(sd * np.sqrt(per_year) * 100, 2),
        "ann_sharpe": round(mu / sd * np.sqrt(per_year), 3) if sd > 0 else None,
    }


def overnight_intraday(df: pd.DataFrame) -> pd.DataFrame:
    """Split each daily bar into the gap and the session.

    overnight_t = log(open_t / close_{t-1})   -> the leg that pays swap
    intraday_t  = log(close_t / open_t)       -> the leg that does not
    They sum exactly to the close-to-close log return, so the decomposition is an
    identity and the two drifts must add to the total. This is the single most
    decision-relevant number in the phase: the swap table charges only the first leg.
    """
    o, c = df["open"], df["close"]
    return pd.DataFrame({
        "overnight": np.log(o / c.shift(1)),
        "intraday": np.log(c / o),
        "total": np.log(c / c.shift(1)),
    }).dropna()


# ------------------------------------------------------- D  variance ratios
def variance_ratio(r: np.ndarray, q: int) -> tuple[float, float, float]:
    """Lo-MacKinlay (1988) VR(q) with the heteroskedasticity-robust statistic z*.

    VR(q) = Var(q-period return) / (q * Var(1-period return)).
      VR > 1  positive serial correlation -> trending  -> breakout admissible
      VR < 1  negative serial correlation -> reverting  -> fade admissible
      VR = 1  martingale                               -> neither
    The robust z* matters: GARCH alone biases the homoskedastic statistic, so a naive
    test reports false trending on any volatile series. Indices are strongly GARCH.
    """
    n = r.size
    if n < q * 10:
        return float("nan"), float("nan"), float("nan")
    mu = r.mean()
    e = r - mu
    var1 = float(e @ e) / (n - 1)
    if var1 <= 0:
        return float("nan"), float("nan"), float("nan")
    # overlapping q-period sums
    cs = np.concatenate([[0.0], np.cumsum(r)])
    qsum = cs[q:] - cs[:-q]
    m = q * (n - q + 1) * (1.0 - q / n)                 # Lo-MacKinlay unbiasing
    varq = float(((qsum - q * mu) ** 2).sum()) / m
    vr = varq / var1
    # robust variance of VR: theta(q) = sum_j [2(q-j)/q]^2 * delta_j
    e2 = e ** 2
    denom = float(e2.sum()) ** 2
    if denom <= 0:
        return vr, float("nan"), float("nan")
    theta = 0.0
    for j in range(1, q):
        delta = float((e2[j:] * e2[:-j]).sum()) * n / denom
        theta += (2.0 * (q - j) / q) ** 2 * delta
    if theta <= 0:
        return vr, float("nan"), float("nan")
    z = np.sqrt(n) * (vr - 1.0) / np.sqrt(theta)
    return float(vr), float(z), float(2 * stats.norm.sf(abs(z)))


# ------------------------------------------------------------------ E  Hurst
def hurst_aggvar(r: np.ndarray, scales=HURST_SCALES) -> dict:
    """H from the scaling of the variance of aggregated returns: Var(k) ~ k^(2H).

    Constructed independently of the VR test, so agreement between the two is real
    corroboration rather than one statistic restated. H = 0.5 is a random walk,
    H > 0.5 persistent (trending), H < 0.5 antipersistent (reverting).
    """
    xs, ys = [], []
    for k in scales:
        if r.size < k * 20:
            continue
        m = (r.size // k) * k
        agg = r[:m].reshape(-1, k).sum(axis=1)
        v = agg.var(ddof=1)
        if v > 0:
            xs.append(np.log(k))
            ys.append(np.log(v))
    if len(xs) < 3:
        return {"H": None}
    sl, ic, rv, pv, se = stats.linregress(xs, ys)
    return {"H": round(sl / 2, 4), "H_se": round(se / 2, 4),
            "H_r2": round(rv ** 2, 4)}


# -------------------------------------------------------------- F  Ljung-Box
def ljung_box(x: np.ndarray, h: int = LB_LAGS) -> dict:
    n = x.size
    xc = x - x.mean()
    denom = float(xc @ xc)
    if denom <= 0:
        return {"LB_Q": None, "LB_p": None}
    q = 0.0
    for k in range(1, h + 1):
        rk = float(xc[k:] @ xc[:-k]) / denom
        q += rk ** 2 / (n - k)
    q *= n * (n + 2)
    return {"LB_Q": round(q, 2), "LB_p": float(stats.chi2.sf(q, h))}


# --------------------------------------------------------- H  Markov regimes
def markov_vol_regimes(r: pd.Series, k: int = N_VOL_STATES, win: int = 20) -> dict:
    """Discretise realised volatility into k states and fit a Markov chain.

    Conditioning on a regime is only tradable if the regime PERSISTS long enough to
    act on. The transition matrix answers that directly: expected duration is
    1/(1-P_ii), and a chi-square test of the transition counts against row
    independence says whether there is any memory at all. If the chain is close to
    iid, regime-switching cannot work - the likely real cause of the Phase 11 result.
    """
    rv = r.rolling(win).std()
    d = pd.DataFrame({"r": r, "rv": rv}).dropna()
    if len(d) < 200:
        return {}
    qs = np.array(d["rv"].quantile(np.linspace(0, 1, k + 1)).to_numpy(), dtype=float)
    qs[0], qs[-1] = -np.inf, np.inf
    st = pd.cut(d["rv"], bins=qs, labels=False, duplicates="drop").astype(int)
    # state at t is known from data up to t and predicts the return at t+1
    cur, nxt = st.to_numpy()[:-1], st.to_numpy()[1:]
    cnt = np.zeros((k, k))
    for a, b in zip(cur, nxt):
        cnt[a, b] += 1
    rows = cnt.sum(axis=1, keepdims=True)
    P = np.divide(cnt, rows, out=np.zeros_like(cnt), where=rows > 0)
    chi2v, pval = None, None
    if (rows > 0).all() and cnt.sum() > 0:
        exp = rows @ cnt.sum(axis=0, keepdims=True) / cnt.sum()
        ok = exp > 0
        chi2v = float(((cnt[ok] - exp[ok]) ** 2 / exp[ok]).sum())
        pval = float(stats.chi2.sf(chi2v, (k - 1) ** 2))
    w, v = np.linalg.eig(P.T)
    i = int(np.argmin(np.abs(w - 1.0)))
    pi = np.real(v[:, i])
    pi = pi / pi.sum()
    fwd = d["r"].to_numpy()[1:]
    cond = {}
    for s in range(k):
        m = cur == s
        if m.sum() > 20:
            cond[f"state{s}"] = {
                "n": int(m.sum()),
                "mean_next_bps": round(float(fwd[m].mean()) * 1e4, 2),
                "std_next_bps": round(float(fwd[m].std(ddof=1)) * 1e4, 2),
                "persist_Pii": round(float(P[s, s]), 3),
                "exp_duration_bars": round(1.0 / max(1e-9, 1.0 - float(P[s, s])), 1),
                "stationary_pi": round(float(pi[s]), 3),
            }
    return {"P": np.round(P, 3).tolist(),
            "chi2_vs_independence": round(chi2v, 1) if chi2v is not None else None,
            "chi2_p": pval, "states": cond}


# ------------------------------------------------------------------- G  cost
def cost_identity(df: pd.DataFrame, spec: pd.Series) -> dict:
    """The cost identity in bps, so instruments in different currencies compare.

    cost_r = cost_bps / stop_bps. Inverting it gives the SMALLEST stop that keeps
    cost below a chosen fraction of risk - an ex-ante eligibility screen, the same
    one that excluded the USD majors from the FX work.
    """
    px = float(df["close"].iloc[-1])
    pt = float(spec["point"])
    sp_pts = float(df["spread"].mean()) if "spread" in df.columns else float("nan")
    cost_bps = sp_pts * pt / px * 1e4 if np.isfinite(sp_pts) and px > 0 else float("nan")
    rng = float((np.log(df["high"] / df["low"])).mean() * 1e4)
    out = {"mean_spread_points": round(sp_pts, 2) if np.isfinite(sp_pts) else None,
           "cost_bps_round_turn": round(cost_bps, 3) if np.isfinite(cost_bps) else None,
           "mean_bar_range_bps": round(rng, 1),
           "cost_over_range": round(cost_bps / rng, 5) if rng and np.isfinite(cost_bps) else None}
    if np.isfinite(cost_bps):
        for mc in (0.02, 0.05, 0.10):
            out[f"min_stop_bps_at_cost_r_{mc}"] = round(cost_bps / mc, 1)
    return out


# -------------------------------------------------------------------- driver
def analyse(sym: str, tf: str, spec: pd.Series, per_year: float) -> dict:
    df = load(sym, tf)
    if df.empty or len(df) < 300:
        return {"symbol": sym, "tf": tf, "status": f"insufficient data ({len(df)})"}

    split = df.index[int(len(df) * TRAIN_FRAC)]
    res: dict = {
        "symbol": sym, "exness": spec["exness"], "tf": tf, "status": "ok",
        "bars": len(df), "first": str(df.index[0]), "last": str(df.index[-1]),
        "years": round((df.index[-1] - df.index[0]).days / 365.25, 2),
        "split_date": str(split),
        "hours_quoted": sorted({int(h) for h in df.index.hour.unique()}),
        "cost": cost_identity(df, spec),
    }

    r_all = log_returns(df["close"])
    for tag, r in (("train", r_all[r_all.index < split]),
                   ("test", r_all[r_all.index >= split])):
        a = r.to_numpy()
        if a.size < 300:
            continue
        blk = {"moments": moments(a), "drift": drift(a, per_year),
               "autocorr_returns": ljung_box(a), "hurst": hurst_aggvar(a),
               "vol_clustering": ljung_box(a ** 2)}
        vr = {}
        for q in VR_LAGS:
            v, z, p = variance_ratio(a, q)
            vr[f"q{q}"] = {"VR": round(v, 4) if np.isfinite(v) else None,
                           "z_robust": round(z, 2) if np.isfinite(z) else None,
                           "p": p if np.isfinite(p) else None}
        blk["variance_ratio"] = vr
        res[tag] = blk

    if tf == "D1":
        oi = overnight_intraday(df)
        tr = oi[oi.index < split]
        res["decomposition_train"] = {
            leg: drift(tr[leg].dropna().to_numpy(), per_year)
            for leg in ("overnight", "intraday", "total")
        }
        sl = spec.get("swap_long", np.nan)
        px = float(df["close"].iloc[-1])
        if pd.notna(sl) and px > 0:
            swap_bps = float(sl) * float(spec["point"]) / px * 1e4
            on = res["decomposition_train"]["overnight"]
            res["decomposition_train"]["swap_long_bps_per_night"] = round(swap_bps, 3)
            if "mean_bps" in on:
                res["decomposition_train"]["overnight_net_of_swap_bps"] = round(
                    on["mean_bps"] + swap_bps, 3)
        rtr = r_all[r_all.index < split]
        res["markov_vol_train"] = markov_vol_regimes(rtr)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="*", default=["D1", "H1"])
    ap.add_argument("--symbols", nargs="*", default=None)
    args = ap.parse_args()

    specs = pd.read_csv(SPECS)
    specs = specs[specs["description"] != "NOT OFFERED"].set_index("fundedhive")
    syms = args.symbols or list(specs.index)
    PER_YEAR = {"D1": 252.0, "H4": 252 * 6.0, "H1": 252 * 24.0,
                "M15": 252 * 96.0, "M1": 252 * 1440.0}

    OUT.mkdir(parents=True, exist_ok=True)
    allres = []
    for tf in args.tf:
        for s in syms:
            if s not in specs.index:
                continue
            r = analyse(s, tf, specs.loc[s], PER_YEAR[tf])
            allres.append(r)
            msg = f"[{tf}] {s}: {r['status']}"
            if r["status"] == "ok":
                msg += f" | {r['bars']:,} bars {r['years']}y"
            print(msg, flush=True)
    (OUT / "phase12_results.json").write_text(json.dumps(allres, indent=2, default=str))
    print(f"\nwrote {OUT / 'phase12_results.json'}")


if __name__ == "__main__":
    main()
