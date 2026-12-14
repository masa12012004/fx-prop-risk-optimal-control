"""Phase 19 - the deployable strategy, and the equity curves that say where we stand.

THE STRATEGY, FULLY SPECIFIED
-----------------------------
Name: Controlled Beta Harvest (CBH).

  Universe   DOW30, DAX40, NAS100, SP500, equal weight. Chosen in Phase 12 on cost
             grounds (0.13-0.36 bps raw spread) and frozen since.
  Position   LONG the basket, held continuously. The account is swap-free, so the
             Phase 13 "go flat overnight" result is void (Phase 16) and going flat
             would only pay 252 round turns a year, which Phase 17 showed costs
             3.2 bps/day - more than any measured signal is worth.
  Leverage   L_t = Pi(e_t, d_t, k_t, v_t), the dynamic-programming policy of
             Phase 18, where e=equity, d=days remaining, k=profitable days banked,
             v=volatility state. This is the only moving part.
  Vol state  3-state Markov chain on 20-day realised volatility, quantile cutoffs
             estimated on TRAIN only and applied causally thereafter.
  Rebalance  daily at the open; policy value 0 means flat.

THE MATHEMATICS IT USES, AND WHERE
----------------------------------
  Statistics          Newey-West HAC standard errors; quantile estimation of the
                      return support; Parkinson range volatility.
  Probability         the objective itself is a probability, P(goal before barrier);
                      the 41-atom empirical measure per volatility state.
  Algebra             the cost identity cost_R = cost_bps / move_bps; the
                      stationary law as the unit left-eigenvector of P.
  Calculus            the Hamilton-Jacobi-Bellman structure of the control problem,
                      discretised; the log/exp map between log and simple returns.
  Stochastic calculus Browne (1999), AAP 31:551-577 - P(reach goal by deadline) is
                      the value of a digital option; the drift-independence result
                      that licenses control without alpha.
  Numerical methods   backward induction on a 73 x 4 x 3 state lattice; nearest-
                      neighbour projection of equity onto the grid; moving-block
                      bootstrap.
  Markov processes    the volatility chain (P_ii 0.87-0.975, Phase 12) supplies the
                      transition law that the policy conditions on.
  Optimisation        the Bellman maximisation over the leverage grid at every state.

WHAT THIS PHASE ADDS BEYOND 18b
-------------------------------
18b proved the control advantage survives out of sample on BOOTSTRAPPED paths with
a daily-close breach test. Two things were still missing, and both are fixed here.

(1) REALISED equity curves. Bootstrapped paths are not history. The frozen
    train-fitted policy is walked through the actual test period, day by day, with
    no refitting, and plotted.

(2) THE INTRADAY BREACH TEST - the caveat flagged as decisive. Phases 16 and 18
    checked the 5% daily limit against the daily CLOSE. The real limit triggers on
    FLOATING equity. Two tests here:
      (a) exact, from M15: the equal-weight basket's intraday path is rebuilt from
          the session open and its minimum taken, so the true worst floating
          excursion of the PORTFOLIO is used. Available 2023-11 onward.
      (b) conservative bound, from D1: the sum of each instrument's own worst low.
          This overstates breaches, because the four do not bottom simultaneously.
    If (a) destroys the result, the result is dead and this file says so.

Outputs: four PNG equity-curve figures plus the CSV behind each.

Usage:
    python phase_19_strategy_equity_curves.py --npaths 20000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase_18_optimal_control import (
    DAILY_LOSS, EQ_HI, EQ_LO, EQ_STEP, LEVERAGES, MIN_PROFIT_DAYS, N_QUANT, N_VOL,
    PROFIT_DAY, TOTAL_LOSS, conditional_support, solve,
)

OUT = Path("output/phase19_strategy")
SPECS = Path("data_indices/indices_specs.csv")
D1, M15 = Path("data_indices/D1"), Path("data_indices/M15")
CHEAP4 = ["DOW30", "DAX40", "NAS100", "SP500"]
SPLIT = pd.Timestamp("2025-05-06")
TARGET, HORIZON = 0.08, 21
BLOCK = 10

# dataviz reference palette, light mode, categorical slots in fixed order.
# Slots 1-3 are the documented all-pairs-passing subset in both modes.
C_POLICY, C_CONST, C_1X = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
C_BAD = "#e34948"


# ------------------------------------------------------------------------ data layer
def basket() -> pd.DataFrame:
    """Daily equal-weight basket: close-to-close return and worst intraday excursion."""
    rc, worst = {}, {}
    for s in CHEAP4:
        d = pd.read_csv(D1 / f"{s}_D1.csv", parse_dates=["time"]).set_index("time")
        rc[s] = np.log(d["close"] / d["close"].shift(1))
        # worst floating move of a long opened at this session's open
        worst[s] = d["low"] / d["open"] - 1.0
    r = pd.concat(rc, axis=1).mean(axis=1)
    w = pd.concat(worst, axis=1).mean(axis=1)      # conservative: all bottom together
    return pd.DataFrame({"r": r, "worst_d1": w}).dropna()


def intraday_worst_m15() -> pd.Series:
    """EXACT worst floating excursion of the equal-weight basket, from M15.

    The basket's intraday minimum is NOT the average of each instrument's minimum -
    they do not bottom at the same moment. This rebuilds the portfolio's own path
    from the session open on a common 15-minute grid and takes its minimum.
    """
    cum = {}
    for s in CHEAP4:
        d = pd.read_csv(M15 / f"{s}_M15.csv", parse_dates=["time"]).set_index("time")
        d = d.sort_index()
        day = d.index.normalize()
        lr = np.log(d["close"]).groupby(day).diff().fillna(
            np.log(d["close"] / d["open"]))
        cum[s] = lr.groupby(day).cumsum()
    C = pd.concat(cum, axis=1).dropna()
    port = C.mean(axis=1)
    return (np.exp(port.groupby(port.index.normalize()).min()) - 1.0).rename("worst_m15")


def vol_state_causal(r: pd.Series, train_mask: np.ndarray) -> pd.Series:
    """20d realised-vol state with cutoffs from TRAIN only - no lookahead."""
    rv = r.rolling(20).std()
    q = np.quantile(rv[train_mask].dropna(), [1 / 3, 2 / 3])
    st = pd.Series(np.digitize(rv, q), index=r.index, name="v")
    return st.where(rv.notna())


# ------------------------------------------------------------------------- the walker
def walk(dates, r, worst, st, policy, levs, horizon, target,
         intraday: bool) -> dict:
    """One realised challenge attempt from a given start. Returns the equity path."""
    eq, k, path, lev_path = 1.0, 0, [1.0], []
    floor, tgt = 1.0 - TOTAL_LOSS, 1.0 + target
    status = "timeout"
    emax = int(round((EQ_HI - EQ_LO) / EQ_STEP))
    for t in range(min(horizon, len(dates))):
        left = horizon - t
        ei = int(np.clip(round((eq - EQ_LO) / EQ_STEP), 0, emax))
        L = (levs[policy[left - 1, ei, min(k, MIN_PROFIT_DAYS), int(st[t])]]
             if policy is not None else levs[0])
        lev_path.append(L)
        # the floating test comes FIRST: a limit breach happens before the close
        if intraday and L * worst[t] <= -DAILY_LOSS:
            status = "breach_daily_intraday"
            path.append(eq * (1.0 - DAILY_LOSS))
            break
        g = L * (np.exp(r[t]) - 1.0)
        sod, eq = eq, eq * (1.0 + L * (np.exp(r[t]) - 1.0))
        if g <= -DAILY_LOSS:
            status = "breach_daily_close"
            path.append(eq)
            break
        if eq <= floor:
            status = "breach_total"
            path.append(eq)
            break
        if eq - sod >= PROFIT_DAY:
            k += 1
        path.append(eq)
        if eq >= tgt and k >= MIN_PROFIT_DAYS:
            status = "PASS"
            break
    return {"status": status, "path": np.array(path), "profit_days": k,
            "mean_leverage": float(np.mean(lev_path)) if lev_path else 0.0,
            "final": float(path[-1])}


def rolling_starts(df, st, policy, levs, horizon, target, intraday) -> pd.DataFrame:
    rows = []
    r, w = df["r"].to_numpy(), df["worst"].to_numpy()
    v = st.to_numpy()
    for i in range(len(df) - horizon):
        res = walk(df.index[i:], r[i:], w[i:], v[i:], policy, levs, horizon,
                   target, intraday)
        rows.append({"start": df.index[i], "status": res["status"],
                     "final": res["final"], "profit_days": res["profit_days"],
                     "mean_leverage": round(res["mean_leverage"], 2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- figures
def style(ax, title, sub, ylab):
    ax.set_facecolor("#fcfcfb")
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.set_title(title, color=INK, fontsize=13, fontweight="600", loc="left", pad=16)
    ax.set_ylabel(ylab, color=INK2, fontsize=9)
    if sub:
        ax.text(0.0, 1.015, sub, transform=ax.transAxes, color=INK2, fontsize=9.5)


def barriers(ax, target):
    ax.axhline(1 + target, color=C_BAD, lw=1.4, ls=(0, (5, 3)), zorder=2)
    ax.axhline(1 - TOTAL_LOSS, color=C_BAD, lw=1.4, ls=(0, (5, 3)), zorder=2)
    # labels sit at the LEFT so they never collide with end-of-series direct labels
    ax.text(0.006, 1 + target, f"target +{target:.0%}",
            transform=ax.get_yaxis_transform(), color=C_BAD, fontsize=8.5,
            va="bottom", ha="left")
    ax.text(0.006, 1 - TOTAL_LOSS, f"bust -{TOTAL_LOSS:.0%}",
            transform=ax.get_yaxis_transform(), color=C_BAD, fontsize=8.5,
            va="top", ha="left")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npaths", type=int, default=20000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261105)

    b = basket()
    w15 = intraday_worst_m15()
    b["worst_m15"] = w15.reindex(b.index)
    tr_mask = np.asarray(b.index < SPLIT)
    st = vol_state_causal(b["r"], tr_mask)
    b = b.join(st).dropna(subset=["v"])
    b["v"] = b["v"].astype(int)
    tr_mask = np.asarray(b.index < SPLIT)

    # ---- fit the policy on TRAIN only
    r_tr, s_tr = b.loc[tr_mask, "r"].to_numpy(), b.loc[tr_mask, "v"].to_numpy()
    Ptr = np.zeros((N_VOL, N_VOL))
    for a, c in zip(s_tr[:-1], s_tr[1:]):
        Ptr[a, c] += 1
    Ptr = np.where(Ptr.sum(1, keepdims=True) > 0, Ptr, 1.0)
    Ptr /= Ptr.sum(axis=1, keepdims=True)
    atoms, probs = conditional_support(r_tr, s_tr, N_VOL, N_QUANT)
    _, policy = solve(atoms, probs, Ptr, HORIZON, TARGET, LEVERAGES)

    # best constant leverage, also chosen on train only
    i0 = int(round((1.0 - EQ_LO) / EQ_STEP))
    statio = np.linalg.matrix_power(Ptr, 200)[0]
    scores = {}
    for L in LEVERAGES:
        Vc, _ = solve(atoms, probs, Ptr, HORIZON, TARGET, np.array([L]))
        scores[float(L)] = float((Vc[i0, 0, :] * statio).sum())
    bestL = max(scores, key=scores.get)
    print(f"best constant leverage chosen on TRAIN: {bestL}x  (in-sample P={scores[bestL]:.3f})")

    summary = {"best_constant_leverage_train": bestL}

    # =================================================== 1. rolling realised attempts
    tables = {}
    for wcol, tag in (("worst_d1", "D1_conservative"), ("worst_m15", "M15_exact")):
        d = b.dropna(subset=[wcol]).copy()
        d["worst"] = d[wcol]
        for icheck in (False, True):
            name = f"{tag}_{'intraday' if icheck else 'closeonly'}"
            pol = rolling_starts(d, d["v"], policy, LEVERAGES, HORIZON, TARGET, icheck)
            con = rolling_starts(d, d["v"], None, np.array([bestL]), HORIZON,
                                 TARGET, icheck)
            one = rolling_starts(d, d["v"], None, np.array([1.0]), HORIZON,
                                 TARGET, icheck)
            tables[name] = {"policy": pol, "const": con, "onex": one,
                            "n": len(pol), "span": (str(d.index[0].date()),
                                                    str(d.index[-1].date()))}
            summary[name] = {k: {"n": len(v),
                                 "p_pass": round(float((v.status == "PASS").mean()), 4),
                                 "p_breach": round(float(v.status.str.startswith(
                                     "breach").mean()), 4),
                                 "mean_lev": round(float(v.mean_leverage.mean()), 2)}
                             for k, v in (("policy", pol), ("const", con),
                                          ("1x", one))}
            print(f"[{name}] policy pass {summary[name]['policy']['p_pass']:.3f} | "
                  f"const@{bestL}x {summary[name]['const']['p_pass']:.3f} | "
                  f"1x {summary[name]['1x']['p_pass']:.3f}  (n={len(pol)} starts)")
    for k, v in tables.items():
        v["policy"].to_csv(OUT / f"rolling_{k}_policy.csv", index=False)

    # ====================================================== 2. FIGURE: realised curves
    # a single long walk through the TEST period, no deadline, to show the shape
    d = b.dropna(subset=["worst_m15"]).copy()
    d["worst"] = d["worst_m15"]
    te = d[d.index >= SPLIT]
    long_h = len(te) - 1
    _, pol_long = solve(atoms, probs, Ptr, long_h, TARGET, LEVERAGES)
    runs = {}
    for nm, (p, lv) in (("policy", (pol_long, LEVERAGES)),
                        ("const", (None, np.array([bestL]))),
                        ("onex", (None, np.array([1.0])))):
        runs[nm] = walk(te.index, te["r"].to_numpy(), te["worst"].to_numpy(),
                        te["v"].to_numpy(), p, lv, long_h, TARGET, True)

    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=170)
    fig.patch.set_facecolor("#fcfcfb")
    longest = max(len(runs[n]["path"]) for n in runs)
    for nm, col, lab, dy in (("policy", C_POLICY, "Controlled Beta Harvest", 0),
                             ("const", C_CONST, f"constant {bestL:g}x", 0),
                             ("onex", C_1X, "unlevered 1x", -13)):
        p, stt = runs[nm]["path"], runs[nm]["status"]
        ax.plot(te.index[:len(p)], p, color=col, lw=2.0, zorder=4,
                solid_capstyle="round")
        ax.scatter([te.index[len(p) - 1]], [p[-1]], s=34, color=col, zorder=5,
                   edgecolor="#fcfcfb", linewidth=2)
        mark = "PASS" if stt == "PASS" else stt
        ax.annotate(f"{lab} · {p[-1]:.3f} · {mark} day {len(p)-1}",
                    (te.index[len(p) - 1], p[-1]), xytext=(9, dy),
                    textcoords="offset points", color=col, fontsize=9,
                    fontweight="600", va="center")
    barriers(ax, TARGET)
    style(ax, "Realised equity, test period, frozen train-fitted policy",
          f"no refitting after {SPLIT.date()}  ·  intraday floating-loss limit enforced  ·  "
          f"equal-weight DOW30/DAX40/NAS100/SP500", "equity (× initial)")
    span = te.index[longest - 1] - te.index[0]
    ax.set_xlim(te.index[0], te.index[longest - 1] + span * 0.62)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_realised_test_equity.png", facecolor="#fcfcfb")
    plt.close(fig)

    # =================================================== 3. FIGURE: all rolling starts
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=170, sharey=True)
    fig.patch.set_facecolor("#fcfcfb")
    d2 = b.dropna(subset=["worst_m15"]).copy()
    d2["worst"] = d2["worst_m15"]
    for ax, (pol_, lv_, ttl) in zip(axes, (
            (policy, LEVERAGES, "Controlled Beta Harvest (dynamic policy)"),
            (None, np.array([bestL]), f"constant {bestL:g}x leverage"))):
        col = C_POLICY if pol_ is not None else C_CONST
        npass = nb = 0
        r_, w_, v_ = (d2["r"].to_numpy(), d2["worst"].to_numpy(), d2["v"].to_numpy())
        for i in range(0, len(d2) - HORIZON, 2):
            res = walk(d2.index[i:], r_[i:], w_[i:], v_[i:], pol_, lv_, HORIZON,
                       TARGET, True)
            p = res["path"]
            ok = res["status"] == "PASS"
            npass += ok
            nb += res["status"].startswith("breach")
            # pass = the series hue, fail = neutral ink. Red stays reserved for
            # the barriers, so a failing path never competes with the limit lines.
            ax.plot(np.arange(len(p)), p, lw=0.55,
                    alpha=0.30 if ok else 0.16,
                    color=col if ok else MUTED, zorder=3 if ok else 2)
        n = len(range(0, len(d2) - HORIZON, 2))
        ax.axhline(1 + TARGET, color=C_BAD, lw=1.4, ls=(0, (5, 3)), zorder=5)
        ax.axhline(1 - TOTAL_LOSS, color=C_BAD, lw=1.4, ls=(0, (5, 3)), zorder=5)
        style(ax, ttl, f"{npass}/{n} passed  ·  {nb}/{n} breached", "")
        ax.set_xlabel("trading day of the attempt", color=INK2, fontsize=9)
    axes[0].set_ylabel("equity (× initial)", color=INK2, fontsize=9)
    fig.suptitle("Every 21-session attempt in the data, started two days apart",
                 color=INK, fontsize=14, fontweight="600", x=0.008, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "fig2_rolling_attempts.png", facecolor="#fcfcfb")
    plt.close(fig)

    # ========================================================= 4. FIGURE: bootstrap fan
    r_te = d2.loc[d2.index >= SPLIT, "r"].to_numpy()
    s_te = d2.loc[d2.index >= SPLIT, "v"].to_numpy()
    w_te = d2.loc[d2.index >= SPLIT, "worst"].to_numpy()
    nb_ = int(np.ceil(HORIZON / BLOCK))
    starts = rng.integers(0, r_te.size, size=(args.npaths, nb_))
    idx = ((starts[:, :, None] + np.arange(BLOCK)[None, None, :]) % r_te.size
           ).reshape(args.npaths, -1)[:, :HORIZON]
    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=170)
    fig.patch.set_facecolor("#fcfcfb")
    fan_rows = []
    for nm, pol_, lv_, col, lab, dy in (
            ("policy", policy, LEVERAGES, C_POLICY, "Controlled Beta Harvest", 9),
            ("const", None, np.array([bestL]), C_CONST, f"constant {bestL:g}x", -9),
            ("onex", None, np.array([1.0]), C_1X, "unlevered 1x", 0)):
        E = np.ones((args.npaths, HORIZON + 1))
        npass = 0
        for j in range(args.npaths):
            res = walk(np.arange(HORIZON), r_te[idx[j]], w_te[idx[j]],
                       s_te[idx[j]], pol_, lv_, HORIZON, TARGET, True)
            p = res["path"]
            E[j, :len(p)] = p
            E[j, len(p):] = p[-1]
            npass += res["status"] == "PASS"
        med = np.median(E, axis=0)
        lo, hi = np.percentile(E, 10, axis=0), np.percentile(E, 90, axis=0)
        ax.fill_between(np.arange(HORIZON + 1), lo, hi, color=col, alpha=0.13, lw=0,
                        zorder=2)
        ax.plot(np.arange(HORIZON + 1), med, color=col, lw=2.2, zorder=4,
                solid_capstyle="round")
        ax.annotate(f"{lab}  P(pass)={npass/args.npaths:.2f}",
                    (HORIZON, med[-1]), xytext=(8, dy), textcoords="offset points",
                    color=col, fontsize=9, fontweight="600", va="center")
        fan_rows.append({"stream": nm, "p_pass_bootstrap": round(npass / args.npaths, 4),
                         "median_final": round(float(med[-1]), 4),
                         "p10_final": round(float(lo[-1]), 4),
                         "p90_final": round(float(hi[-1]), 4)})
        summary[f"bootstrap_{nm}"] = fan_rows[-1]
    barriers(ax, TARGET)
    style(ax, "Bootstrapped 21-session attempt: median and 10-90% band",
          f"{args.npaths:,} block-bootstrap paths from test-period returns  ·  "
          "intraday floating-loss limit enforced", "equity (× initial)")
    ax.set_xlabel("trading day of the attempt", color=INK2, fontsize=9)
    ax.set_xlim(0, HORIZON + 4.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_bootstrap_fan.png", facecolor="#fcfcfb")
    plt.close(fig)
    pd.DataFrame(fan_rows).to_csv(OUT / "bootstrap_summary.csv", index=False)

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2, default=str))
    print(f"\nwrote {OUT}/  (fig1, fig2, fig3 + csv)")


if __name__ == "__main__":
    main()
