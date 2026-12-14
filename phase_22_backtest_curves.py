"""Phase 22 - full backtests and annotated equity curves for the Phase 21 policy
and for the Phase 20 ML-enhanced state.

TWO DIFFERENT QUESTIONS, TWO DIFFERENT CURVES - DO NOT CONFLATE THEM
--------------------------------------------------------------------
A challenge attempt lasts 21 sessions and then stops. That is not an equity curve,
and Sharpe / max drawdown are not defined on it. So this phase produces both views
and labels them, because each answers something the other cannot:

  TRADER MODE  - the leverage rule run continuously over the whole sample with no
                 barriers and no resets. This is the only mode in which Sharpe,
                 max drawdown, CAGR and Calmar mean anything, because it is the
                 strategy as an investment. It answers: "is the sizing rule any
                 good at making money?"
  CHALLENGE MODE - repeated 21-session attempts. Each attempt starts at 1.00; a
                 pass or a breach ends it and the next begins the following day.
                 It answers: "how often does it clear the barrier?" Here a breach
                 costs the entry fee, not the capital, so the two modes have
                 genuinely different economics and must not be averaged.

STATE SOURCES (--state)
-----------------------
  markov3 : the Phase 21 baseline. 3-state Markov chain on 20-day realised vol,
            quantile cutoffs from TRAIN only.
  ml      : the state is the tercile of a MODEL FORECAST of tomorrow's log range,
            produced walk-forward so every forecast is strictly out of sample.
            Architectures are imported from Phase 20 unchanged. If the forecast is
            better than the rolling standard deviation, the leverage state is
            sharper and P(pass) should rise. If it is not, this will show that too.

Everything downstream of the state is identical between the two, so any difference
in the curves is attributable to the state and to nothing else.

Usage:
    python phase_22_backtest_curves.py --state markov3
    python phase_22_backtest_curves.py --state ml --model LSTM
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

from phase_21_dp_with_trade_cap import (
    CHEAP4, DAILY_LOSS, EQ_HI, EQ_LO, EQ_STEP, HORIZON, LEVERAGES, MIN_PD,
    N_ATOMS, N_VOL, PROFIT_DAY, SPLIT, TARGET, TOTAL_LOSS, TRADE_LOSS,
    atoms_per_state, day_records, solve,
)

OUT = Path("output/phase22_backtests")
SEED = 20261105

# dataviz reference palette, light mode, categorical slots 1-3 (documented
# all-pairs-passing subset). Red is reserved for barriers and breaches.
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
C_BAD = "#e34948"


# ============================================================ ML state (walk-forward)
def ml_vol_state(df: pd.DataFrame, train_mask: np.ndarray, model_name: str,
                 epochs: int = 40, seq: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Causal tercile state from a walk-forward forecast of tomorrow's log range.

    Trained on the pooled 8-instrument panel (Phase 20) for sample size, then the
    basket's own forecast is formed. Every prediction uses only data strictly
    before the day it scores.
    """
    import torch
    from phase_20_ml_forecasting import DEEP, FEATS, build_panel, train_deep
    torch.set_num_threads(2)

    p = build_panel()
    p = p[p["sym"].isin(CHEAP4)].copy()
    seqs, ys, dts, syms = [], [], [], []
    for s in CHEAP4:
        g = p[p["sym"] == s].dropna(subset=FEATS + ["y_vol"]).reset_index(drop=True)
        F, Y = g[FEATS].to_numpy(np.float32), g["y_vol"].to_numpy(np.float32)
        for i in range(seq, len(g)):
            seqs.append(F[i - seq:i]); ys.append(Y[i - 1])
            dts.append(g["time"].iloc[i - 1]); syms.append(s)
    X, y = np.stack(seqs), np.array(ys, np.float32)
    dts = pd.to_datetime(pd.Series(dts))
    syms = np.array(syms)

    # expanding walk-forward: refit every ~6 months, predict the block ahead
    pred = np.full(len(y), np.nan, np.float32)
    uniq = np.sort(dts.unique())
    first = int(len(uniq) * 0.45)
    steps = list(range(first, len(uniq), 126)) + [len(uniq)]
    for a, b in zip(steps[:-1], steps[1:]):
        m_tr = (dts <= uniq[a - 1]).to_numpy()
        m_te = ((dts > uniq[a - 1]) & (dts <= uniq[min(b, len(uniq)) - 1])).to_numpy()
        if m_te.sum() == 0:
            continue
        itr = np.where(m_tr)[0]
        cut = int(len(itr) * 0.85)
        tr, va, te = itr[:cut], itr[cut:], np.where(m_te)[0]
        mu = X[tr].reshape(-1, X.shape[2]).mean(0)
        sd = X[tr].reshape(-1, X.shape[2]).std(0) + 1e-8
        Xn = (X - mu) / sd
        ym, ys_ = y[tr].mean(), y[tr].std() + 1e-9
        o = train_deep(model_name, Xn[tr], (y[tr] - ym) / ys_, Xn[va],
                       (y[va] - ym) / ys_, Xn[te], epochs)
        pred[te] = o * ys_ + ym
        print(f"   ml fold {str(uniq[a-1])[:10]} -> {str(uniq[min(b,len(uniq))-1])[:10]}"
              f"  n_te={len(te)}", flush=True)

    f = pd.DataFrame({"time": dts.to_numpy(), "sym": syms, "pred": pred}).dropna()
    bask = f.groupby("time")["pred"].mean()                  # basket-level forecast
    bask = bask.reindex(df.index)
    # terciles from TRAIN only
    tr_vals = bask[train_mask].dropna()
    q = np.quantile(tr_vals, [1 / 3, 2 / 3])
    st = np.digitize(bask.to_numpy(), q)
    st = np.where(np.isnan(bask.to_numpy()), 1, st)          # neutral before coverage
    P = np.zeros((N_VOL, N_VOL))
    t = st[train_mask]
    for a, bb in zip(t[:-1], t[1:]):
        P[a, bb] += 1
    P = np.where(P.sum(1, keepdims=True) > 0, P, 1.0)
    return st.astype(int), P / P.sum(axis=1, keepdims=True)


# ===================================================================== backtest modes
def trader_mode(df, st, pol, levs) -> pd.DataFrame:
    """Continuous: the leverage rule run with no barriers, no resets.

    Leverage still needs a (days-left, profit-days) context, so a rolling 21-day
    clock is used; equity enters the lookup as the running equity CAPPED into the
    grid. No attempt is ever terminated - this is the investment view.
    """
    r, wb = df["r"].to_numpy(), df["worst_basket"].to_numpy()
    eq, k, eq_block = 1.0, 0, 1.0
    emax = int(round((EQ_HI - EQ_LO) / EQ_STEP))
    rows = []
    for t in range(len(df)):
        left = HORIZON - (t % HORIZON)
        if t % HORIZON == 0:
            k, eq_block = 0, eq            # new block: reset the clock and the base
        # the policy's equity state is progress WITHIN the current block, which is
        # what it was solved for. Using raw compounded equity would be meaningless
        # once it leaves the [0.90, 1.08] grid.
        rel = float(np.clip(eq / eq_block, EQ_LO, EQ_HI))
        ei = int(np.clip(round((rel - EQ_LO) / EQ_STEP), 0, emax))
        L = (levs[pol[left - 1, ei, min(k, MIN_PD), int(st[t])]]
             if pol is not None else levs[0])
        # The 5% floating stop is a broker action, not a scoring convention: if the
        # intraday low breaches it the position is CLOSED at -5% and the day is
        # over. You do NOT get the close's recovery. Taking max(g, -5%) instead
        # would keep the upside of days you were stopped out of - a free option
        # built from intraday information, and the reason the first run of this
        # file reported an impossible Sharpe of 2.01 on levered long-only beta.
        if L * wb[t] <= -DAILY_LOSS:
            g = -DAILY_LOSS
        else:
            g = L * (np.exp(r[t]) - 1.0)
        if g >= PROFIT_DAY:
            k += 1
        eq *= (1.0 + g)
        rows.append({"time": df.index[t], "lev": L, "ret": g, "equity": eq})
    return pd.DataFrame(rows).set_index("time")


def challenge_mode(df, st, pol, levs) -> dict:
    r, wb, ws = (df["r"].to_numpy(), df["worst_basket"].to_numpy(),
                 df["worst_single"].to_numpy())
    emax = int(round((EQ_HI - EQ_LO) / EQ_STEP))
    out, i = [], 0
    while i + HORIZON < len(df):
        eq, k, used = 1.0, 0, 0
        status = "timeout"
        for t in range(HORIZON):
            j = i + t
            ei = int(np.clip(round((eq - EQ_LO) / EQ_STEP), 0, emax))
            L = (levs[pol[HORIZON - t - 1, ei, min(k, MIN_PD), int(st[j])]]
                 if pol is not None else levs[0])
            used += 1
            if L * wb[j] <= -DAILY_LOSS:
                status, eq = "breach_daily", eq * (1 - DAILY_LOSS); break
            if (L / len(CHEAP4)) * ws[j] <= -TRADE_LOSS:
                status = "breach_trade"; break
            g = L * (np.exp(r[j]) - 1.0)
            sod, eq = eq, eq * (1.0 + g)
            if g <= -DAILY_LOSS:
                status = "breach_daily"; break
            if eq <= 1 - TOTAL_LOSS:
                status = "breach_total"; break
            if eq - sod >= PROFIT_DAY:
                k += 1
            if eq >= 1 + TARGET and k >= MIN_PD:
                status = "PASS"; break
        out.append({"start": df.index[i], "status": status, "final": eq,
                    "days": used})
        i += used
    a = pd.DataFrame(out)
    return {"attempts": a,
            "n": len(a),
            "p_pass": float((a.status == "PASS").mean()),
            "p_breach": float(a.status.str.startswith("breach").mean()),
            "mean_days": float(a.days.mean())}


def stats(bt: pd.DataFrame) -> dict:
    r = bt["ret"].to_numpy()
    eq = bt["equity"].to_numpy()
    n = r.size
    yrs = n / 252.0
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    neg = r[r < 0]
    return {
        "Total return": f"{eq[-1] - 1:+.1%}",
        "CAGR": f"{eq[-1] ** (1 / yrs) - 1:+.2%}",
        "Ann. volatility": f"{r.std(ddof=1) * np.sqrt(252):.2%}",
        "Sharpe (ann)": f"{r.mean() / r.std(ddof=1) * np.sqrt(252):.2f}",
        "Sortino (ann)": f"{r.mean() / (neg.std(ddof=1) + 1e-12) * np.sqrt(252):.2f}",
        "Max drawdown": f"{dd.min():.2%}",
        "Calmar": f"{(eq[-1] ** (1 / yrs) - 1) / abs(dd.min()):.2f}",
        "Worst day": f"{r.min():.2%}",
        "Best day": f"{r.max():.2%}",
        "Days hitting -5% limit": f"{int((r <= -DAILY_LOSS + 1e-9).sum())} "
                                  f"({(r <= -DAILY_LOSS + 1e-9).mean():.1%})",
        "Daily DD > 3%": f"{int((r <= -0.03).sum())} ({(r <= -0.03).mean():.1%})",
        "Hit rate": f"{(r > 0).mean():.1%}",
        "Skew / Kurtosis": f"{pd.Series(r).skew():.2f} / {pd.Series(r).kurt():.1f}",
        "Mean leverage": f"{bt['lev'].mean():.2f}x",
        "Max leverage": f"{bt['lev'].max():.2f}x",
        "Time in market": f"{(bt['lev'] > 0).mean():.1%}",
    }


# ============================================================================ figure
def figure(tag, bts: dict, chals: dict, path: Path, subtitle: str):
    fig = plt.figure(figsize=(15.2, 8.6), dpi=165)
    fig.patch.set_facecolor(SURF)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[2.42, 1.0],
                  height_ratios=[2.5, 1.0], hspace=0.30, wspace=0.055)

    ax = fig.add_subplot(gs[0, 0])
    cols = {"policy": C1, "const3x": C2, "onex": C3}
    labs = {"policy": "Dynamic policy (CBH)", "const3x": "constant 3x",
            "onex": "unlevered 1x"}
    for k, bt in bts.items():
        ax.plot(bt.index, bt["equity"], color=cols[k], lw=2.0, zorder=4,
                solid_capstyle="round")
        ax.annotate(f"{labs[k]}  {bt['equity'].iloc[-1]:.2f}x",
                    (bt.index[-1], bt["equity"].iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", color=cols[k], fontsize=9.5,
                    fontweight="600", va="center")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 4, 8])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    _ax(ax, "Trader mode — leverage rule run continuously, no barriers, no resets",
        "equity (× initial, log scale)")
    span = bts["policy"].index[-1] - bts["policy"].index[0]
    ax.set_xlim(bts["policy"].index[0], bts["policy"].index[-1] + span * 0.34)

    axd = fig.add_subplot(gs[1, 0], sharex=ax)
    for k, bt in bts.items():
        eq = bt["equity"].to_numpy()
        dd = eq / np.maximum.accumulate(eq) - 1.0
        axd.fill_between(bt.index, dd * 100, 0, color=cols[k], alpha=0.22, lw=0)
        axd.plot(bt.index, dd * 100, color=cols[k], lw=1.2)
    axd.axhline(-10, color=C_BAD, lw=1.3, ls=(0, (5, 3)))
    axd.text(0.004, -10, "challenge bust −10%", transform=axd.get_yaxis_transform(),
             color=C_BAD, fontsize=8.5, va="top")
    _ax(axd, "Underwater (drawdown from running peak)", "%")

    axs = fig.add_subplot(gs[:, 1]); axs.axis("off")
    s = stats(bts["policy"])
    c = chals["policy"]
    y = 0.995
    axs.text(0, y, "DYNAMIC POLICY — TRADER MODE", color=INK, fontsize=10.5,
             fontweight="700", va="top"); y -= 0.044
    for k, v in s.items():
        axs.text(0.0, y, k, color=INK2, fontsize=9.3, va="top")
        axs.text(1.0, y, v, color=INK, fontsize=9.3, va="top", ha="right",
                 fontweight="600")
        y -= 0.0335
    y -= 0.022
    axs.text(0, y, "CHALLENGE MODE — 21-session attempts", color=INK, fontsize=10.5,
             fontweight="700", va="top"); y -= 0.044
    ch = {"Attempts simulated": f"{c['n']}",
          "P(pass)": f"{c['p_pass']:.1%}",
          "P(breach)": f"{c['p_breach']:.1%}",
          "Mean days per attempt": f"{c['mean_days']:.1f}",
          "— constant 3x P(pass)": f"{chals['const3x']['p_pass']:.1%}",
          "— unlevered 1x P(pass)": f"{chals['onex']['p_pass']:.1%}"}
    for k, v in ch.items():
        axs.text(0.0, y, k, color=INK2, fontsize=9.3, va="top")
        axs.text(1.0, y, v, color=INK, fontsize=9.3, va="top", ha="right",
                 fontweight="600")
        y -= 0.0335
    y -= 0.022
    axs.text(0, y, "BENCHMARK SHARPE", color=INK, fontsize=10.5,
             fontweight="700", va="top"); y -= 0.044
    for k in ("const3x", "onex"):
        ss = stats(bts[k])
        axs.text(0.0, y, labs[k], color=INK2, fontsize=9.3, va="top")
        axs.text(1.0, y, f"{ss['Sharpe (ann)']}  |  MDD {ss['Max drawdown']}",
                 color=INK, fontsize=9.3, va="top", ha="right", fontweight="600")
        y -= 0.0335

    fig.suptitle(tag, color=INK, fontsize=15, fontweight="700", x=0.008, ha="left",
                 y=0.985)
    fig.text(0.008, 0.950, subtitle, color=INK2, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def _ax(ax, title, ylab):
    ax.set_facecolor(SURF)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.set_title(title, color=INK, fontsize=11, fontweight="600", loc="left", pad=9)
    ax.set_ylabel(ylab, color=INK2, fontsize=9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", choices=["markov3", "ml"], default="markov3")
    ap.add_argument("--model", default="LSTM")
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = day_records()
    tm = np.asarray(df.index < SPLIT)
    if args.state == "markov3":
        from phase_21_dp_with_trade_cap import vol_states
        st, P = vol_states(df, tm)
        tag = "Phase 21 — Controlled Beta Harvest, all four constraints"
        sub = ("state = 3-state Markov chain on 20d realised vol  ·  "
               "intraday floating 5% limit + 3% per-trade cap + 10% floor")
        name = "fig_phase21_markov3"
    else:
        st, P = ml_vol_state(df, tm, args.model, args.epochs)
        tag = f"Phase 20/22 — CBH with {args.model} volatility state"
        sub = (f"state = tercile of a walk-forward {args.model} forecast of "
               "tomorrow's log range  ·  same constraints, same DP")
        name = f"fig_phase22_ml_{args.model}"

    A = atoms_per_state(df, st, tm, N_VOL, N_ATOMS, rng)
    _, pol = solve(A, P, HORIZON, TARGET, LEVERAGES, True, True)
    print("opening leverage by state:",
          [float(LEVERAGES[pol[HORIZON - 1,
                                int(round((1.0 - EQ_LO) / EQ_STEP)), 0, v]])
           for v in range(N_VOL)])

    bts = {"policy": trader_mode(df, st, pol, LEVERAGES),
           "const3x": trader_mode(df, st, None, np.array([3.0])),
           "onex": trader_mode(df, st, None, np.array([1.0]))}
    chals = {"policy": challenge_mode(df, st, pol, LEVERAGES),
             "const3x": challenge_mode(df, st, None, np.array([3.0])),
             "onex": challenge_mode(df, st, None, np.array([1.0]))}

    figure(tag, bts, chals, OUT / f"{name}.png", sub)
    for k, bt in bts.items():
        bt.to_csv(OUT / f"{name}_{k}_equity.csv")
    res = {k: {"trader": stats(v),
               "challenge": {kk: vv for kk, vv in chals[k].items()
                             if kk != "attempts"}} for k, v in bts.items()}
    (OUT / f"{name}_stats.json").write_text(json.dumps(res, indent=2))
    print("\n=== TRADER MODE, dynamic policy ===")
    for k, v in res["policy"]["trader"].items():
        print(f"  {k:26s} {v}")
    print("\n=== CHALLENGE MODE ===")
    for k in bts:
        print(f"  {k:9s} P(pass)={chals[k]['p_pass']:.3f}  "
              f"P(breach)={chals[k]['p_breach']:.3f}  n={chals[k]['n']}")
    print(f"\nwrote {OUT}/{name}.png")


if __name__ == "__main__":
    main()
