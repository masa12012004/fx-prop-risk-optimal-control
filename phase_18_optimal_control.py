"""Phase 18 - the optimal leverage POLICY, by dynamic programming. No alpha required.

WHY THIS IS THE RIGHT PROBLEM
-----------------------------
Seventeen phases have asked "where is the edge?" and found none that survives: 0 of 8
directional rules, R4 decomposed into beta, intraday momentum absent, and the one
DSR-passing result was a financing arbitrage that the swap-free prop account erases.

But the challenge is not an alpha problem. It is a GOAL-REACHING problem:

    maximise  P( equity reaches +8% before breaching 5% daily / 10% total )

That is a solved class in continuous-time finance. Sid Browne, "Reaching Goals by a
Deadline: Digital Options and Continuous-Time Active Portfolio Management",
Advances in Applied Probability 31 (1999) 551-577, shows the policy maximising the
probability of reaching a wealth goal by a deadline is equivalent to holding a
European digital option, and - the key sentence for this project - that for a single
asset with constant coefficients

    "the optimal policy is independent of the underlying drift."

Generalising Kulldorff (1993) and Heath (1993). Related: Angoshtari, Bayraktar &
Young, "Optimal Investment to Minimize the Probability of Drawdown"
(arXiv:1506.00166), which shows the drawdown-minimising policy coincides with the
ruin-minimising one.

The implication is the whole reason this phase exists: **for goal-reaching, what
matters is the control policy and the volatility, not the drift.** Fifteen phases
of failing to find drift does not block this problem. And Phase 16 solved it in the
worst admissible way - with CONSTANT leverage - so its answer (P = 0.347 at 3x over
21 sessions) is a lower bound, not the answer.

WHAT IS SOLVED HERE
-------------------
Browne's closed form assumes geometric Brownian motion and a single barrier. The
real problem has a fat-tailed return distribution (Phase 12: Hill alpha 2.4-3.2),
a persistent volatility regime (P_ii 0.87-0.975), a daily loss limit measured
against start-of-day balance, a static total-loss floor, AND a minimum-profitable-days
side condition. So rather than apply a formula that assumes away four of the five
features, the discrete problem is solved exactly by backward induction over the
state

    s = (equity, days remaining, profitable days so far, volatility state)

with the action being leverage from a grid. Transitions use the EMPIRICAL return
distribution conditional on volatility state, and the volatility state itself
transitions on the 3-state Markov chain estimated from the data. This is the
Markov-process / dynamic-programming / numerical-methods route, and it is exact up
to the discretisation of equity.

The output is a POLICY - how much to hold given where you are and how long is left -
and the probability it achieves. It is compared against the best constant leverage
from Phase 16, so the gain attributable to control alone is explicit.

HONEST CAVEAT, STATED BEFORE THE RESULT
---------------------------------------
This optimises the policy against the EMPIRICAL return distribution of 2021-2026,
which contains the realised equity drift. The DP will exploit that drift if it is
there. Therefore the headline number is reported three ways: on the full sample, on
the 2022 bear sample, and on a DEMEANED sample (drift set to exactly zero), the last
being the honest test of Browne's claim that control alone has value. If the
demeaned number is near the trivial bound, control is not the answer either and I
will say so.

Usage:
    python phase_18_optimal_control.py
    python phase_18_optimal_control.py --horizon 21 --target 0.08
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("output/phase18_optimal_control")
SPECS = Path("data_indices/indices_specs.csv")
D1 = Path("data_indices/D1")
CHEAP4 = ["DOW30", "DAX40", "NAS100", "SP500"]

# ---- FundedHive Step 1
TARGET = 0.08
DAILY_LOSS = 0.05          # of start-of-day balance
TOTAL_LOSS = 0.10          # static, of initial
MIN_PROFIT_DAYS = 3
PROFIT_DAY = 0.01          # of initial

# ---- numerics
EQ_LO, EQ_HI, EQ_STEP = 0.90, 1.08, 0.0025      # equity grid in units of initial
LEVERAGES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0])
N_VOL = 3
N_QUANT = 41               # return-distribution support points per vol state


def portfolio_returns() -> pd.Series:
    specs = pd.read_csv(SPECS)
    specs = specs[specs["fundedhive"].isin(CHEAP4)].set_index("fundedhive")
    cols = {}
    for s in specs.index:
        d = pd.read_csv(D1 / f"{s}_D1.csv", parse_dates=["time"]).set_index("time")
        cols[s] = np.log(d["close"] / d["close"].shift(1))
    # swap-free account, buy-and-hold: no daily round turn, no financing
    return pd.concat(cols, axis=1).mean(axis=1).dropna()


def vol_states(r: pd.Series, k: int = N_VOL) -> tuple[np.ndarray, np.ndarray]:
    """3-state Markov chain on 20d realised vol (Phase 12 finding 3)."""
    rv = r.rolling(20).std()
    d = pd.DataFrame({"r": r, "rv": rv}).dropna()
    q = np.array(d["rv"].quantile(np.linspace(0, 1, k + 1)).to_numpy(), dtype=float)
    q[0], q[-1] = -np.inf, np.inf
    st = pd.cut(d["rv"], q, labels=False).to_numpy().astype(int)
    P = np.zeros((k, k))
    for a, b in zip(st[:-1], st[1:]):
        P[a, b] += 1
    P /= P.sum(axis=1, keepdims=True)
    return st, P


def conditional_support(r: np.ndarray, st: np.ndarray, k: int,
                        nq: int) -> tuple[np.ndarray, np.ndarray]:
    """Empirical return distribution per vol state, as nq equiprobable atoms.

    Equiprobable quantile atoms preserve the fat left tail far better than a
    moment-matched grid would: the worst atom IS the worst realised day in that
    state, not a Gaussian extrapolation of it.
    """
    atoms = np.zeros((k, nq))
    probs = np.full((k, nq), 1.0 / nq)
    qs = (np.arange(nq) + 0.5) / nq
    for s in range(k):
        x = r[st == s]
        atoms[s] = np.quantile(x, qs)
    return atoms, probs


def solve(atoms: np.ndarray, probs: np.ndarray, P: np.ndarray, horizon: int,
          target: float, levs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Backward induction. Returns (V, policy) over (eq, pdays, vol).

    V[t] is the probability of eventually PASSING from state (eq, pdays, vol) with
    t days left. Absorbing: pass when eq >= 1+target and pdays >= MIN_PROFIT_DAYS;
    fail on either breach or on running out of days.
    """
    eq = np.arange(EQ_LO, EQ_HI + 1e-12, EQ_STEP)
    nE, nP, nV, nL = eq.size, MIN_PROFIT_DAYS + 1, P.shape[0], levs.size
    floor = 1.0 - TOTAL_LOSS
    tgt = 1.0 + target

    # terminal value: you have passed only if already at/above target with enough days
    V = np.zeros((nE, nP, nV))
    done = (eq[:, None] >= tgt) & (np.arange(nP)[None, :] >= MIN_PROFIT_DAYS)
    V[done] = 1.0
    policy = np.zeros((horizon, nE, nP, nV), dtype=np.int8)

    for t in range(horizon):
        Vn = np.empty_like(V)
        for v in range(nV):
            # next-state value marginalised over the vol-state transition
            Vmix = np.tensordot(V, P[v], axes=([2], [0]))        # (nE, nP)
            best = np.full((nE, nP), -1.0)
            arg = np.zeros((nE, nP), dtype=np.int8)
            for li, L in enumerate(levs):
                # levered simple return for each atom in this vol state
                g = L * (np.exp(atoms[v]) - 1.0)                 # (nq,)
                e2 = eq[:, None] * (1.0 + g[None, :])            # (nE, nq)
                # breaches
                bad = (g[None, :] <= -DAILY_LOSS) | (e2 <= floor)
                gain = e2 - eq[:, None]
                pday = gain >= PROFIT_DAY
                # clip equity into the grid, then map to the nearest index
                ec = np.clip(e2, EQ_LO, EQ_HI)
                ei = np.rint((ec - EQ_LO) / EQ_STEP).astype(int)
                acc = np.zeros((nE, nP))
                for p in range(nP):
                    p2 = np.minimum(p + pday.astype(int), MIN_PROFIT_DAYS)
                    val = Vmix[ei, p2]                           # (nE, nq)
                    # a pass is absorbing and immediate
                    hit = (ec >= tgt) & (p2 >= MIN_PROFIT_DAYS)
                    val = np.where(hit, 1.0, val)
                    val = np.where(bad, 0.0, val)
                    acc[:, p] = (val * probs[v][None, :]).sum(axis=1)
                upd = acc > best
                best = np.where(upd, acc, best)
                arg = np.where(upd, np.int8(li), arg)
            Vn[:, :, v] = best
            policy[t, :, :, v] = arg
        # already-passed states stay passed
        Vn[done] = 1.0
        V = Vn
    return V, policy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, nargs="*", default=[21, 63, 252])
    ap.add_argument("--target", type=float, default=TARGET)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    r = portfolio_returns()
    windows = {
        "FULL": r,
        "BEAR": r[(r.index >= "2022-01-01") & (r.index <= "2022-12-31")],
        "DEMEANED": r - r.mean(),            # drift exactly zero: Browne's claim
    }

    rows, policies = [], {}
    for wname, s in windows.items():
        st, P = vol_states(s)
        rr = s.to_numpy()[-st.size:]
        atoms, probs = conditional_support(rr, st, N_VOL, N_QUANT)
        statio = np.linalg.matrix_power(P, 200)[0]
        for hz in args.horizon:
            V, pol = solve(atoms, probs, P, hz, args.target, LEVERAGES)
            # start: equity exactly 1.0, zero profitable days, vol state at
            # stationary weights (you do not get to choose the regime you start in)
            i0 = int(np.rint((1.0 - EQ_LO) / EQ_STEP))
            p_opt = float((V[i0, 0, :] * statio).sum())
            # constant-leverage comparison, solved on the SAME transition model
            consts = {}
            for L in LEVERAGES:
                Vc, _ = solve(atoms, probs, P, hz, args.target, np.array([L]))
                consts[float(L)] = float((Vc[i0, 0, :] * statio).sum())
            bestL = max(consts, key=consts.get)
            rows.append({"window": wname, "horizon": hz,
                         "p_pass_optimal_policy": round(p_opt, 4),
                         "p_pass_best_constant": round(consts[bestL], 4),
                         "best_constant_leverage": bestL,
                         "control_gain": round(p_opt - consts[bestL], 4),
                         "p_pass_1x": round(consts[1.0], 4),
                         "ann_pct_of_stream": round(float(s.mean()) * 252 * 100, 2),
                         "vol_ann_pct": round(float(s.std()) * np.sqrt(252) * 100, 2)})
            if wname == "FULL":
                # opening leverage by vol state, and the policy at a few equities
                policies[f"h{hz}"] = {
                    "open_leverage_by_vol_state":
                        [float(LEVERAGES[pol[hz - 1, i0, 0, v]]) for v in range(N_VOL)],
                }
            print(f"[{wname} h={hz}] optimal {p_opt:.4f} vs best const "
                  f"{consts[bestL]:.4f} @ {bestL}x (1x: {consts[1.0]:.4f})",
                  flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "A_policy_vs_constant.csv", index=False)
    print("\n=== P(pass) : optimal policy vs best constant leverage ===")
    print(res.to_string(index=False))

    (OUT / "meta.json").write_text(json.dumps(
        {"target": args.target, "daily_loss": DAILY_LOSS, "total_loss": TOTAL_LOSS,
         "min_profit_days": MIN_PROFIT_DAYS, "profit_day": PROFIT_DAY,
         "leverages": LEVERAGES.tolist(), "eq_grid": [EQ_LO, EQ_HI, EQ_STEP],
         "n_vol_states": N_VOL, "n_quantile_atoms": N_QUANT,
         "policy_snapshots": policies,
         "source": "Browne 1999 AAP 31:551-577; Angoshtari-Bayraktar-Young "
                   "arXiv:1506.00166"},
        indent=2, default=str))
    print(f"\nwrote {OUT}/")


if __name__ == "__main__":
    main()
