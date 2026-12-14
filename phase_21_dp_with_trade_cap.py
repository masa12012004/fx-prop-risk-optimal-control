"""Phase 21 - re-solve the policy with ALL FOUR FundedHive constraints enforced.

WHAT PHASES 18-19 GOT WRONG
---------------------------
The Phase 18 dynamic program modelled only two failure modes: the 5% daily limit
(against the CLOSE) and the 10% static floor. Phase 19 added the intraday floating
test but only as an EVALUATION filter - the policy itself still could not see it,
so it kept choosing leverage that was about to be rejected. And neither phase knew
the 3%-max-loss-per-trade rule existed at all, which Phase 19's post-hoc check
showed binds on 33% of days at 10x leverage and 4.5% at 4x.

A policy that cannot see a constraint cannot plan around it. All four now live
inside the Bellman recursion:

    1. daily loss  >= -5% of start-of-day balance, tested on the FLOATING intraday
       low of the basket, not the close
    2. per-trade loss >= -3% of the account, tested on the WORST SINGLE instrument,
       since each of the four carries L/4 of the account
    3. static floor at 90% of the initial balance
    4. at least 3 qualifying days of >= +1% of initial

A BETTER TRANSITION MODEL
-------------------------
Phase 18 drew 41 quantile atoms of the close-to-close return. That is a marginal
distribution, and the three quantities that matter here - the close return, the
basket's worst intraday excursion, and the worst single instrument's excursion -
are jointly dependent in ways no marginal can carry. A day that closes flat after
a -3% intraday round trip is invisible to a close-only atom and is exactly the day
that kills a challenge.

So the atom set is now whole HISTORICAL DAYS. Each atom is the observed triple

    (r_close, worst_basket_intraday, worst_single_instrument)

drawn from the days that actually occurred in that volatility state. The empirical
joint dependence is preserved exactly, by construction, with no copula assumed and
no tail extrapolated.

Usage:
    python phase_21_dp_with_trade_cap.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("output/phase21_capped_policy")
D1, M15 = Path("data_indices/D1"), Path("data_indices/M15")
CHEAP4 = ["DOW30", "DAX40", "NAS100", "SP500"]
SPLIT = pd.Timestamp("2025-05-06")

TARGET, HORIZON = 0.08, 21
DAILY_LOSS, TOTAL_LOSS = 0.05, 0.10
TRADE_LOSS = 0.03                      # max loss per trade, of the account
MIN_PD, PROFIT_DAY = 3, 0.01
EQ_LO, EQ_HI, EQ_STEP = 0.90, 1.08, 0.0025
LEVERAGES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0])
N_VOL, N_ATOMS = 3, 240
SEED = 20261105


# ------------------------------------------------------------------------ day records
def day_records() -> pd.DataFrame:
    """One row per date: close return, basket intraday low, worst single low."""
    rc, wsingle = {}, {}
    for s in CHEAP4:
        d = pd.read_csv(D1 / f"{s}_D1.csv", parse_dates=["time"]).set_index("time")
        d = d.sort_index()
        rc[s] = np.log(d["close"] / d["close"].shift(1))
        wsingle[s] = d["low"] / d["open"] - 1.0
    R = pd.concat(rc, axis=1).dropna()
    W = pd.concat(wsingle, axis=1).dropna()

    # exact basket intraday path from M15 on a common grid
    cum = {}
    for s in CHEAP4:
        d = pd.read_csv(M15 / f"{s}_M15.csv", parse_dates=["time"]).set_index("time")
        d = d.sort_index()
        day = d.index.normalize()
        lr = np.log(d["close"]).groupby(day).diff().fillna(np.log(d["close"] / d["open"]))
        cum[s] = lr.groupby(day).cumsum()
    C = pd.concat(cum, axis=1, sort=True).dropna()
    port = C.mean(axis=1)
    wb = (np.exp(port.groupby(port.index.normalize()).min()) - 1.0)

    out = pd.DataFrame({"r": R.mean(axis=1),
                        "worst_single": W.min(axis=1)})          # worst of the four
    out["worst_basket"] = wb.reindex(out.index)
    # before M15 coverage, fall back to the basket's own daily low average, which
    # is a CONSERVATIVE proxy (the four do not bottom at the same instant)
    out["worst_basket"] = out["worst_basket"].fillna(W.mean(axis=1))
    # DROP SUNDAY STUB BARS. These CFDs open Sunday evening on the broker's clock,
    # producing a 6th weekly bar with ~0.32% mean range against 0.70-0.80% on real
    # days and ~3,600 ticks against ~120,000. They were 16.2% of the sample and are
    # not tradable days: they understate volatility, understate breach probability,
    # and make a 21-bar attempt only ~17.6 real sessions long. Both biases flatter
    # the strategy, so every pre-correction P(pass) in Phases 16-22 is optimistic.
    out = out[out.index.dayofweek < 5]
    out["rv20"] = out["r"].rolling(20).std()
    return out.dropna()


def vol_states(df: pd.DataFrame, train_mask: np.ndarray, k: int = N_VOL):
    q = np.quantile(df.loc[train_mask, "rv20"], np.linspace(0, 1, k + 1)[1:-1])
    st = np.digitize(df["rv20"].to_numpy(), q)
    P = np.zeros((k, k))
    tr = st[train_mask]
    for a, b in zip(tr[:-1], tr[1:]):
        P[a, b] += 1
    P = np.where(P.sum(1, keepdims=True) > 0, P, 1.0)
    return st, P / P.sum(axis=1, keepdims=True)


def atoms_per_state(df, st, train_mask, k, n_atoms, rng):
    A = []
    for s in range(k):
        m = train_mask & (st == s)
        sub = df.loc[m, ["r", "worst_basket", "worst_single"]].to_numpy()
        if sub.shape[0] == 0:
            sub = df[["r", "worst_basket", "worst_single"]].to_numpy()
        idx = (rng.choice(sub.shape[0], n_atoms, replace=sub.shape[0] < n_atoms)
               if sub.shape[0] != n_atoms else np.arange(n_atoms))
        A.append(sub[idx])
    return np.stack(A)                      # (k, n_atoms, 3)


# ------------------------------------------------------------------------------- DP
def solve(A, P, horizon, target, levs, use_trade_cap=True, use_intraday=True):
    eq = np.arange(EQ_LO, EQ_HI + 1e-12, EQ_STEP)
    nE, nP, nV, nq = eq.size, MIN_PD + 1, P.shape[0], A.shape[1]
    floor, tgt = 1.0 - TOTAL_LOSS, 1.0 + target
    V = np.zeros((nE, nP, nV))
    done = (eq[:, None] >= tgt) & (np.arange(nP)[None, :] >= MIN_PD)
    V[done] = 1.0
    pol = np.zeros((horizon, nE, nP, nV), dtype=np.int8)

    for t in range(horizon):
        Vn = np.empty_like(V)
        for v in range(nV):
            Vmix = np.tensordot(V, P[v], axes=([2], [0]))          # (nE, nP)
            best = np.full((nE, nP), -1.0)
            arg = np.zeros((nE, nP), dtype=np.int8)
            r, wb, ws = A[v, :, 0], A[v, :, 1], A[v, :, 2]
            for li, L in enumerate(levs):
                g = L * (np.exp(r) - 1.0)                          # (nq,)
                fail = np.zeros(nq, bool)
                if use_intraday:
                    fail |= (L * wb <= -DAILY_LOSS)                # floating basket
                if use_trade_cap:
                    fail |= ((L / len(CHEAP4)) * ws <= -TRADE_LOSS)  # per-trade rule
                fail |= (g <= -DAILY_LOSS)                         # close-based
                e2 = eq[:, None] * (1.0 + g[None, :])
                bad = fail[None, :] | (e2 <= floor)
                pday = (e2 - eq[:, None]) >= PROFIT_DAY
                ec = np.clip(e2, EQ_LO, EQ_HI)
                ei = np.rint((ec - EQ_LO) / EQ_STEP).astype(int)
                acc = np.zeros((nE, nP))
                for pp in range(nP):
                    p2 = np.minimum(pp + pday.astype(int), MIN_PD)
                    val = Vmix[ei, p2]
                    val = np.where((ec >= tgt) & (p2 >= MIN_PD), 1.0, val)
                    val = np.where(bad, 0.0, val)
                    acc[:, pp] = val.mean(axis=1)
                upd = acc > best
                best, arg = np.where(upd, acc, best), np.where(upd, np.int8(li), arg)
            Vn[:, :, v] = best
            pol[t, :, :, v] = arg
        Vn[done] = 1.0
        V = Vn
    return V, pol


# -------------------------------------------------------------------------- realised
def walk(r, wb, ws, st, pol, levs, horizon, target, trade_cap=True):
    eq, k = 1.0, 0
    floor, tgt = 1.0 - TOTAL_LOSS, 1.0 + target
    emax = int(round((EQ_HI - EQ_LO) / EQ_STEP))
    for t in range(min(horizon, len(r))):
        ei = int(np.clip(round((eq - EQ_LO) / EQ_STEP), 0, emax))
        L = (levs[pol[horizon - t - 1, ei, min(k, MIN_PD), int(st[t])]]
             if pol is not None else levs[0])
        if L * wb[t] <= -DAILY_LOSS:
            return "breach_daily", eq
        if trade_cap and (L / len(CHEAP4)) * ws[t] <= -TRADE_LOSS:
            return "breach_trade_rule", eq
        g = L * (np.exp(r[t]) - 1.0)
        sod, eq = eq, eq * (1.0 + g)
        if g <= -DAILY_LOSS:
            return "breach_daily", eq
        if eq <= floor:
            return "breach_total", eq
        if eq - sod >= PROFIT_DAY:
            k += 1
        if eq >= tgt and k >= MIN_PD:
            return "PASS", eq
    return "timeout", eq


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    df = day_records()
    tm = np.asarray(df.index < SPLIT)
    st, P = vol_states(df, tm)
    A = atoms_per_state(df, st, tm, N_VOL, N_ATOMS, rng)
    print(f"days={len(df)}  train={tm.sum()}  atoms/state={N_ATOMS}")
    print("state means (r, worst_basket, worst_single):")
    for v in range(N_VOL):
        print(f"  state {v}: {A[v].mean(0).round(5)}  n_train={int((tm&(st==v)).sum())}")

    i0 = int(round((1.0 - EQ_LO) / EQ_STEP))
    statio = np.linalg.matrix_power(P, 200)[0]
    variants = {
        "P18_naive(close only, no trade cap)": dict(use_trade_cap=False, use_intraday=False),
        "P19_intraday(no trade cap)":          dict(use_trade_cap=False, use_intraday=True),
        "P21_FULL(intraday + 3pct trade cap)": dict(use_trade_cap=True,  use_intraday=True),
    }
    rows, policies = [], {}
    for name, kw in variants.items():
        V, pol = solve(A, P, HORIZON, TARGET, LEVERAGES, **kw)
        p_model = float((V[i0, 0, :] * statio).sum())
        policies[name] = pol
        # best constant leverage under the SAME constraint set
        bestL, bestv = None, -1
        for L in LEVERAGES:
            Vc, _ = solve(A, P, HORIZON, TARGET, np.array([L]), **kw)
            vv = float((Vc[i0, 0, :] * statio).sum())
            if vv > bestv:
                bestv, bestL = vv, float(L)
        rows.append({"variant": name, "p_pass_model_policy": round(p_model, 4),
                     "p_pass_model_bestconst": round(bestv, 4),
                     "best_const": bestL,
                     "open_leverage_by_volstate":
                         [float(LEVERAGES[pol[HORIZON - 1, i0, 0, v]])
                          for v in range(N_VOL)]})
        print(f"[{name}] model P(pass) policy {p_model:.4f} | best const {bestv:.4f} @ {bestL}x")

    # ---- REALISED rolling starts, every constraint enforced in the evaluation
    r, wb, ws = (df["r"].to_numpy(), df["worst_basket"].to_numpy(),
                 df["worst_single"].to_numpy())
    real = []
    for name, pol in policies.items():
        for scope, mask in (("full_5y", np.ones(len(df), bool)),
                            ("test_only", ~tm)):
            idxs = np.where(mask)[0]
            idxs = idxs[idxs + HORIZON < len(df)]
            res = [walk(r[i:], wb[i:], ws[i:], st[i:], pol, LEVERAGES, HORIZON,
                        TARGET, True) for i in idxs]
            s = pd.Series([x[0] for x in res])
            real.append({"variant": name, "scope": scope, "n": len(res),
                         "p_pass": round(float((s == "PASS").mean()), 4),
                         "p_breach_daily": round(float((s == "breach_daily").mean()), 4),
                         "p_breach_trade_rule":
                             round(float((s == "breach_trade_rule").mean()), 4),
                         "p_breach_total": round(float((s == "breach_total").mean()), 4),
                         "p_timeout": round(float((s == "timeout").mean()), 4)})
    # constant-leverage comparators under full evaluation
    for L in (1.0, 3.0, 4.0):
        for scope, mask in (("full_5y", np.ones(len(df), bool)), ("test_only", ~tm)):
            idxs = np.where(mask)[0]
            idxs = idxs[idxs + HORIZON < len(df)]
            res = [walk(r[i:], wb[i:], ws[i:], st[i:], None, np.array([L]),
                        HORIZON, TARGET, True) for i in idxs]
            s = pd.Series([x[0] for x in res])
            real.append({"variant": f"constant_{L:g}x", "scope": scope, "n": len(res),
                         "p_pass": round(float((s == "PASS").mean()), 4),
                         "p_breach_daily": round(float((s == "breach_daily").mean()), 4),
                         "p_breach_trade_rule":
                             round(float((s == "breach_trade_rule").mean()), 4),
                         "p_breach_total": round(float((s == "breach_total").mean()), 4),
                         "p_timeout": round(float((s == "timeout").mean()), 4)})

    md = pd.DataFrame(rows)
    rl = pd.DataFrame(real)
    md.to_csv(OUT / "A_model_values.csv", index=False)
    rl.to_csv(OUT / "B_realised.csv", index=False)
    print("\n=== MODEL-IMPLIED ===")
    print(md.to_string(index=False))
    print("\n=== REALISED rolling starts, ALL constraints enforced in evaluation ===")
    print(rl.to_string(index=False))

    np.save(OUT / "policy_full.npy", policies["P21_FULL(intraday + 3pct trade cap)"])
    (OUT / "meta.json").write_text(json.dumps(
        {"leverages": LEVERAGES.tolist(), "atoms": N_ATOMS, "target": TARGET,
         "horizon": HORIZON, "trade_loss_cap": TRADE_LOSS,
         "constraints": ["intraday floating 5% daily", "3% per trade",
                         "10% static floor", "3 profitable days"]}, indent=2))
    print(f"\nwrote {OUT}/")


if __name__ == "__main__":
    main()
