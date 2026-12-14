"""Phase 18b - is the control advantage REAL, or in-sample optimisation?

Phase 18 solved the policy and scored it against the SAME return distribution it was
solved on. That is in-sample optimisation and it is precisely the defect this project
rejects elsewhere (Phase 14's hour scan: 5 of 48 cells passed DSR on train and all
collapsed on test). The +0.17 to +0.32 probability gain is therefore not yet evidence.

THE TEST
--------
1. Solve the optimal policy using ONLY the train-period return distribution and
   train-period volatility transition matrix.
2. Pick the best constant leverage using ONLY train.
3. Simulate both on paths drawn from the TEST period by moving-block bootstrap
   (block=10 days), following the frozen train policy day by day with no refitting.
4. A positive result is: the train-fitted POLICY beats the train-fitted CONSTANT on
   test data. That isolates the value of control from the value of knowing the
   distribution, because both are handicapped identically.

Also run with the train returns DEMEANED, which removes drift from what the policy
is allowed to learn, and on a reversed split (fit on recent, test on old) so the
answer cannot be an artefact of one direction of time.

Usage:
    python phase_18b_policy_oos.py --npaths 40000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase_18_optimal_control import (
    DAILY_LOSS, EQ_HI, EQ_LO, EQ_STEP, LEVERAGES, MIN_PROFIT_DAYS, N_QUANT, N_VOL,
    PROFIT_DAY, TOTAL_LOSS, conditional_support, portfolio_returns, solve, vol_states,
)

OUT = Path("output/phase18b_policy_oos")
SPLIT = pd.Timestamp("2025-05-06")      # the same split used from Phase 13 onward
BLOCK = 10


def simulate(policy, levs, r_paths, vol_paths, horizon, target) -> float:
    """Walk each path under a frozen policy. r_paths/vol_paths are P x T."""
    P, T = r_paths.shape
    eq = np.ones(P)
    pdays = np.zeros(P, dtype=int)
    alive = np.ones(P, bool)
    passed = np.zeros(P, bool)
    floor = 1.0 - TOTAL_LOSS
    tgt = 1.0 + target
    for t in range(min(T, horizon)):
        left = horizon - t                      # days remaining, 1-indexed
        ei = np.clip(np.rint((eq - EQ_LO) / EQ_STEP).astype(int), 0,
                     int(round((EQ_HI - EQ_LO) / EQ_STEP)))
        if policy is None:
            L = np.full(P, levs[0])
        else:
            L = levs[policy[left - 1, ei, np.minimum(pdays, MIN_PROFIT_DAYS),
                             vol_paths[:, t]]]
        g = L * (np.exp(r_paths[:, t]) - 1.0)
        sod = eq.copy()
        new = sod * (1.0 + g)
        breach = alive & ((g <= -DAILY_LOSS) | (new <= floor))
        eq = np.where(alive & ~breach, new, eq)
        pdays += (alive & ~breach & (eq - sod >= PROFIT_DAY)).astype(int)
        alive &= ~breach
        hit = alive & (eq >= tgt) & (pdays >= MIN_PROFIT_DAYS)
        passed |= hit
        alive &= ~hit
    return float(passed.mean())


def block_paths(r: np.ndarray, st: np.ndarray, npaths: int, nsteps: int,
                rng, block: int):
    n = r.size
    nb = int(np.ceil(nsteps / block))
    starts = rng.integers(0, n, size=(npaths, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    idx = idx.reshape(npaths, -1)[:, :nsteps]
    return r[idx], st[idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npaths", type=int, default=40000)
    ap.add_argument("--horizon", type=int, nargs="*", default=[21, 63])
    ap.add_argument("--target", type=float, default=0.08)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261105)

    r_all = portfolio_returns()
    st_all, _ = vol_states(r_all)
    r_al = r_all.iloc[-st_all.size:]            # align after the 20d rolling window

    splits = {
        "forward": (r_al.index < SPLIT, r_al.index >= SPLIT),
        "reversed": (r_al.index >= SPLIT, r_al.index < SPLIT),
    }

    rows = []
    for sname, (m_tr, m_te) in splits.items():
        for demean in (False, True):
            r_tr = r_al[m_tr].to_numpy()
            s_tr = st_all[m_tr]
            r_te = r_al[m_te].to_numpy()
            s_te = st_all[m_te]
            if demean:
                r_tr = r_tr - r_tr.mean()
            # --- fit the model on TRAIN only
            Ptr = np.zeros((N_VOL, N_VOL))
            for a, b in zip(s_tr[:-1], s_tr[1:]):
                Ptr[a, b] += 1
            Ptr = np.where(Ptr.sum(1, keepdims=True) > 0, Ptr, 1.0)
            Ptr /= Ptr.sum(axis=1, keepdims=True)
            atoms, probs = conditional_support(r_tr, s_tr, N_VOL, N_QUANT)

            for hz in args.horizon:
                _, pol = solve(atoms, probs, Ptr, hz, args.target, LEVERAGES)
                # best constant leverage chosen on TRAIN only
                best_in, bestL = -1.0, None
                i0 = int(np.rint((1.0 - EQ_LO) / EQ_STEP))
                statio = np.linalg.matrix_power(Ptr, 200)[0]
                for L in LEVERAGES:
                    Vc, _ = solve(atoms, probs, Ptr, hz, args.target,
                                  np.array([L]))
                    v = float((Vc[i0, 0, :] * statio).sum())
                    if v > best_in:
                        best_in, bestL = v, float(L)
                # --- evaluate BOTH on TEST paths, no refitting
                rp, sp = block_paths(r_te, s_te, args.npaths, max(args.horizon),
                                     rng, BLOCK)
                p_pol = simulate(pol, LEVERAGES, rp, sp, hz, args.target)
                p_con = simulate(None, np.array([bestL]), rp, sp, hz, args.target)
                p_1x = simulate(None, np.array([1.0]), rp, sp, hz, args.target)
                rows.append({
                    "split": sname, "train_demeaned": demean, "horizon": hz,
                    "train_ann_pct": round(float(r_tr.mean()) * 252 * 100, 2),
                    "test_ann_pct": round(float(r_te.mean()) * 252 * 100, 2),
                    "best_const_lev_on_train": bestL,
                    "p_pass_policy_OOS": round(p_pol, 4),
                    "p_pass_const_OOS": round(p_con, 4),
                    "p_pass_1x_OOS": round(p_1x, 4),
                    "control_gain_OOS": round(p_pol - p_con, 4)})
                print(f"[{sname} demean={demean} h={hz}] policy {p_pol:.4f} vs "
                      f"const@{bestL}x {p_con:.4f}  gain {p_pol - p_con:+.4f}",
                      flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "A_oos_policy_vs_constant.csv", index=False)
    print("\n=== OUT-OF-SAMPLE: train-fitted policy vs train-fitted constant ===")
    print(res.to_string(index=False))
    (OUT / "meta.json").write_text(json.dumps(
        {"split": str(SPLIT), "block": BLOCK, "npaths": args.npaths,
         "target": args.target}, indent=2))
    print(f"\nwrote {OUT}/")


if __name__ == "__main__":
    main()
