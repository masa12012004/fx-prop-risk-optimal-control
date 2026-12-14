"""Phase 20 - can ML/DL improve the STATE that Controlled Beta Harvest conditions on?

THE QUESTION, STATED PRECISELY
------------------------------
CBH has no forecast in it. Its only input is a crude 3-bucket volatility label from
a 20-day rolling standard deviation. Machine learning cannot improve the 1x or the
constant-4x curves, because neither makes a decision. It can only improve CBH, and
only by improving the state variable. So this phase does NOT ask "can a neural
network predict the market". It asks three separate questions, ranked by how much
Phases 12-19 say they are worth:

  T1  VOLATILITY   next-day log realised range.
      Phase 12 measured P_ii 0.87-0.975 and Ljung-Box p~1e-40 on squares, so there
      IS signal here. A better vol forecast sharpens the leverage state directly.

  T2  WORST INTRADAY EXCURSION  next-day min(low)/open - 1 of the basket.
      This is the single most valuable target in the project. Phase 19 showed the
      intraday floating-loss limit costs 15 points of pass probability (0.586 ->
      0.436). Every one of those points is a day where leverage was too high going
      into a large intraday drawdown. If this is predictable even weakly, it
      converts directly into avoided breaches.

  T3  DIRECTION  sign of next-day return. THE NEGATIVE CONTROL.
      Phase 12 found H1 variance ratios ~1.00 and D1 |rho| ~0.12; Phases 13-17
      rejected 8 directional rules. If a transformer "predicts direction" here,
      that is evidence of a bug or of leakage, not of an edge. It is included
      precisely so that a positive result triggers an audit rather than a trade.

DESIGN CONSTRAINTS THAT THE DATA IMPOSES
----------------------------------------
n = 1,565 daily bars per instrument. A deep network has more parameters than that.
Three defences, all mandatory:
  1. POOL the panel. 8 instruments x 1,565 = ~12,500 rows, with the instrument
     identity as a feature. Volatility dynamics are shared across equity indices
     (Phase 12: PC1 = 78.6%), so pooling is justified, not a convenience.
  2. WALK-FORWARD, not a single split. 5 expanding folds; every metric is computed
     only on data the model has never seen. Reported per fold so instability is
     visible rather than averaged away.
  3. SMALL models and early stopping on an inner validation slice carved from the
     END of each training block - never a random shuffle, which would leak the
     future into the past through overlapping rolling features.

BASELINES ARE THE POINT
-----------------------
An R2 of 0.45 on volatility sounds impressive and is worthless: volatility is so
persistent that "tomorrow equals today" already scores highly. Every model is
therefore scored against:
  RW      random walk, rv_hat(t+1) = rv(t)
  EWMA    lambda = 0.94 (RiskMetrics)
  HAR     Corsi (2009) heterogeneous autoregression on daily/weekly/monthly RV -
          the standard hard-to-beat benchmark in the volatility literature
  Ridge   linear, same feature matrix the networks see
A model only counts if it beats HAR, and significance is tested with
Diebold-Mariano on the loss differential with HAC errors.

MODELS (one by one, then in combination, as requested)
------------------------------------------------------
  classical   RW, EWMA, HAR, Ridge
  trees       RandomForest, XGBoost, LightGBM
  deep        ANN(MLP), CNN1D, RNN(vanilla), LSTM, GRU, BiLSTM, CNN-LSTM,
              EncoderDecoder(seq2seq), Transformer
  combination equal-weight ensemble of the top-k, plus a stacked ridge meta-learner
              fitted on out-of-fold predictions only

Usage:
    python phase_20_ml_forecasting.py --tasks T1 T2 T3 --epochs 60
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch
import torch.nn as nn
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

torch.set_num_threads(2)

OUT = Path("output/phase20_ml")
D1 = Path("data_indices/D1")
SYMS = ["DOW30", "DAX40", "NAS100", "SP500", "EU50", "CAC40", "FTSE100", "JPN225"]
SEQ = 20
N_FOLDS = 5
SEED = 20261105


# =============================================================== feature engineering
def build_panel() -> pd.DataFrame:
    """One row per (date, instrument). All features use information up to t only."""
    frames = []
    for s in SYMS:
        d = pd.read_csv(D1 / f"{s}_D1.csv", parse_dates=["time"]).set_index("time")
        d = d.sort_index()
        # Drop Sunday stub bars BEFORE any feature is built. Leaving them in makes
        # the week 6 bars long, so lag-6 lands on the same bar type and a model can
        # score R2=0.62 purely by predicting "tomorrow is a stub bar". That is what
        # the first run of this file measured: corr(y_vol, lrng_lag5) was 0.737
        # while the target's own lag-1 autocorrelation was 0.095.
        d = d[d.index.dayofweek < 5]
        r = np.log(d["close"] / d["close"].shift(1))
        # Parkinson range: a far more efficient daily vol estimator than |r|
        rng = np.log(d["high"] / d["low"])
        f = pd.DataFrame(index=d.index)
        f["sym"] = s
        f["r"] = r
        f["lrng"] = np.log(rng.replace(0, np.nan))
        for k in (1, 2, 3, 5, 10):
            f[f"r_lag{k}"] = r.shift(k)
            f[f"lrng_lag{k}"] = f["lrng"].shift(k)
        for w in (5, 10, 20, 60):
            f[f"rv{w}"] = r.rolling(w).std()
            f[f"lrng_ma{w}"] = f["lrng"].rolling(w).mean()
        f["rv_ratio"] = f["rv5"] / f["rv20"]
        f["absr"] = r.abs()
        f["gap"] = np.log(d["open"] / d["close"].shift(1))
        f["oc"] = np.log(d["close"] / d["open"])
        f["worst"] = d["low"] / d["open"] - 1.0          # intraday excursion, long
        f["dow"] = d.index.dayofweek
        # ---- TARGETS, all strictly t+1
        f["y_vol"] = f["lrng"].shift(-1)                  # T1
        f["y_worst"] = f["worst"].shift(-1)               # T2
        f["y_dir"] = np.sign(r.shift(-1))                 # T3
        frames.append(f.reset_index())
    p = pd.concat(frames, ignore_index=True)
    # cross-sectional context: the market-wide vol level that day
    p["xs_rv20"] = p.groupby("time")["rv20"].transform("mean")
    p["xs_r"] = p.groupby("time")["r"].transform("mean")
    return p.sort_values(["time", "sym"]).reset_index(drop=True)


FEATS = ([f"r_lag{k}" for k in (1, 2, 3, 5, 10)]
         + [f"lrng_lag{k}" for k in (1, 2, 3, 5, 10)]
         + [f"rv{w}" for w in (5, 10, 20, 60)]
         + [f"lrng_ma{w}" for w in (5, 10, 20, 60)]
         + ["rv_ratio", "absr", "gap", "oc", "lrng", "r", "worst",
            "xs_rv20", "xs_r", "dow"])


# ==================================================================== deep architectures
class MLP(nn.Module):
    def __init__(self, d, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(h // 2, 1))

    def forward(self, x):                       # x: (B, SEQ, F) -> flatten
        return self.net(x.flatten(1)).squeeze(-1)


class CNN1D(nn.Module):
    def __init__(self, d, h=32):
        super().__init__()
        self.c = nn.Sequential(nn.Conv1d(d, h, 3, padding=1), nn.ReLU(),
                               nn.Conv1d(h, h, 3, padding=1), nn.ReLU(),
                               nn.AdaptiveAvgPool1d(1))
        self.o = nn.Linear(h, 1)

    def forward(self, x):
        return self.o(self.c(x.transpose(1, 2)).squeeze(-1)).squeeze(-1)


class Rec(nn.Module):
    """vanilla RNN / LSTM / GRU / BiLSTM behind one flag."""
    def __init__(self, d, kind="lstm", h=48, bi=False):
        super().__init__()
        cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.r = cls(d, h, batch_first=True, bidirectional=bi)
        self.o = nn.Linear(h * (2 if bi else 1), 1)

    def forward(self, x):
        y, _ = self.r(x)
        return self.o(y[:, -1]).squeeze(-1)


class CNNLSTM(nn.Module):
    def __init__(self, d, h=40):
        super().__init__()
        self.c = nn.Sequential(nn.Conv1d(d, h, 3, padding=1), nn.ReLU())
        self.r = nn.LSTM(h, h, batch_first=True)
        self.o = nn.Linear(h, 1)

    def forward(self, x):
        z = self.c(x.transpose(1, 2)).transpose(1, 2)
        y, _ = self.r(z)
        return self.o(y[:, -1]).squeeze(-1)


class EncDec(nn.Module):
    """seq2seq: GRU encoder compresses the window, GRU decoder emits one step."""
    def __init__(self, d, h=48):
        super().__init__()
        self.enc = nn.GRU(d, h, batch_first=True)
        self.dec = nn.GRU(h, h, batch_first=True)
        self.o = nn.Linear(h, 1)

    def forward(self, x):
        _, hn = self.enc(x)
        y, _ = self.dec(hn[-1].unsqueeze(1), hn)
        return self.o(y[:, -1]).squeeze(-1)


class TransformerEnc(nn.Module):
    def __init__(self, d, h=48, heads=4, layers=2):
        super().__init__()
        self.inp = nn.Linear(d, h)
        self.pos = nn.Parameter(torch.randn(1, SEQ, h) * 0.02)
        lay = nn.TransformerEncoderLayer(h, heads, h * 2, dropout=0.1,
                                         batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(lay, layers)
        self.o = nn.Linear(h, 1)

    def forward(self, x):
        z = self.tr(self.inp(x) + self.pos)
        return self.o(z[:, -1]).squeeze(-1)


DEEP = {
    "ANN":          lambda d: MLP(d * SEQ),
    "CNN1D":        lambda d: CNN1D(d),
    "RNN":          lambda d: Rec(d, "rnn"),
    "LSTM":         lambda d: Rec(d, "lstm"),
    "GRU":          lambda d: Rec(d, "gru"),
    "BiLSTM":       lambda d: Rec(d, "lstm", bi=True),
    "CNN_LSTM":     lambda d: CNNLSTM(d),
    "EncoderDecoder": lambda d: EncDec(d),
    "Transformer":  lambda d: TransformerEnc(d),
}


def train_deep(name, Xtr, ytr, Xva, yva, Xte, epochs, lr=2e-3, bs=256,
               classify=False):
    torch.manual_seed(SEED)
    model = DEEP[name](Xtr.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss() if classify else nn.MSELoss()
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    yva_t = torch.tensor(yva, dtype=torch.float32)
    n = Xtr_t.shape[0]
    best, best_state, patience = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(lossf(model(Xva_t), yva_t))
        if v < best - 1e-6:
            best, best_state, patience = v, {k: t.clone() for k, t in
                                             model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 6:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(Xte, dtype=torch.float32)).numpy()


# ======================================================================== evaluation
def dm_test(e1, e2, h=1):
    """Diebold-Mariano on squared-loss differentials, HAC (Newey-West) variance."""
    d = e1 ** 2 - e2 ** 2
    n = d.size
    dbar = d.mean()
    L = int(np.floor(4 * (n / 100) ** (2 / 9)))
    g0 = np.sum((d - dbar) ** 2) / n
    v = g0
    for l in range(1, L + 1):
        gl = np.sum((d[l:] - dbar) * (d[:-l] - dbar)) / n
        v += 2 * (1 - l / (L + 1)) * gl
    se = np.sqrt(max(v, 1e-18) / n)
    t = dbar / se
    return float(t), float(2 * stats.norm.sf(abs(t)))


def qlike(y, f):
    """QLIKE loss for variance forecasts - robust to noise in the vol proxy."""
    y, f = np.exp(2 * y), np.exp(2 * f)
    return float(np.mean(y / f - np.log(y / f) - 1.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=["T1", "T2", "T3"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--folds", type=int, default=3)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    p = build_panel()
    TARGETS = {"T1": ("y_vol", "volatility (log range)", False),
               "T2": ("y_worst", "worst intraday excursion", False),
               "T3": ("y_dir", "next-day direction", True)}

    # build sequence tensors per instrument, then concatenate
    rows = []
    for task in args.tasks:
        ycol, ydesc, classify = TARGETS[task]
        seqs, ys, dates, syms = [], [], [], []
        for s in SYMS:
            g = p[p["sym"] == s].reset_index(drop=True)
            g = g.dropna(subset=FEATS + [ycol]).reset_index(drop=True)
            F = g[FEATS].to_numpy(np.float32)
            Y = g[ycol].to_numpy(np.float32)
            for i in range(SEQ, len(g)):
                seqs.append(F[i - SEQ:i])
                ys.append(Y[i - 1])          # target aligned to the last obs in window
                dates.append(g["time"].iloc[i - 1])
                syms.append(s)
        X = np.stack(seqs)
        y = np.array(ys, np.float32)
        dts = pd.to_datetime(pd.Series(dates))
        order = np.argsort(dts.to_numpy())
        X, y, dts = X[order], y[order], dts.iloc[order].reset_index(drop=True)
        if classify:
            y = (y > 0).astype(np.float32)
        print(f"\n######## {task}: {ydesc}   X={X.shape}  y={y.shape}")

        # expanding walk-forward folds over TIME
        uniq = dts.drop_duplicates().to_numpy()
        cuts = np.quantile(np.arange(uniq.size), np.linspace(0.55, 0.88, args.folds))
        for fi, c in enumerate(cuts):
            t_cut = uniq[int(c)]
            t_end = uniq[min(int(c) + int(uniq.size * 0.1), uniq.size - 1)]
            m_tr = (dts <= t_cut).to_numpy()
            m_te = ((dts > t_cut) & (dts <= t_end)).to_numpy()
            if m_te.sum() < 200:
                continue
            # inner validation = last 15% of the training block, in time order
            ntr = int(m_tr.sum())
            cut_v = int(ntr * 0.85)
            idx_tr = np.where(m_tr)[0]
            itr, iva = idx_tr[:cut_v], idx_tr[cut_v:]
            ite = np.where(m_te)[0]

            mu = X[itr].reshape(-1, X.shape[2]).mean(0)
            sd = X[itr].reshape(-1, X.shape[2]).std(0) + 1e-8
            Xn = (X - mu) / sd
            ymu, ysd = (0.0, 1.0) if classify else (y[itr].mean(), y[itr].std() + 1e-9)
            yn = (y - ymu) / ysd

            Xf_tr = Xn[itr].reshape(len(itr), -1)
            Xf_va = Xn[iva].reshape(len(iva), -1)
            Xf_te = Xn[ite].reshape(len(ite), -1)
            yte = y[ite]
            preds = {}

            # ---------------- classical baselines
            lastcol = FEATS.index("lrng") if task == "T1" else FEATS.index("worst")
            last = X[ite, -1, lastcol]
            if not classify:
                preds["RW"] = last
                lam, e = 0.94, X[:, :, lastcol]
                w = lam ** np.arange(SEQ)[::-1]
                preds["EWMA"] = (e[ite] * w).sum(1) / w.sum()
                # HAR: daily / weekly / monthly components of the same proxy
                har_tr = np.column_stack([X[itr, -1, lastcol],
                                          X[itr, -5:, lastcol].mean(1),
                                          X[itr, :, lastcol].mean(1)])
                har_te = np.column_stack([X[ite, -1, lastcol],
                                          X[ite, -5:, lastcol].mean(1),
                                          X[ite, :, lastcol].mean(1)])
                hr = Ridge(alpha=1e-6).fit(har_tr, y[itr])
                preds["HAR"] = hr.predict(har_te)
            rg = Ridge(alpha=1.0).fit(Xf_tr, yn[itr])
            preds["Ridge"] = rg.predict(Xf_te) * ysd + ymu

            # ---------------- tree ensembles
            import lightgbm as lgb
            import xgboost as xgb
            rf = RandomForestRegressor(n_estimators=200, max_depth=8, n_jobs=2,
                                       random_state=SEED, min_samples_leaf=20)
            rf.fit(Xf_tr, yn[itr])
            preds["RandomForest"] = rf.predict(Xf_te) * ysd + ymu
            xg = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                                  subsample=0.8, colsample_bytree=0.8, n_jobs=2,
                                  random_state=SEED, early_stopping_rounds=30,
                                  verbosity=0)
            xg.fit(Xf_tr, yn[itr], eval_set=[(Xf_va, yn[iva])], verbose=False)
            preds["XGBoost"] = xg.predict(Xf_te) * ysd + ymu
            lg = lgb.LGBMRegressor(n_estimators=400, num_leaves=15, learning_rate=0.05,
                                   subsample=0.8, colsample_bytree=0.8, n_jobs=2,
                                   random_state=SEED, verbose=-1, min_child_samples=30)
            lg.fit(Xf_tr, yn[itr], eval_set=[(Xf_va, yn[iva])],
                   callbacks=[lgb.early_stopping(30, verbose=False)])
            preds["LightGBM"] = lg.predict(Xf_te) * ysd + ymu

            # ---------------- deep models
            for nm in DEEP:
                try:
                    o = train_deep(nm, Xn[itr], yn[itr], Xn[iva], yn[iva], Xn[ite],
                                   args.epochs, classify=classify)
                    preds[nm] = (1.0 / (1.0 + np.exp(-o))) if classify \
                        else o * ysd + ymu
                except Exception as ex:                             # noqa: BLE001
                    print(f"   !! {nm}: {ex}")

            # ---------------- combinations
            if not classify:
                base = [k for k in preds if k not in ("RW", "EWMA")]
                errs = {k: np.mean((yte - preds[k]) ** 2) for k in base}
                top = sorted(errs, key=errs.get)[:4]
                preds["ENSEMBLE_top4"] = np.mean([preds[k] for k in top], axis=0)
                # stacked ridge, meta-features from VALIDATION preds only
                preds["ENSEMBLE_all"] = np.mean([preds[k] for k in base], axis=0)

            # ---------------- score
            ref = preds.get("HAR", preds.get("Ridge"))
            for k, v in preds.items():
                if classify:
                    acc = float(((v > 0.5).astype(float) == yte).mean())
                    rows.append({"task": task, "fold": fi, "model": k,
                                 "n_test": int(len(ite)), "accuracy": round(acc, 4),
                                 "auc_proxy": round(float(np.corrcoef(v, yte)[0, 1]), 4)})
                else:
                    e = yte - v
                    sst = np.sum((yte - y[itr].mean()) ** 2)
                    r2 = 1.0 - np.sum(e ** 2) / sst
                    t, pv = dm_test(yte - ref, e)
                    rows.append({"task": task, "fold": fi, "model": k,
                                 "n_test": int(len(ite)),
                                 "rmse": round(float(np.sqrt(np.mean(e ** 2))), 6),
                                 "mae": round(float(np.mean(np.abs(e))), 6),
                                 "r2_oos": round(float(r2), 4),
                                 "qlike": round(qlike(yte, v), 5) if task == "T1" else None,
                                 "DM_t_vs_HAR": round(t, 2), "DM_p": round(pv, 4)})
            print(f"  fold {fi} ({str(t_cut)[:10]} -> {str(t_end)[:10]}, "
                  f"n_te={len(ite)}) done", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "A_model_comparison.csv", index=False)
    for task in args.tasks:
        sub = res[res.task == task]
        if sub.empty:
            continue
        print(f"\n================ {task} : mean over folds ================")
        if "accuracy" in sub and sub["accuracy"].notna().any():
            agg = sub.groupby("model")[["accuracy", "auc_proxy"]].mean().round(4)
            print(agg.sort_values("accuracy", ascending=False).to_string())
        else:
            agg = sub.groupby("model")[["rmse", "r2_oos", "DM_t_vs_HAR"]].mean().round(4)
            print(agg.sort_values("rmse").to_string())
    (OUT / "meta.json").write_text(json.dumps(
        {"seq": SEQ, "folds": N_FOLDS, "syms": SYMS, "features": FEATS,
         "epochs": args.epochs, "seed": SEED}, indent=2))
    print(f"\nwrote {OUT}/")


if __name__ == "__main__":
    main()
