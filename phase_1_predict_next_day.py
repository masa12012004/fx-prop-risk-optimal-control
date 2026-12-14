#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 1 — Next-Day 1D OHLC + 4H bars + Direction prediction (self-correcting, 2-pip rule)
=========================================================================================

Predicts, for every day d (starting from "day 0" = first row of the 1D data):
  - day d+1 1D OHLC            (o1, h1, l1, c1)
  - day d+1 4H bars (6 slots)  (high / low / close of each 00,04,08,12,16,20 slot;
                                opens are chained for intra-day consistency)
  - day d+1 direction          (close > open)  + per-slot 4H direction

Data-coverage rule: 1D covers 10y but 4H covers only 6y, so days before the
4H history are used for the 1D + direction tasks only; the 4H task is trained
and evaluated only on days that actually have 6 four-hour slots (separate
70/30 walk-forward split per task).

Strict rules implemented (see strategy_forex.md):
  1. "Every 2 pips of error punishes the system":
       - deadband loss: error <= 2 pips costs 0, beyond 2 pips costs (e-2)^2
       - training rows with >2 pip error get extra weight (x5 default)
  2. Self-correction loop: iterative residual boosting with the 2-pip weighting,
     stopped early when validation stops improving ("rectify itself again and again").
  3. Model zoo + GridSearchCV: RandomForest / XGBoost / LightGBM
     (+ deep sequence models LSTM / GRU / CNN-LSTM / Transformer / Attention-LSTM
     if torch is installed), best-per-task-per-asset selection + ensemble.
  4. Weekly walk-forward retraining (retrain_days, default 5 trading days).
  5. Per-asset tuning via config/assets_config.json.

Outputs (per symbol) -> output/phase1/<SYMBOL>/<run_id>/
    config.json, metrics.json, predictions_1d.csv, predictions_4h.csv,
    model_report.md, charts/*.png, latest.json

Run:
    python phase_1_predict_next_day.py --symbols EURUSD
    python phase_1_predict_next_day.py --symbols EURUSD --refit-days 5 --no-grid --limit-test 60
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import sys
import time
import warnings
from pathlib import Path
from typing import List, Optional

import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")

# LightGBM's sklearn wrapper sometimes persists auto-generated feature names
# ("Column_0", ...) when fit on a NumPy array and then emits
# "X does not have valid feature names" at predict time. It is harmless
# (predictions are positional and unaffected); silence just that message.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- optional heavy libs ----------------------------------------------------
try:
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
    from sklearn.metrics import accuracy_score, confusion_matrix
    from sklearn.base import BaseEstimator, RegressorMixin
    from sklearn.multioutput import MultiOutputRegressor
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False

try:
    from xgboost import XGBRegressor, XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor, LGBMClassifier
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except Exception:
    torch = None
    HAS_TORCH = False

    # Safe fallback so the module imports cleanly even without torch.
    # PipLoss/SeqNet are only ever *instantiated* when HAS_TORCH is true,
    # so the dummy base is never used in practice.
    class _DummyModule:
        def __init__(self, *a, **k):
            raise RuntimeError(
                "deep models require torch: pip install -r requirements-dl.txt")

    class _DummyNN:
        Module = _DummyModule

        def __getattr__(self, item):
            return None

    nn = _DummyNN()

LOG = logging.getLogger("phase1")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "input"
DEFAULT_OUT = BASE_DIR / "output" / "phase1"
CONFIG_FILE = BASE_DIR / "config" / "assets_config.json"

N_SLOTS = 6                       # 00,04,08,12,16,20 UTC
N_H4_TARGETS = N_SLOTS * 3        # per slot: h, l, c (opens chained)

# =============================================================================
# 1. Config
# =============================================================================

DEFAULTS = {
    "pip_size": 0.0001, "digits": 5, "retrain_days": 5,
    "correction_stages": 6, "correction_w_pen": 5.0, "pip_deadband": 2.0,
    "train_ratio": 0.70, "val_ratio": 0.10,
    "models": {"rf": True, "xgb": True, "lgbm": True, "dl": "auto"},
    "trees": {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05},
    "dl": {"seq_len": 20, "epochs": 50, "batch": 32, "lr": 0.001,
           "hidden": 64, "early_stop": 8, "arch": "LSTM"},
}


def load_asset_config(symbol: str) -> dict:
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        blob = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        for key in ("models", "trees", "dl"):
            if key in blob.get("_shared_defaults", {}):
                cfg[key] = dict(DEFAULTS[key])
                cfg[key].update(blob["_shared_defaults"][key])
        cfg.update(blob.get("_shared_defaults", {}))
        if symbol in blob:
            cfg.update(blob[symbol])
            for key in ("models", "trees", "dl"):
                if key in blob[symbol]:
                    cfg[key] = dict(DEFAULTS[key])
                    cfg[key].update(blob[symbol][key])
    return cfg


# =============================================================================
# 2. Data loading
# =============================================================================

def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["time"])
    df = df.drop_duplicates(subset="time", keep="last").sort_values("time")
    return df.reset_index(drop=True)


# =============================================================================
# 3. Feature engineering (strictly no lookahead)
# =============================================================================

def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    ru = up.ewm(alpha=1.0 / period, adjust=False).mean()
    rd = dn.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = ru / rd.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    return out.fillna(100.0)


def daily_features(d1: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = d1["open"], d1["high"], d1["low"], d1["close"]
    pc = c.shift(1)
    rng = (h - l).replace(0.0, np.nan)
    f = pd.DataFrame(index=d1.index)
    f["ret_1"] = c.pct_change()
    f["ret_2"] = c.pct_change(2)
    f["ret_5"] = c.pct_change(5)
    f["ret_10"] = c.pct_change(10)
    f["ret_21"] = c.pct_change(21)
    f["ret_5_abs"] = (c - c.shift(5)).abs() / c.shift(5)
    f["range_1"] = rng / c
    f["body_1"] = (c - o) / rng
    f["wick_up"] = (h - np.maximum(o, c)) / rng
    f["wick_dn"] = (np.minimum(o, c) - l) / rng
    f["gap_1"] = (o - pc) / pc
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    f["atr14_c"] = tr.rolling(14).mean() / c
    f["atr5_c"] = tr.rolling(5).mean() / c
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    f["ema_ratio"] = ema12 / ema26 - 1.0
    f["sma_ratio"] = c.rolling(10).mean() / c.rolling(50).mean() - 1.0
    f["rsi14"] = _rsi(c, 14)
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    mid20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std()
    f["bbp"] = (c - (mid20 - 2 * sd20)) / (4 * sd20).replace(0.0, np.nan)
    hi20, lo20 = h.rolling(20).max(), l.rolling(20).min()
    f["donch_pos"] = (c - lo20) / (hi20 - lo20).replace(0.0, np.nan)
    f["brk_up"] = ((c > hi20.shift(1)) * 1.0)
    f["brk_dn"] = ((c < lo20.shift(1)) * 1.0)
    f["vol_5"] = f["ret_1"].rolling(5).std()
    f["vol_21"] = f["ret_1"].rolling(21).std()
    f["dow"] = d1.index.dayofweek
    f["month"] = d1.index.month
    f["prev_dir"] = ((c.shift(1) > o.shift(1)) * 1.0)
    f["prev_range"] = f["range_1"].shift(1)
    f["prev_body"] = f["body_1"].shift(1)
    f["last_dir_3"] = ((c > o) * 1.0).rolling(3).mean()
    f["ret_10_skew"] = f["ret_1"].rolling(10).skew()
    return f


def h4_features(h4: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = h4["open"], h4["high"], h4["low"], h4["close"]
    pc = c.shift(1)
    ret = c.pct_change()
    rng = (h - l).replace(0.0, np.nan)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    f = pd.DataFrame(index=h4.index)
    f["h4_ret_sum24"] = ret.rolling(24).sum()
    f["h4_ret_std24"] = ret.rolling(24).std()
    f["h4_last_ret"] = ret
    f["h4_ret_6"] = ret.rolling(6).sum()
    f["h4_ret_12"] = ret.rolling(12).sum()
    f["h4_ret_48"] = ret.rolling(48).sum()
    f["h4_atr24_c"] = tr.rolling(24).mean() / c
    f["h4_rsi14"] = _rsi(c, 14)
    f["h4_sma20_ratio"] = c / c.rolling(20).mean() - 1.0
    f["h4_sma60_ratio"] = c / c.rolling(60).mean() - 1.0
    f["h4_updown24"] = ((ret > 0) * 1.0).rolling(24).mean()
    f["h4_range_mean24"] = rng.rolling(24).mean() / c
    f["h4_vol24"] = h4["tick_volume"].rolling(24).sum() / 1000.0
    f["h4_last_dir"] = ((c > o) * 1.0)
    return f


def build_dataset(d1: pd.DataFrame, h4: pd.DataFrame, w1: pd.DataFrame):
    """Return (X, targets): row i = day d(i); targets belong to day d(i+1)."""
    d1 = d1.set_index("time") if "time" in d1.columns else d1
    h4 = h4.set_index("time") if "time" in h4.columns else h4
    w1 = w1.set_index("time") if "time" in w1.columns else w1

    feats_d = daily_features(d1)
    feats_h = h4_features(h4)

    # --- 4H features as-of each day's close (excludes the first bar of the
    #     target day: asof = next day 00:00:00 - 1s) -------------------------
    days = pd.DataFrame({"asof": d1.index + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)})
    merged = pd.merge_asof(days, feats_h.reset_index().rename(columns={"time": "h4time"}),
                           left_on="asof", right_on="h4time", direction="backward")
    merged = merged.set_index(d1.index)
    merged = merged[[c for c in feats_h.columns]].fillna(0.0)

    # --- weekly features -------------------------------------------------------
    wk = w1.reset_index()
    wk["week_ret"] = (wk["close"] - wk["open"]) / wk["open"]
    wk["week_range"] = (wk["high"] - wk["low"]) / wk["open"]
    days2 = pd.DataFrame({"day": d1.index,
                          "day_minus7": d1.index - pd.Timedelta(days=7)})
    cur = pd.merge_asof(days2, wk[["time", "open"]].rename(columns={"open": "wk_open"}),
                        left_on="day", right_on="time", direction="backward")
    comp = pd.merge_asof(days2, wk[["time", "week_ret", "week_range"]]
                         .rename(columns={"week_ret": "wk_ret_prev",
                                          "week_range": "wk_range_prev"}),
                         left_on="day_minus7", right_on="time", direction="backward")
    cur = cur.set_index(d1.index)        # align with the daily index
    comp = comp.set_index(d1.index)
    cur["wk_open"] = pd.to_numeric(cur["wk_open"], errors="coerce")
    comp["wk_ret_prev"] = pd.to_numeric(comp["wk_ret_prev"], errors="coerce")
    comp["wk_range_prev"] = pd.to_numeric(comp["wk_range_prev"], errors="coerce")
    wkf = pd.DataFrame(index=d1.index)
    wkf["wk_wtd_ret"] = (d1["close"] - cur["wk_open"]) / cur["wk_open"]
    wkf["wk_ret_prev"] = comp["wk_ret_prev"].fillna(0.0)
    wkf["wk_range_prev"] = comp["wk_range_prev"].fillna(0.0)

    X = pd.concat([feats_d, merged, wkf], axis=1)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # --- targets (day d+1) -----------------------------------------------------
    n = len(d1)
    rows = []
    for i in range(n - 1):
        d0 = d1.iloc[i]
        d1_ = d1.iloc[i + 1]
        o1, h1, l1, c1 = d1_["open"], d1_["high"], d1_["low"], d1_["close"]
        o1r = o1 / d0["close"] - 1.0                      # weekend/rollover gap
        h1r, l1r, c1r = h1 / o1 - 1.0, l1 / o1 - 1.0, c1 / o1 - 1.0

        tgt_day = d1_.name
        day_h4 = h4[h4.index.date == tgt_day.date()]
        slot_map = {}
        for t, bar in day_h4.iterrows():
            slot = int(t.hour) // 4
            slot_map.setdefault(slot, bar)                # first bar per slot
        slots, slots_abs = [], []
        prev_c = o1                                       # chained open
        for s in range(N_SLOTS):
            if s in slot_map:
                b = slot_map[s]
                slots.append([b["high"] / prev_c - 1.0,
                              b["low"] / prev_c - 1.0,
                              b["close"] / prev_c - 1.0])
                slots_abs.append([float(b["open"]), float(b["high"]),
                                  float(b["low"]), float(b["close"])])
                prev_c = b["close"]
            else:
                slots.append([np.nan, np.nan, np.nan])
                slots_abs.append([np.nan] * 4)
        rows.append(dict(day0=d0.name, target_day=tgt_day,
                         open0=float(d0["open"]), close0=float(d0["close"]),
                         o1=float(o1), h1=float(h1), l1=float(l1), c1=float(c1),
                         o1r=o1r, h1r=h1r, l1r=l1r, c1r=c1r,
                         dir_day=int(c1 > o1),
                         slots=slots, slots_abs=slots_abs))
    targets = pd.DataFrame(rows)
    return X, targets


# =============================================================================
# 4. Pip-aware loss / metrics
# =============================================================================

def deadband_loss(Y, Yhat, pip, deadband):
    e = (np.asarray(Y, float) - np.asarray(Yhat, float)) / pip
    a = np.abs(e)
    return float(np.mean(np.where(a <= deadband, 0.0, (a - deadband) ** 2)))


def _strip_feature_names(est):
    """Drop any persisted feature names from a fitted model (and its wrapped
    per-output estimators) so sklearn never emits the
    "X does not have valid feature names" warning at predict time.
    Predictions are positional, so this changes nothing numerically.
    """
    cands = [est]
    if hasattr(est, "estimators_"):                # MultiOutputRegressor
        cands.extend(list(est.estimators_))
    for m in cands:
        if hasattr(m, "feature_names_in_"):
            try:
                m.feature_names_in_ = None
            except Exception:
                pass


# =============================================================================
# 5. Model factory + grid search
# =============================================================================

def reg_factory(name, tc, rs, n_jobs=-1):
    if name == "rf" and HAS_SKLEARN:
        return RandomForestRegressor(n_estimators=tc["n_estimators"],
                                     max_depth=tc["max_depth"], random_state=rs, n_jobs=n_jobs)
    if name == "xgb" and HAS_XGB:
        return XGBRegressor(n_estimators=tc["n_estimators"], max_depth=tc["max_depth"],
                            learning_rate=tc["learning_rate"], random_state=rs,
                            n_jobs=n_jobs, tree_method="hist", objective="reg:squarederror",
                            verbosity=0)
    if name == "lgbm" and HAS_LGBM:
        return LGBMRegressor(n_estimators=tc["n_estimators"], max_depth=tc["max_depth"],
                             learning_rate=tc["learning_rate"], random_state=rs,
                             n_jobs=n_jobs, verbose=-1)
    return None


def clf_factory(name, tc, rs):
    if name == "rf" and HAS_SKLEARN:
        return RandomForestClassifier(n_estimators=tc["n_estimators"],
                                      max_depth=tc["max_depth"], random_state=rs, n_jobs=-1)
    if name == "xgb" and HAS_XGB:
        return XGBClassifier(n_estimators=tc["n_estimators"], max_depth=tc["max_depth"],
                             learning_rate=tc["learning_rate"], random_state=rs,
                             n_jobs=-1, tree_method="hist", eval_metric="logloss",
                             verbosity=0)
    if name == "lgbm" and HAS_LGBM:
        return LGBMClassifier(n_estimators=tc["n_estimators"], max_depth=tc["max_depth"],
                              learning_rate=tc["learning_rate"], random_state=rs,
                              n_jobs=-1, verbose=-1)
    return None


def available_reg_names(cfg) -> List[str]:
    m = cfg["models"]
    names = []
    if HAS_SKLEARN and m.get("rf"):
        names.append("rf")
    if HAS_XGB and m.get("xgb"):
        names.append("xgb")
    if HAS_LGBM and m.get("lgbm"):
        names.append("lgbm")
    return names


class _MO(BaseEstimator, RegressorMixin):
    """Thin wrapper so GridSearchCV can tune the base regressor's params."""

    def __init__(self, model=None):
        self.model = model

    def fit(self, X, y, sample_weight=None):
        self.mo_ = MultiOutputRegressor(self.model, n_jobs=1)
        if sample_weight is not None:
            self.mo_.fit(X, y, sample_weight=sample_weight)
        else:
            self.mo_.fit(X, y)
        return self

    def predict(self, X):
        return self.mo_.predict(X)


GRIDS = {
    "rf": {"model__max_depth": [4, 6], "model__n_estimators": [150, 250]},
    "xgb": {"model__max_depth": [3, 5], "model__learning_rate": [0.03, 0.08],
            "model__n_estimators": [150, 250]},
    "lgbm": {"model__max_depth": [3, 5], "model__learning_rate": [0.03, 0.08],
             "model__n_estimators": [150, 250]},
}


def run_grid_search(reg_names, X, Y, tc, rs, folds=3, n_jobs=2):
    out = {}
    tscv = TimeSeriesSplit(n_splits=folds)
    for name in reg_names:
        base = reg_factory(name, tc, rs)
        if base is None:
            continue
        gs = GridSearchCV(_MO(model=base), GRIDS[name], cv=tscv,
                          scoring="neg_mean_squared_error", n_jobs=n_jobs, refit=True)
        gs.fit(X, Y)
        _strip_feature_names(gs.best_estimator_)
        out[name] = {"best_params": gs.best_params_,
                     "best_cv_neg_mse": float(gs.best_score_),
                     "all": [{k: float(v) for k, v in r.items()}
                             for r in gs.cv_results_["params"]]}
    return out


# =============================================================================
# 6. Self-correction loop (the "punish & rectify" mechanism)
# =============================================================================

def fit_self_correcting(model_name, Xtr, Ytr, Xva, Yva, cfg, rs):
    pip, deadband = cfg["pip_size"], cfg["pip_deadband"]
    w_pen, stages = cfg["correction_w_pen"], cfg["correction_stages"]
    tc = cfg["trees"]

    def factory(n_est=None):
        tc2 = dict(tc)
        if n_est:
            tc2["n_estimators"] = n_est
        # MultiOutputRegressor: fits one model per output -> works for LGBM too
        return MultiOutputRegressor(reg_factory(model_name, tc2, rs, n_jobs=1),
                                    n_jobs=-1)

    base = factory(tc["n_estimators"])
    base.fit(Xtr, Ytr)
    _strip_feature_names(base)
    pred_tr, pred_va = base.predict(Xtr), base.predict(Xva)
    best = deadband_loss(Yva, pred_va, pip, deadband)
    models = [base]
    hist = [dict(stage=0, val_deadband_loss=best, models=1)]
    for k in range(1, stages + 1):
        res = Ytr - pred_tr
        w = np.ones(len(Ytr))
        w[np.abs(res).max(axis=1) / pip > deadband] = w_pen
        corr = factory(max(60, int(tc["n_estimators"] * 0.5)))
        corr.fit(Xtr, res, sample_weight=w)
        _strip_feature_names(corr)
        pred_tr = pred_tr + corr.predict(Xtr)
        pred_va = pred_va + corr.predict(Xva)
        vloss = deadband_loss(Yva, pred_va, pip, deadband)
        if vloss < best * (1 - 1e-4):
            models.append(corr)
            best = vloss
            hist.append(dict(stage=k, val_deadband_loss=best, models=len(models)))
        else:
            break
    return {"models": models, "history": hist, "model_name": model_name}


def predict_self_correcting(fitted, X):
    preds = None
    for m in fitted["models"]:
        p = m.predict(X)
        preds = p if preds is None else preds + p
    return preds


def fit_ensemble(reg_names, Xtr, Ytr, Xva, Yva, cfg, rs, top_k=2):
    fitted, val_loss = {}, {}
    for name in reg_names:
        f = fit_self_correcting(name, Xtr, Ytr, Xva, Yva, cfg, rs)
        fitted[name] = f
        val_loss[name] = f["history"][-1]["val_deadband_loss"]
    order = sorted(val_loss, key=val_loss.get)
    top = order[:top_k]
    inv = {n: 1.0 / max(val_loss[n], 1e-9) for n in top}
    tot = sum(inv.values())
    weights = {n: inv[n] / tot for n in top}

    def predict(X):
        return sum(weights[n] * predict_self_correcting(fitted[n], X) for n in top)

    return {"predict": predict, "fitted": fitted, "val_loss": val_loss,
            "weights": weights, "top": top}


def fit_direction(reg_names, Xtr, ytr, Xva, yva, cfg, rs):
    tc = cfg["trees"]
    results = {}
    for name in reg_names:
        clf = clf_factory(name, tc, rs)
        clf.fit(Xtr, ytr)
        _strip_feature_names(clf)
        results[name] = {"accuracy": float(accuracy_score(yva, clf.predict(Xva))),
                         "clf": clf}
    best = max(results, key=lambda n: results[n]["accuracy"])
    return results, best


# =============================================================================
# 7. Deep sequence models (optional, if torch is available)
# =============================================================================

class PipLoss(nn.Module):
    def __init__(self, pip, deadband):
        super().__init__()
        self.pip, self.deadband = pip, deadband

    def forward(self, yhat, y, scale):
        e = (yhat - y) * scale.unsqueeze(1) / self.pip
        a = e.abs()
        return torch.where(a <= self.deadband, torch.zeros_like(a),
                           (a - self.deadband) ** 2).mean()


class SeqNet(nn.Module):
    def __init__(self, arch, n_feat, hidden, n_out, dropout=0.1):
        super().__init__()
        self.arch, self.hidden = arch, hidden
        if arch in ("LSTM", "GRU"):
            cls = nn.LSTM if arch == "LSTM" else nn.GRU
            self.enc = cls(n_feat, hidden, num_layers=2, batch_first=True, dropout=dropout)
        elif arch == "CNN-LSTM":
            self.conv = nn.Sequential(nn.Conv1d(n_feat, 32, 3, padding=1), nn.ReLU(),
                                      nn.Conv1d(32, 32, 3, padding=1), nn.ReLU())
            self.enc = nn.LSTM(32, hidden, num_layers=1, batch_first=True)
        elif arch == "Transformer":
            self.embed = nn.Linear(n_feat, hidden)
            layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=4,
                                               dim_feedforward=hidden * 2,
                                               dropout=dropout, batch_first=True)
            self.tf = nn.TransformerEncoder(layer, num_layers=2)
        elif arch == "Attention-LSTM":
            self.enc = nn.LSTM(n_feat, hidden, num_layers=1, batch_first=True)
            self.attn = nn.Linear(hidden, 1)
        else:
            raise ValueError("unknown arch %s" % arch)
        self.head = nn.Linear(hidden, n_out)
        pe = torch.zeros(512, hidden)
        pos = torch.arange(0, 512, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, hidden, 2).float() * (-math.log(10000.0) / hidden))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pos", pe.unsqueeze(0))

    def forward(self, x):
        if self.arch in ("LSTM", "GRU"):
            out, _ = self.enc(x)
            return self.head(out[:, -1, :])
        if self.arch == "CNN-LSTM":
            x = self.conv(x.transpose(1, 2)).transpose(1, 2)
            out, _ = self.enc(x)
            return self.head(out[:, -1, :])
        if self.arch == "Transformer":
            x = self.embed(x) + self.pos[:, :x.size(1)]
            return self.head(self.tf(x)[:, -1, :])
        if self.arch == "Attention-LSTM":
            out, _ = self.enc(x)
            w = torch.softmax(self.attn(out).squeeze(-1), dim=1)
            return self.head((out * w.unsqueeze(-1)).sum(dim=1))
        raise ValueError(self.arch)


def build_sequences(X, idxs, seq_len):
    xs = []
    for i in idxs:
        start = max(0, i - seq_len + 1)
        block = X[start:i + 1]
        if len(block) < seq_len:
            block = np.vstack([np.zeros((seq_len - len(block), X.shape[1])), block])
        xs.append(block)
    return np.stack(xs).astype(np.float32)


def train_seq_model(arch, X, Y, idxs_tr, idxs_va, scale, cfg, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dl_cfg, pip, db = cfg["dl"], cfg["pip_size"], cfg["pip_deadband"]
    seq_len, n_out = dl_cfg["seq_len"], Y.shape[1]
    scaler = {"mean": X[idxs_tr].mean(axis=0), "std": X[idxs_tr].std(axis=0) + 1e-8}

    def norm(arr):
        return (arr - scaler["mean"]) / scaler["std"]

    Xtr_s = build_sequences(norm(X), idxs_tr, seq_len)
    Xva_s = build_sequences(norm(X), idxs_va, seq_len)
    ytr = Y[idxs_tr].astype(np.float32)
    yva = Y[idxs_va].astype(np.float32)
    str_arr = scale[idxs_tr].astype(np.float32)
    sva_arr = scale[idxs_va].astype(np.float32)

    best = None
    for lr in [dl_cfg["lr"], dl_cfg["lr"] / 2]:
        for hid in [dl_cfg["hidden"], max(16, dl_cfg["hidden"] // 2)]:
            torch.manual_seed(seed)
            model = SeqNet(arch, X.shape[1], hid, n_out)
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            loss_fn = PipLoss(pip, db)
            n, bs = len(Xtr_s), dl_cfg["batch"]
            best_val, patience, best_state = 1e18, 0, None
            for ep in range(dl_cfg["epochs"]):
                model.train()
                perm = torch.randperm(n)
                for b in range(0, n, bs):
                    idx = perm[b:b + bs]
                    opt.zero_grad()
                    loss = loss_fn(model(torch.from_numpy(Xtr_s[idx])),
                                   torch.from_numpy(ytr[idx]),
                                   torch.from_numpy(str_arr[idx]))
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    vloss = float(loss_fn(model(torch.from_numpy(Xva_s)),
                                          torch.from_numpy(yva),
                                          torch.from_numpy(sva_arr)).item())
                if vloss < best_val:
                    best_val, patience = vloss, 0
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                else:
                    patience += 1
                    if patience >= dl_cfg["early_stop"]:
                        break
            if best is None or best_val < best["val_loss"]:
                best = {"arch": arch, "lr": lr, "hidden": hid,
                        "val_loss": best_val, "state": best_state}
    return best


# =============================================================================
# 8. Walk-forward driver (separate splits for 1D/dir and 4H tasks)
# =============================================================================

def run_walk_forward(X, targets, cfg, args, reg_names):
    n = len(targets)
    slots = np.stack(targets["slots"].values)             # (n,6,3)
    slots_ok = ~np.isnan(slots).any(axis=(1, 2))          # days with all 6 4H bars
    h4_rows = np.flatnonzero(slots_ok)

    Y1d = targets[["o1r", "h1r", "l1r", "c1r"]].values
    Y4h = slots.reshape(n, N_H4_TARGETS)
    slots_abs = np.stack(targets["slots_abs"].values)     # (n,6,4)
    Ydir = targets["dir_day"].values
    opens = targets["o1"].values                          # day d+1 open
    closes0 = targets["close0"].values                    # day d close
    dates = targets["target_day"].values

    # task splits -------------------------------------------------------------
    t0_1d = int(n * cfg["train_ratio"])
    test_1d_all = list(range(t0_1d, n))
    t0_4h = int(h4_rows[int(len(h4_rows) * cfg["train_ratio"])]) if len(h4_rows) else None
    test_4h_all = [r for r in h4_rows if t0_4h is not None and r >= t0_4h]

    test_idx = sorted(set(test_1d_all) | set(test_4h_all))
    if args.limit_test:
        test_idx = test_idx[-args.limit_test:]

    # ---- grid search on initial training windows ------------------------------
    grid_results = {}
    if not args.no_grid:
        LOG.info("Grid search (TimeSeriesSplit x%d) on first %d rows ...",
                 args.grid_folds, t0_1d)
        grid_results["1d"] = run_grid_search(reg_names, X.iloc[:t0_1d].values,
                                             Y1d[:t0_1d], cfg["trees"], args.seed,
                                             folds=args.grid_folds)
        if len(h4_rows):
            h4tr = h4_rows[:int(len(h4_rows) * cfg["train_ratio"])]
            grid_results["4h"] = run_grid_search(reg_names, X.iloc[h4tr].values,
                                                 Y4h[h4tr], cfg["trees"], args.seed,
                                                 folds=args.grid_folds)

    # ---- deep models on initial windows (comparison, logged only) -------------
    dl_info = {}
    use_dl = (cfg["models"].get("dl", "auto") in (True, "auto")) and HAS_TORCH
    if use_dl and not args.no_dl:
        arch = cfg["dl"]["arch"]
        tr1 = list(range(t0_1d))
        nv = max(1, int(len(tr1) * cfg["val_ratio"]))
        t1 = time.time()
        r1 = train_seq_model(arch, X.values, Y1d, tr1[:-nv], tr1[-nv:], closes0,
                             cfg, args.seed)
        dl_info["1d"] = {k: r1[k] for k in ("arch", "lr", "hidden", "val_loss")}
        if len(h4_rows):
            tr4 = h4_rows[:int(len(h4_rows) * cfg["train_ratio"])]
            nv4 = max(1, int(len(tr4) * cfg["val_ratio"]))
            r4 = train_seq_model(arch, X.values, Y4h, tr4[:-nv4], tr4[-nv4:],
                                 opens, cfg, args.seed)
            dl_info["4h"] = {k: r4[k] for k in ("arch", "lr", "hidden", "val_loss")}
        dl_info["trained"] = True
        LOG.info("DL done in %.0fs: 1D val=%.4f 4H val=%s", time.time() - t1,
                 dl_info["1d"]["val_loss"],
                 dl_info.get("4h", {}).get("val_loss"))

    # ---- walk-forward ----------------------------------------------------------
    pred_rows, refit_log = [], []
    cur1 = None      # 1D + direction model
    cur4 = None      # 4H model
    t_start = time.time()

    def refit_1d(at_row):
        train_rows = list(range(at_row))
        nv = max(1, int(len(train_rows) * cfg["val_ratio"]))
        tr, va = train_rows[:-nv], train_rows[-nv:]
        e1 = fit_ensemble(reg_names, X.iloc[tr].values, Y1d[tr],
                          X.iloc[va].values, Y1d[va], cfg, args.seed)
        dres, dbest = fit_direction(reg_names, X.iloc[tr].values, Ydir[tr],
                                    X.iloc[va].values, Ydir[va], cfg, args.seed)
        return {"1d": e1, "dir": dres, "dir_best": dbest,
                "fitted_at": at_row, "train_rows": len(train_rows)}

    def refit_4h(at_row):
        rows = [r for r in h4_rows if r < at_row]
        nv = max(1, int(len(rows) * cfg["val_ratio"]))
        tr, va = rows[:-nv], rows[-nv:]
        e4 = fit_ensemble(reg_names, X.iloc[tr].values, Y4h[tr],
                          X.iloc[va].values, Y4h[va], cfg, args.seed)
        return {"4h": e4, "fitted_at": at_row, "train_rows": len(rows)}

    for k, r in enumerate(test_idx):
        if cur1 is None or (r - cur1["fitted_at"]) >= cfg["retrain_days"]:
            cur1 = refit_1d(r)
        if t0_4h is not None and r >= t0_4h and \
                (cur4 is None or (r - cur4["fitted_at"]) >= cfg["retrain_days"]):
            cur4 = refit_4h(r)
            refit_log.append(dict(task="4h", refit_at_row=r,
                                  date=str(pd.Timestamp(dates[r - 1]).date()),
                                  train_rows=cur4["train_rows"],
                                  val_loss=cur4["4h"]["val_loss"]))
        if cur1["fitted_at"] == r:
            refit_log.append(dict(task="1d+dir", refit_at_row=r,
                                  date=str(pd.Timestamp(dates[r - 1]).date()),
                                  train_rows=cur1["train_rows"],
                                  dir_best=cur1["dir_best"],
                                  val_loss_1d=cur1["1d"]["val_loss"]))
            LOG.info("refit @ row %d (%s) dir_best=%s elapsed=%.0fs",
                     r, pd.Timestamp(dates[r - 1]).date(), cur1["dir_best"],
                     time.time() - t_start)

        xr = X.iloc[[r]].values
        p1d = cur1["1d"]["predict"](xr)[0]
        o1p = closes0[r] * (1 + p1d[0])
        h1p = o1p * (1 + p1d[1])
        l1p = o1p * (1 + p1d[2])
        c1p = o1p * (1 + p1d[3])

        # 4H: predict only when the 4H model exists for this day (test region)
        if cur4 is not None and r >= t0_4h:
            p4h = cur4["4h"]["predict"](xr).reshape(N_SLOTS, 3)
            slot_preds, prev_c = [], o1p
            for s in range(N_SLOTS):
                hk = prev_c * (1 + p4h[s, 0])
                lk = prev_c * (1 + p4h[s, 1])
                ck = prev_c * (1 + p4h[s, 2])
                slot_preds.append([prev_c, hk, lk, ck])
                prev_c = ck
            slot_dir_p = [1 if s[3] > s[0] else 0 for s in slot_preds]
        else:
            slot_preds, slot_dir_p = None, None

        dprobs = {name: float(info["clf"].predict_proba(xr)[0][1])
                  for name, info in cur1["dir"].items()}
        best_dir = cur1["dir_best"]
        dirp = 1 if dprobs[best_dir] >= 0.5 else 0
        dirp_derived = 1 if c1p > o1p else 0

        pred_rows.append(dict(
            day0=str(pd.Timestamp(dates[r - 1]).date()),
            target_day=str(pd.Timestamp(dates[r]).date()),
            o1=float(opens[r]), h1=float(Y1d[r, 1] * opens[r] + opens[r]),
            l1=float(Y1d[r, 2] * opens[r] + opens[r]),
            c1=float(Y1d[r, 3] * opens[r] + opens[r]),
            o1p=float(o1p), h1p=float(h1p), l1p=float(l1p), c1p=float(c1p),
            dir_act=int(Ydir[r]), dir_pred=dirp,
            dir_pred_prob=dprobs[best_dir], dir_derived=dirp_derived,
            slot_act=[list(s) for s in slots_abs[r]] if slots_ok[r] else None,
            slot_pred=slot_preds,
            slot_dir_act=None if (not slots_ok[r]) else [
                None if np.isnan(s[3]) else int(s[3] > s[0]) for s in slots_abs[r]],
            slot_dir_pred=slot_dir_p,
            fitted_at_row=cur1["fitted_at"], dir_model=best_dir,
            dprobs={k: round(v, 4) for k, v in dprobs.items()}))
        if (k + 1) % 100 == 0:
            LOG.info("walk-forward %d/%d ...", k + 1, len(test_idx))

    return pd.DataFrame(pred_rows), grid_results, refit_log, dl_info


# =============================================================================
# 9. Metrics + outputs
# =============================================================================

def compute_metrics(pred_df, cfg):
    pip = cfg["pip_size"]
    m = {"pip_size": pip, "n_days": len(pred_df)}
    per_field, all_errs = {}, []
    for field, pred in [("o1", "o1p"), ("h1", "h1p"), ("l1", "l1p"), ("c1", "c1p")]:
        err = (pred_df[pred].values - pred_df[field].values) / pip
        all_errs.append(err)
        per_field[field] = dict(
            mae=float(np.mean(np.abs(err))), rmse=float(np.sqrt(np.mean(err ** 2))),
            within_2pips=float(np.mean(np.abs(err) <= 2.0)),
            within_4pips=float(np.mean(np.abs(err) <= 4.0)))
    m["1d_ohlc"] = per_field
    all_e = np.concatenate(all_errs)
    m["1d_all_mae_pips"] = float(np.mean(np.abs(all_e)))
    m["1d_all_within_2pips"] = float(np.mean(np.abs(all_e) <= 2.0))

    acc_clf = float(accuracy_score(pred_df["dir_act"], pred_df["dir_pred"]))
    acc_der = float(accuracy_score(pred_df["dir_act"], pred_df["dir_derived"]))
    m["direction"] = dict(
        accuracy_classifier=acc_clf, accuracy_derived=acc_der,
        cm=confusion_matrix(pred_df["dir_act"], pred_df["dir_pred"]).tolist())
    prob = pred_df["dir_pred_prob"].values
    conf = np.abs(prob - 0.5)
    for th in [0.05, 0.15, 0.30]:
        mask = conf >= th
        if mask.sum() >= 20:
            m["direction"]["acc_conf_%.2f" % th] = dict(
                n=int(mask.sum()),
                accuracy=float(accuracy_score(pred_df["dir_act"].values[mask],
                                              pred_df["dir_pred"].values[mask])))

    slot_errs = {s: [] for s in range(N_SLOTS)}
    slot_dir_rows = []
    for _, row in pred_df.iterrows():
        if row["slot_pred"] is None or row["slot_act"] is None:
            continue
        act = np.asarray(row["slot_act"])
        prd = np.asarray(row["slot_pred"])
        for s in range(N_SLOTS):
            a, p = act[s], prd[s]
            if not np.isnan(a).any():
                for j in range(1, 4):
                    slot_errs[s].append((p[j] - a[j]) / pip)
        if row["slot_dir_pred"] is not None and row["slot_dir_act"] is not None:
            for s in range(N_SLOTS):
                da, dp = row["slot_dir_act"][s], row["slot_dir_pred"][s]
                if da is not None:
                    slot_dir_rows.append((da, dp))
    m["4h"] = {}
    all4 = []
    for s in range(N_SLOTS):
        e = np.asarray(slot_errs[s])
        all4.append(e)
        m["4h"]["slot_%d" % s] = dict(
            n=int(len(e)),
            mae=float(np.mean(np.abs(e))) if len(e) else None,
            within_2pips=float(np.mean(np.abs(e) <= 2.0)) if len(e) else None)
    e4 = np.concatenate(all4) if all4 else np.array([])
    m["4h"]["all_mae_pips"] = float(np.mean(np.abs(e4))) if len(e4) else None
    m["4h"]["all_rmse_pips"] = float(np.sqrt(np.mean(e4 ** 2))) if len(e4) else None
    m["4h"]["all_within_2pips"] = float(np.mean(np.abs(e4) <= 2.0)) if len(e4) else None
    if slot_dir_rows:
        sd = np.asarray(slot_dir_rows)
        m["4h"]["slot_direction_accuracy"] = float(
            accuracy_score(sd[:, 0], sd[:, 1]))
    return m


def plot_outputs(pred_df, metrics, out_dir, cfg):
    charts = out_dir / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    pip = cfg["pip_size"]

    tail = pred_df.tail(60).copy()
    fig, ax = plt.subplots(figsize=(14, 6))
    for _, r in tail.iterrows():
        td = pd.Timestamp(r["target_day"])
        o, h, l, c = r["o1"], r["h1"], r["l1"], r["c1"]
        color = "#2ecc71" if c >= o else "#e74c3c"
        ax.plot([td, td], [l, h], color=color, lw=1)
        ax.add_patch(plt.Rectangle((td - dt.timedelta(hours=6), min(o, c)),
                                   dt.timedelta(hours=12), max(abs(c - o), 1e-6),
                                   color=color, alpha=0.9))
        ax.plot([td + pd.Timedelta(hours=10), td + pd.Timedelta(hours=10)],
                [r["l1p"], r["h1p"]], color="blue", lw=1.2, ls="--")
        ax.plot([td + pd.Timedelta(hours=10)], [r["c1p"]], marker="o", color="blue", ms=3)
    ax.set_title("Daily candles (actual) + predicted high-low band (blue dashed) — last 60 test days")
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(charts / "1d_candles_predictions.png", dpi=110)
    plt.close(fig)

    errs = np.concatenate([(pred_df[p] - pred_df[f]) / pip
                           for f, p in [("o1", "o1p"), ("h1", "h1p"),
                                        ("l1", "l1p"), ("c1", "c1p")]])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(errs, bins=80, color="steelblue")
    ax.axvline(-2, color="red", ls="--")
    ax.axvline(2, color="red", ls="--", label="2-pip deadband")
    ax.set_title("1D OHLC prediction error distribution (pips)")
    ax.legend()
    fig.tight_layout(); fig.savefig(charts / "error_hist_1d.png", dpi=110); plt.close(fig)

    cm = np.asarray(metrics["direction"]["cm"])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["down", "up"]); ax.set_yticklabels(["down", "up"])
    ax.set_xlabel("predicted"); ax.set_ylabel("actual")
    ax.set_title("Direction confusion (test)")
    fig.tight_layout(); fig.savefig(charts / "direction_confusion.png", dpi=110); plt.close(fig)

    d = pred_df.copy()
    d["acc"] = (d["dir_pred"] == d["dir_act"]).astype(float)
    d["c1err"] = (d["c1p"] - d["c1"]).abs() / pip
    fig, ax1 = plt.subplots(figsize=(12, 4.5))
    ax1.plot(pd.to_datetime(d["target_day"]), d["acc"].rolling(50).mean(),
             color="green", label="rolling dir accuracy (50d)")
    ax1.axhline(0.5, color="gray", ls=":")
    ax1.set_ylim(0.2, 1.0); ax1.set_ylabel("accuracy")
    ax1.legend(loc="upper left")
    ax2 = ax1.twinx()
    ax2.plot(pd.to_datetime(d["target_day"]), d["c1err"].rolling(50).mean(),
             color="steelblue", label="rolling |c1 error| pips")
    ax2.set_ylabel("pips"); ax2.legend(loc="upper right")
    ax1.set_title("Walk-forward: rolling direction accuracy + close error")
    fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(charts / "walkforward_quality.png", dpi=110); plt.close(fig)


def write_outputs(sym, run_id, out_dir, cfg, args, metrics, pred_df, grid_results,
                  refit_log, dl_info):
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(symbol=sym, phase="1", run_id=run_id,
                generated_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                args=vars(args))
    with open(out_dir / "config.json", "w") as f:
        json.dump({"meta": meta, "config": cfg}, f, indent=2, default=str)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"meta": meta, "metrics": metrics, "grid_results": grid_results,
                   "refit_log": refit_log, "dl": dl_info}, f, indent=2, default=str)

    rows1 = []
    for _, r in pred_df.iterrows():
        rows1.append(dict(
            day0=r["day0"], target_day=r["target_day"],
            o1=r["o1"], h1=r["h1"], l1=r["l1"], c1=r["c1"],
            o1p=round(r["o1p"], 5), h1p=round(r["h1p"], 5),
            l1p=round(r["l1p"], 5), c1p=round(r["c1p"], 5),
            err_o1_pips=round((r["o1p"] - r["o1"]) / cfg["pip_size"], 2),
            err_h1_pips=round((r["h1p"] - r["h1"]) / cfg["pip_size"], 2),
            err_l1_pips=round((r["l1p"] - r["l1"]) / cfg["pip_size"], 2),
            err_c1_pips=round((r["c1p"] - r["c1"]) / cfg["pip_size"], 2),
            dir_act=r["dir_act"], dir_pred=r["dir_pred"],
            dir_prob=round(r["dir_pred_prob"], 4), dir_derived=r["dir_derived"],
            dir_model=r["dir_model"], fitted_at_row=r["fitted_at_row"]))
    pd.DataFrame(rows1).to_csv(out_dir / "predictions_1d.csv", index=False)

    rows4 = []
    for _, r in pred_df.iterrows():
        if r["slot_pred"] is None:
            continue
        for s in range(N_SLOTS):
            a, p = r["slot_act"][s], r["slot_pred"][s]
            nan = np.isnan(a).any()
            rows4.append(dict(
                target_day=r["target_day"], slot=s,
                act_open=None if nan else round(a[0], 5),
                act_high=None if nan else round(a[1], 5),
                act_low=None if nan else round(a[2], 5),
                act_close=None if nan else round(a[3], 5),
                pred_open=round(p[0], 5), pred_high=round(p[1], 5),
                pred_low=round(p[2], 5), pred_close=round(p[3], 5),
                err_high_pips=None if nan else round((p[1] - a[1]) / cfg["pip_size"], 2),
                err_low_pips=None if nan else round((p[2] - a[2]) / cfg["pip_size"], 2),
                err_close_pips=None if nan else round((p[3] - a[3]) / cfg["pip_size"], 2),
                dir_act=r["slot_dir_act"][s] if r["slot_dir_act"] else None,
                dir_pred=r["slot_dir_pred"][s] if r["slot_dir_pred"] else None))
    pd.DataFrame(rows4).to_csv(out_dir / "predictions_4h.csv", index=False)

    md = ["# Phase 1 report — %s (run %s)\n" % (sym, run_id),
          "- Generated: %s" % meta["generated_at"],
          "- Test days (walk-forward OOS): %d" % metrics["n_days"],
          "- Retrain cadence: %d trading days (weekly=5)" % cfg["retrain_days"], "",
          "## 1D OHLC error (pips)",
          "| field | MAE | RMSE | <=2 pips | <=4 pips |", "|---|---|---|---|---|"]
    for f, d in metrics["1d_ohlc"].items():
        md.append("| %s | %.2f | %.2f | %.1f%% | %.1f%% |" % (
            f, d["mae"], d["rmse"], d["within_2pips"] * 100, d["within_4pips"] * 100))
    md += ["", "## Direction",
           "- classifier accuracy: **%.1f%%**" % (metrics["direction"]["accuracy_classifier"] * 100),
           "- derived-from-OHLC accuracy: **%.1f%%**" % (metrics["direction"]["accuracy_derived"] * 100),
           "- confusion matrix: %s" % metrics["direction"]["cm"], "",
           "## 4H bars (pips)", "| slot | n | MAE | <=2 pips |", "|---|---|---|---|"]
    for s in range(N_SLOTS):
        d = metrics["4h"]["slot_%d" % s]
        md.append("| %d | %d | %.2f | %.1f%% |" % (s, d["n"], d["mae"] or 0,
                                                   (d["within_2pips"] or 0) * 100))
    md.append("| all | - | %.2f | %.1f%% |" % (metrics["4h"]["all_mae_pips"] or 0,
                                               (metrics["4h"]["all_within_2pips"] or 0) * 100))
    if "slot_direction_accuracy" in metrics["4h"]:
        md.append("| slot direction acc | - | %.1f%% | - |" % (
            metrics["4h"]["slot_direction_accuracy"] * 100))
    md += ["", "## Grid search (best per task)", "```"]
    md.append(json.dumps(grid_results, indent=1, default=str))
    md += ["```", "", "## Last refits", "```"]
    md.append(json.dumps(refit_log[-15:], indent=1, default=str))
    md += ["```", ""]
    (out_dir / "model_report.md").write_text("\n".join(md), encoding="utf-8")

    latest = {"symbol": sym, "phase": "1", "latest_run": run_id, "path": str(out_dir)}
    (out_dir.parent / "latest.json").write_text(json.dumps(latest, indent=2), encoding="utf-8")
    LOG.info("Outputs written to %s", out_dir)


# =============================================================================
# 10. Main
# =============================================================================

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Phase 1 — next-day OHLC/4H/direction prediction")
    p.add_argument("--symbols", nargs="+", default=None)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--refit-days", type=int, default=None)
    p.add_argument("--limit-test", type=int, default=None)
    p.add_argument("--no-grid", action="store_true")
    p.add_argument("--no-dl", action="store_true")
    p.add_argument("--models", default=None,
                   help="comma list of tree models to use, e.g. --models rf,xgb,lgbm "
                        "(default: all available)")
    p.add_argument("--grid-folds", type=int, default=3,
                   help="TimeSeriesSplit folds for GridSearchCV (lower = faster)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    if not HAS_SKLEARN:
        LOG.error("scikit-learn is required:  pip install scikit-learn")
        return 1

    if args.models:
        allowed = args.models.split(",")
        for sym in ["x"]:  # just validate names
            pass
        _valid = {"rf", "xgb", "lgbm"}
        bad = [m for m in allowed if m not in _valid]
        if bad:
            LOG.error("unknown model(s): %s (valid: rf, xgb, lgbm)", bad)
            return 1
    _MODEL_OVERRIDE = set(args.models.split(",")) if args.models else None

    if not args.symbols:
        args.symbols = sorted([d.name for d in DEFAULT_INPUT.iterdir() if d.is_dir()])
    if not args.symbols:
        LOG.error("No symbol folders found under %s", DEFAULT_INPUT)
        return 1

    for sym in args.symbols:
        LOG.info("=" * 70)
        LOG.info("SYMBOL %s", sym)
        cfg = load_asset_config(sym)
        if args.refit_days:
            cfg["retrain_days"] = args.refit_days
        sym_dir = DEFAULT_INPUT / sym
        if not sym_dir.is_dir():
            LOG.warning("input/%s missing - skipped", sym)
            continue

        d1 = load_csv(sym_dir / f"{sym}_1D.csv")
        h4 = load_csv(sym_dir / f"{sym}_4H.csv")
        w1 = load_csv(sym_dir / f"{sym}_1W.csv")
        LOG.info("loaded: 1D=%d 4H=%d 1W=%d", len(d1), len(h4), len(w1))

        X, targets = build_dataset(d1, h4, w1)
        X = X.iloc[:len(targets)].reset_index(drop=True)
        n = len(targets)
        slots_ok = ~np.isnan(np.stack(targets["slots"].values)).any(axis=(1, 2))
        LOG.info("days: %d | with all 6 4H slots: %d (4H era starts %.4s)",
                 n, int(slots_ok.sum()), targets.loc[slots_ok, "target_day"].iloc[0])

        reg_names = available_reg_names(cfg)
        if _MODEL_OVERRIDE:
            reg_names = [m for m in reg_names if m in _MODEL_OVERRIDE]
        if not reg_names:
            LOG.warning("no tree models available - falling back to RandomForest")
            reg_names = ["rf"]
        LOG.info("tree models: %s | torch=%s", reg_names, HAS_TORCH)

        run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(args.out) / sym / run_id

        pred_df, grid_results, refit_log, dl_info = run_walk_forward(
            X, targets, cfg, args, reg_names)
        if len(pred_df) == 0:
            LOG.warning("no test predictions produced for %s", sym)
            continue
        metrics = compute_metrics(pred_df, cfg)
        plot_outputs(pred_df, metrics, out_dir, cfg)
        write_outputs(sym, run_id, out_dir, cfg, args, metrics, pred_df,
                      grid_results, refit_log, dl_info)

        LOG.info("---- %s results ----", sym)
        m1 = metrics["1d_ohlc"]
        LOG.info("1D MAE pips: o=%.2f h=%.2f l=%.2f c=%.2f | all within2p=%.1f%%",
                 m1["o1"]["mae"], m1["h1"]["mae"], m1["l1"]["mae"],
                 m1["c1"]["mae"], metrics["1d_all_within_2pips"] * 100)
        LOG.info("4H all MAE pips: %.2f | within2p=%.1f%%",
                 metrics["4h"]["all_mae_pips"] or 0,
                 (metrics["4h"]["all_within_2pips"] or 0) * 100)
        LOG.info("Direction: classifier=%.1f%% derived=%.1f%%",
                 metrics["direction"]["accuracy_classifier"] * 100,
                 metrics["direction"]["accuracy_derived"] * 100)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    sys.exit(main())
