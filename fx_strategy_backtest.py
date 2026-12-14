"""
Backtest of FX strategies from Kakushadze & Serur (2018) "151 Trading Strategies", Section 8.

Strategies tested individually, then in all 2/3/4-way equal-weighted combinations:
  1. HP-filtered moving-average trend (sec 8.1)
  2. High-minus-low cross-sectional carry (sec 8.2.1)
  3. Dollar carry (sec 8.3)
  4. Cross-sectional price momentum (sec 8.1 / 8.4)

Data: monthly spot FX from Yahoo Finance for G10 vs USD.
Carry proxy: static period-average short rates per currency (listed below).
This is a didactic backtest - not a production system. See notes at bottom.

Requires: pip install yfinance pandas numpy statsmodels
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.tsa.filters.hp_filter import hpfilter

warnings.filterwarnings("ignore")

# ---------- config ----------
START = "2010-01-01"
END   = "2024-12-31"
PAIRS = {
    # ticker : (currency code, quote convention)
    # Yahoo quotes XXXUSD=X as "USD per 1 XXX" for EUR, GBP, AUD, NZD
    # and USDXXX=X as "XXX per 1 USD" for JPY, CAD, CHF
    "EURUSD=X": ("EUR", "FOR_IN_USD"),
    "GBPUSD=X": ("GBP", "FOR_IN_USD"),
    "AUDUSD=X": ("AUD", "FOR_IN_USD"),
    "NZDUSD=X": ("NZD", "FOR_IN_USD"),
    "USDJPY=X": ("JPY", "USD_IN_FOR"),
    "USDCAD=X": ("CAD", "USD_IN_FOR"),
    "USDCHF=X": ("CHF", "USD_IN_FOR"),
}
# Approx period-average short policy rates (annual, %). Static - a real
# backtest would use time-varying 1M rates. These are rough and only steer
# the carry ranking; they do not drive momentum / trend.
AVG_SHORT_RATES = {
    "USD": 1.00, "EUR": 0.25, "GBP": 1.00, "JPY": -0.05,
    "AUD": 2.25, "NZD": 2.25, "CAD": 1.25, "CHF": -0.25,
}
HP_LAMBDA = 14400      # monthly data: 100 * 12^2
MA_SHORT  = 3
MA_LONG   = 12
MOM_LOOKBACK = 12      # months
MOM_SKIP     = 1       # 12-1 momentum
TOP_BOT_FRAC = 1 / 3   # top/bottom third per paper's quantile guidance

# ---------- data ----------
def load_fx() -> pd.DataFrame:
    """Return monthly log-return DataFrame indexed by month-end, columns=currency codes.
    All returns expressed as 'long foreign vs USD' (positive = foreign appreciates)."""
    raw = yf.download(list(PAIRS.keys()), start=START, end=END,
                      progress=False, auto_adjust=False)["Close"]
    monthly = raw.resample("ME").last().dropna(how="all")
    rets = {}
    for ticker, (ccy, conv) in PAIRS.items():
        px = monthly[ticker].dropna()
        logret = np.log(px / px.shift(1))
        if conv == "USD_IN_FOR":   # invert so positive = foreign appreciates
            logret = -logret
        rets[ccy] = logret
    return pd.DataFrame(rets).dropna(how="all")

def monthly_spot_levels(returns: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct a 'foreign in USD' price series from log returns, base = 1."""
    return np.exp(returns.fillna(0).cumsum())

# ---------- signals ----------
def hp_ma_signal(spot: pd.DataFrame) -> pd.DataFrame:
    """+1/-1 per currency from HP-filtered MA crossover. Applied per-column."""
    sig = pd.DataFrame(index=spot.index, columns=spot.columns, dtype=float)
    for c in spot.columns:
        s = spot[c].dropna()
        if len(s) < MA_LONG + 24:
            continue
        try:
            _, trend = hpfilter(np.log(s), lamb=HP_LAMBDA)
        except Exception:
            continue
        ma_s = trend.rolling(MA_SHORT).mean()
        ma_l = trend.rolling(MA_LONG).mean()
        sig.loc[s.index, c] = np.sign(ma_s - ma_l)
    return sig.fillna(0)

def carry_hml_signal(returns: pd.DataFrame) -> pd.DataFrame:
    """+1 top third by rate differential vs USD, -1 bottom third, 0 else.
    Static rates => signal is constant through time, varying only by cross-section."""
    diffs = {c: AVG_SHORT_RATES[c] - AVG_SHORT_RATES["USD"] for c in returns.columns}
    diff_s = pd.Series(diffs).sort_values()
    k = max(1, int(round(len(diff_s) * TOP_BOT_FRAC)))
    shorts = diff_s.index[:k]
    longs  = diff_s.index[-k:]
    sig = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)
    sig.loc[:, longs]  =  1.0
    sig.loc[:, shorts] = -1.0
    return sig

def dollar_carry_signal(returns: pd.DataFrame) -> pd.DataFrame:
    """Go long (short) basket of all foreign currencies when avg rate diff > 0 (< 0).
    With static rates reduces to a constant tilt - still useful as a basket proxy."""
    diffs = np.mean([AVG_SHORT_RATES[c] - AVG_SHORT_RATES["USD"]
                     for c in returns.columns])
    s = np.sign(diffs)
    return pd.DataFrame(s, index=returns.index, columns=returns.columns)

def momentum_signal(returns: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional 12-1 momentum: +1 top third, -1 bottom third."""
    cum = returns.fillna(0).rolling(MOM_LOOKBACK).sum().shift(MOM_SKIP)
    sig = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)
    for dt, row in cum.iterrows():
        row = row.dropna()
        if len(row) < 3:
            continue
        k = max(1, int(round(len(row) * TOP_BOT_FRAC)))
        ranked = row.sort_values()
        sig.loc[dt, ranked.index[-k:]] =  1.0
        sig.loc[dt, ranked.index[:k]]  = -1.0
    return sig

# ---------- backtest engine ----------
def backtest(signal: pd.DataFrame, returns: pd.DataFrame,
             cost_bps: float = 2.0) -> pd.Series:
    """Position lagged one month; equal-$ scaled so gross exposure = 1 each month.
    Transaction cost applied on absolute weight change."""
    pos = signal.shift(1).reindex(returns.index).fillna(0)
    gross = pos.abs().sum(axis=1).replace(0, np.nan)
    w = pos.div(gross, axis=0).fillna(0)
    port_ret = (w * returns).sum(axis=1)
    turnover = (w - w.shift(1)).abs().sum(axis=1)
    port_ret = port_ret - turnover * (cost_bps / 10000.0)
    return port_ret.dropna()

@dataclass
class Metrics:
    name: str
    cagr: float
    vol: float
    sharpe: float
    max_dd: float
    hit_rate: float
    n_months: int

    def row(self):
        return [self.name, f"{self.cagr*100:6.2f}%", f"{self.vol*100:6.2f}%",
                f"{self.sharpe:5.2f}", f"{self.max_dd*100:6.2f}%",
                f"{self.hit_rate*100:5.1f}%", self.n_months]

def metrics(name: str, r: pd.Series) -> Metrics:
    r = r.dropna()
    if r.empty or r.std() == 0:
        return Metrics(name, 0, 0, 0, 0, 0, 0)
    ann_ret = r.mean() * 12
    ann_vol = r.std() * np.sqrt(12)
    cagr    = np.exp(ann_ret) - 1
    sharpe  = ann_ret / ann_vol if ann_vol > 0 else 0.0
    equity  = (1 + r).cumprod()
    dd      = (equity / equity.cummax() - 1).min()
    hit     = (r > 0).mean()
    return Metrics(name, cagr, ann_vol, sharpe, dd, hit, len(r))

def print_table(rows, header):
    widths = [max(len(str(x)) for x in [h, *col])
              for h, col in zip(header, zip(*rows))]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*header))
    print("-+-".join("-" * w for w in widths))
    for r in rows:
        print(fmt.format(*[str(x) for x in r]))

# ---------- main ----------
def main():
    print("Loading FX data ...")
    rets = load_fx()
    print(f"  {len(rets)} monthly observations, "
          f"{rets.shape[1]} currencies: {list(rets.columns)}\n")
    spot = monthly_spot_levels(rets)

    signals = {
        "HP-MA trend":   hp_ma_signal(spot),
        "HML carry":     carry_hml_signal(rets),
        "Dollar carry":  dollar_carry_signal(rets),
        "XS momentum":   momentum_signal(rets),
    }

    # (1) individual
    print("=" * 72)
    print("INDIVIDUAL STRATEGIES")
    print("=" * 72)
    series_by_name = {}
    rows = []
    for name, sig in signals.items():
        r = backtest(sig, rets)
        series_by_name[name] = r
        rows.append(metrics(name, r).row())
    header = ["Strategy", "CAGR", "AnnVol", "Sharpe", "MaxDD", "Hit%", "N"]
    print_table(rows, header)

    # (2) combinations - equal weight across constituent monthly returns
    names = list(signals.keys())
    for k in range(2, len(names) + 1):
        print("\n" + "=" * 72)
        print(f"COMBINATIONS OF {k}  (equal-weighted average of constituent returns)")
        print("=" * 72)
        rows = []
        for combo in itertools.combinations(names, k):
            parts = [series_by_name[n] for n in combo]
            combo_ret = pd.concat(parts, axis=1).mean(axis=1)
            rows.append(metrics(" + ".join(combo), combo_ret).row())
        rows.sort(key=lambda r: float(r[3]), reverse=True)   # by Sharpe
        print_table(rows, header)

if __name__ == "__main__":
    main()
