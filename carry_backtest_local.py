"""
carry_backtest_local.py
=======================
FX strategy backtest - Section 8 of Kakushadze & Serur (SSRN-3247865)
using LOCAL data:
  * spot: input/<PAIR>/<PAIR>_1D.csv  (MT5 daily OHLCV)
  * rates: input/rates/rates_3M_wide.csv  (FRED 3M interbank, monthly)

Strategies tested, then combined:
  1. HP-filtered moving-average trend     (sec 8.1)
  2. High-minus-low cross-sectional carry (sec 8.2.1)  <- now time-varying
  3. Dollar carry                         (sec 8.3)    <- now time-varying
  4. Cross-sectional 12-1 price momentum  (sec 8.4)
  5. Momentum + carry combo               (sec 8.4)

Positions are monthly; returns are monthly log returns on each foreign
currency vs USD. Carry signals use time-varying 3M interbank rate
differentials vs USD, fed from FRED.

Requires: pip install pandas numpy statsmodels
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.filters.hp_filter import hpfilter

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input"
RATES_WIDE = INPUT / "rates" / "rates_3M_wide.csv"

# Local pair -> (foreign ccy, convention).  USD is quote on left side => invert.
PAIRS = {
    "EURUSD": ("EUR", "FOR_IN_USD"),
    "GBPUSD": ("GBP", "FOR_IN_USD"),
    "AUDUSD": ("AUD", "FOR_IN_USD"),
    "NZDUSD": ("NZD", "FOR_IN_USD"),
    "USDJPY": ("JPY", "USD_IN_FOR"),
    "USDCAD": ("CAD", "USD_IN_FOR"),
    "USDCHF": ("CHF", "USD_IN_FOR"),
}
# NZDCAD, GBPJPY, EURJPY, AUDJPY are crosses - skipped here because carry vs USD
# is the natural numeraire for sec 8.2-8.4.  They can be reconstructed from the
# majors above and are not needed for the cross-section used by HML carry.

HP_LAMBDA     = 14400     # monthly: 100 * 12^2
MA_SHORT      = 3
MA_LONG       = 12
MOM_LOOKBACK  = 12
MOM_SKIP      = 1
TOP_BOT_FRAC  = 1 / 3
COST_BPS      = 2.0

# ---------- data ----------

def load_fx_monthly() -> pd.DataFrame:
    """Monthly log returns per foreign currency vs USD (positive = foreign strengthens)."""
    rets: dict[str, pd.Series] = {}
    for pair, (ccy, conv) in PAIRS.items():
        csv = INPUT / pair / f"{pair}_1D.csv"
        if not csv.exists():
            print(f"  WARN: {csv} not found - skipping {ccy}")
            continue
        df = pd.read_csv(csv, parse_dates=["time"])
        df = df.set_index("time")["close"].sort_index()
        monthly = df.resample("ME").last().dropna()
        logret = np.log(monthly / monthly.shift(1))
        if conv == "USD_IN_FOR":
            logret = -logret
        rets[ccy] = logret
    out = pd.DataFrame(rets).dropna(how="all")
    out.index = out.index.normalize()
    return out

def load_rate_diffs(returns: pd.DataFrame) -> pd.DataFrame:
    """Time-varying 3M interbank rate differentials vs USD (foreign - USD, in %).
    Reindexed to the returns' month-end index and forward-filled."""
    r = pd.read_csv(RATES_WIDE, parse_dates=["date"]).set_index("date").sort_index()
    r.index = r.index + pd.offsets.MonthEnd(0)   # align to month-end
    r = r.resample("ME").last().ffill()
    diffs = r.sub(r["USD"], axis=0).drop(columns=["USD"])
    diffs = diffs.reindex(returns.index).ffill()
    # Keep only the currencies we actually have spot for
    diffs = diffs[[c for c in returns.columns if c in diffs.columns]]
    return diffs

def monthly_spot_levels(returns: pd.DataFrame) -> pd.DataFrame:
    return np.exp(returns.fillna(0).cumsum())

# ---------- signals ----------

def hp_ma_signal(spot: pd.DataFrame) -> pd.DataFrame:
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

def carry_hml_signal(rate_diffs: pd.DataFrame) -> pd.DataFrame:
    """Each month: +1 top third by rate differential vs USD, -1 bottom third."""
    sig = pd.DataFrame(0.0, index=rate_diffs.index, columns=rate_diffs.columns)
    for dt, row in rate_diffs.iterrows():
        row = row.dropna()
        if len(row) < 3:
            continue
        k = max(1, int(round(len(row) * TOP_BOT_FRAC)))
        ranked = row.sort_values()
        sig.loc[dt, ranked.index[-k:]] =  1.0
        sig.loc[dt, ranked.index[:k]]  = -1.0
    return sig

def dollar_carry_signal(rate_diffs: pd.DataFrame) -> pd.DataFrame:
    """Long full basket of foreign ccys when avg (foreign - USD) rate > 0, else short."""
    avg = rate_diffs.mean(axis=1)
    s = np.sign(avg)
    out = pd.DataFrame(index=rate_diffs.index, columns=rate_diffs.columns, dtype=float)
    for c in rate_diffs.columns:
        out[c] = s
    return out.fillna(0)

def momentum_signal(returns: pd.DataFrame) -> pd.DataFrame:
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

def mom_carry_combo_signal(returns: pd.DataFrame,
                           rate_diffs: pd.DataFrame) -> pd.DataFrame:
    """Average of momentum and HML carry z-scores, then +/-1 by top/bottom third."""
    mom_rank = returns.fillna(0).rolling(MOM_LOOKBACK).sum().shift(MOM_SKIP).rank(axis=1)
    car_rank = rate_diffs.rank(axis=1)
    blend = (mom_rank + car_rank) / 2.0
    sig = pd.DataFrame(0.0, index=blend.index, columns=blend.columns)
    for dt, row in blend.iterrows():
        row = row.dropna()
        if len(row) < 3:
            continue
        k = max(1, int(round(len(row) * TOP_BOT_FRAC)))
        ranked = row.sort_values()
        sig.loc[dt, ranked.index[-k:]] =  1.0
        sig.loc[dt, ranked.index[:k]]  = -1.0
    return sig

# ---------- engine ----------

def backtest(signal: pd.DataFrame, returns: pd.DataFrame,
             cost_bps: float = COST_BPS) -> pd.Series:
    pos = signal.shift(1).reindex(returns.index).fillna(0)
    gross = pos.abs().sum(axis=1).replace(0, np.nan)
    w = pos.div(gross, axis=0).fillna(0)
    port_ret = (w * returns).sum(axis=1)
    turnover = (w - w.shift(1)).abs().sum(axis=1)
    return (port_ret - turnover * (cost_bps / 10000.0)).dropna()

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
    print("Loading local FX daily CSVs -> monthly returns ...")
    rets = load_fx_monthly()
    print(f"  {len(rets)} monthly observations, "
          f"{rets.shape[1]} currencies: {list(rets.columns)}")
    print(f"  window: {rets.index.min().date()} .. {rets.index.max().date()}\n")

    print("Loading FRED 3M interbank rate differentials ...")
    diffs = load_rate_diffs(rets)
    print(f"  {diffs.shape[1]} differentials vs USD: {list(diffs.columns)}\n")

    spot = monthly_spot_levels(rets)
    signals = {
        "HP-MA trend":    hp_ma_signal(spot),
        "HML carry":      carry_hml_signal(diffs),
        "Dollar carry":   dollar_carry_signal(diffs),
        "XS momentum":    momentum_signal(rets),
        "Mom+Carry blend": mom_carry_combo_signal(rets, diffs),
    }

    print("=" * 72)
    print("INDIVIDUAL STRATEGIES")
    print("=" * 72)
    series_by_name: dict[str, pd.Series] = {}
    rows = []
    for name, sig in signals.items():
        r = backtest(sig, rets)
        series_by_name[name] = r
        rows.append(metrics(name, r).row())
    header = ["Strategy", "CAGR", "AnnVol", "Sharpe", "MaxDD", "Hit%", "N"]
    print_table(rows, header)

    names = list(signals.keys())
    for k in (2, 3, len(names)):
        if k > len(names):
            continue
        print("\n" + "=" * 72)
        print(f"COMBINATIONS OF {k}  (equal-weighted avg of constituent returns)")
        print("=" * 72)
        rows = []
        for combo in itertools.combinations(names, k):
            parts = [series_by_name[n] for n in combo]
            combo_ret = pd.concat(parts, axis=1).mean(axis=1)
            rows.append(metrics(" + ".join(combo), combo_ret).row())
        rows.sort(key=lambda r: float(r[3]), reverse=True)
        print_table(rows, header)

    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    eq = pd.DataFrame({n: (1 + s).cumprod() for n, s in series_by_name.items()})
    eq.to_csv(out_dir / "carry_backtest_equity.csv")
    print(f"\nEquity curves -> {out_dir / 'carry_backtest_equity.csv'}")

if __name__ == "__main__":
    main()
