"""Fetch index-CFD OHLCV for the FundedHive index universe from local MetaTrader 5.

FundedHive advertises its indices under generic names (Nasdaq100, Dow30, DAX40 ...).
The local terminal is an Exness account, which uses its own symbol names, so every
instrument is resolved through SYMBOL_MAP below rather than by its FundedHive label.
Four of the thirteen FundedHive indices are not offered by Exness at all and are
recorded as unavailable instead of being silently dropped.

Lookback per timeframe mirrors the FX side of this project so the two universes are
directly comparable:
    D1, H4 : 10y    H1 : 5y    M15 : 3y    M1 : 1y

Index CFDs have far shorter broker history than FX majors, so the requested window is
a CEILING, not a promise: whatever the terminal holds is written and the true first
bar is reported per file. Check output/indices_manifest.csv before using any window.

Usage:
    python fetch_mt5_indices.py
    python fetch_mt5_indices.py --symbols NAS100 DAX40 --timeframes H1 D1
    python fetch_mt5_indices.py --specs-only
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd

# FundedHive label -> Exness symbol. None means Exness does not offer it.
SYMBOL_MAP: dict[str, str | None] = {
    "NAS100":  "USTEC",    # US Tech 100 Index
    "DOW30":   "US30",     # US Wall Street 30 Index
    "SP500":   "US500",    # US SPX 500 Index
    "DAX40":   "DE30",     # Germany 30 Index (Exness still uses the pre-2021 name)
    "EU50":    "STOXX50",  # EU Stocks 50 Index
    "CAC40":   "FR40",     # France 40 Index
    "FTSE100": "UK100",    # UK 100 Index
    "AUS200":  "AUS200",   # Australia S&P ASX 200 Index
    "JPN225":  "JP225",    # Japan 225 Index
    "NED25":   None,       # AEX  - not offered by Exness
    "SWI20":   None,       # SMI  - not offered by Exness
    "SPN35":   None,       # IBEX - not offered by Exness
    "CHN50":   None,       # China A50 - not offered; HK50/IN50 are DIFFERENT underlyings
}

TIMEFRAMES = {
    "M1": mt5.TIMEFRAME_M1, "M15": mt5.TIMEFRAME_M15, "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4, "D1": mt5.TIMEFRAME_D1,
}
YEARS = {"M1": 1, "M15": 3, "H1": 5, "H4": 10, "D1": 10}
CHUNK_DAYS = {"M1": 30, "M15": 365, "H1": 730, "H4": 1825, "D1": 3650}
OHLC_COLS = ["open", "high", "low", "close", "tick_volume", "spread", "real_volume"]

SPEC_FIELDS = [
    "digits", "point", "trade_tick_size", "trade_tick_value", "trade_contract_size",
    "volume_min", "volume_step", "volume_max", "trade_stops_level", "spread",
    "spread_float", "swap_long", "swap_short", "swap_mode", "swap_rollover3days",
    "margin_initial", "currency_profit", "currency_margin", "trade_mode",
]


def fetch_rates(symbol: str, tf_name: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Pull one timeframe in chunks so no single call exceeds the terminal's bar limit."""
    step, frames, cur = timedelta(days=CHUNK_DAYS[tf_name]), [], start
    while cur < end:
        nxt = min(cur + step, end)
        rates = mt5.copy_rates_range(symbol, TIMEFRAMES[tf_name], cur, nxt)
        if rates is not None and len(rates):
            frames.append(pd.DataFrame(rates))
        cur = nxt
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"], unit="s")  # broker SERVER time, not UTC
    cols = [c for c in OHLC_COLS if c in df.columns]
    return df.drop_duplicates("time").sort_values("time").set_index("time")[cols]


def collect_spec(fh: str, sym: str) -> dict:
    """Contract spec plus a live spread reading, which the cost identity needs."""
    info = mt5.symbol_info(sym)
    tick = mt5.symbol_info_tick(sym)
    row = {"fundedhive": fh, "exness": sym, "description": info.description}
    for f in SPEC_FIELDS:
        row[f] = getattr(info, f, None)
    row["bid"] = tick.bid if tick else None
    row["ask"] = tick.ask if tick else None
    # Live spread in points, and as a fraction of price - the comparable cost number.
    if tick and tick.ask and info.point:
        row["spread_live_points"] = round((tick.ask - tick.bid) / info.point, 2)
        row["spread_live_bps"] = round((tick.ask - tick.bid) / tick.bid * 1e4, 3)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=list(SYMBOL_MAP))
    ap.add_argument("--timeframes", nargs="*", default=list(TIMEFRAMES))
    ap.add_argument("--out", default="data_indices")
    ap.add_argument("--specs-only", action="store_true")
    ap.add_argument("--path", default=None, help="terminal64.exe path if auto-detect fails")
    args = ap.parse_args()

    if not (mt5.initialize(path=args.path) if args.path else mt5.initialize()):
        raise SystemExit(f"MT5 initialize failed: {mt5.last_error()}")
    acct = mt5.account_info()
    print(f"Connected: {acct.company} | account {acct.login} | {acct.currency}", flush=True)

    available = {s.name for s in mt5.symbols_get()}
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    out = Path(args.out)
    specs, manifest = [], []

    for fh in args.symbols:
        sym = SYMBOL_MAP.get(fh)
        if sym is None or sym not in available:
            print(f"[unavailable] {fh}: not offered by this broker", flush=True)
            specs.append({"fundedhive": fh, "exness": sym or "", "description": "NOT OFFERED"})
            continue
        mt5.symbol_select(sym, True)
        specs.append(collect_spec(fh, sym))
        if args.specs_only:
            continue
        for tf in args.timeframes:
            start = end - timedelta(days=int(365.25 * YEARS[tf]))
            df = fetch_rates(sym, tf, start, end)
            if df.empty:
                print(f"[warn] {fh} ({sym}) {tf}: no data returned", flush=True)
                manifest.append({"fundedhive": fh, "exness": sym, "tf": tf, "bars": 0})
                continue
            (out / tf).mkdir(parents=True, exist_ok=True)
            df.to_csv(out / tf / f"{fh}_{tf}.csv")
            # requested_years is the ASK; years_actual is what the broker really holds.
            span = (df.index[-1] - df.index[0]).days / 365.25
            manifest.append({
                "fundedhive": fh, "exness": sym, "tf": tf, "bars": len(df),
                "first": df.index[0], "last": df.index[-1],
                "requested_years": YEARS[tf], "years_actual": round(span, 2),
                "mean_spread_points": round(float(df["spread"].mean()), 2) if "spread" in df else None,
            })
            print(f"[ok] {fh} ({sym}) {tf}: {len(df):,} bars "
                  f"{df.index[0]} -> {df.index[-1]} ({span:.2f}y)", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(specs).to_csv(out / "indices_specs.csv", index=False)
    print(f"\n[specs] {out / 'indices_specs.csv'}", flush=True)
    if manifest:
        pd.DataFrame(manifest).to_csv(out / "indices_manifest.csv", index=False)
        print(f"[manifest] {out / 'indices_manifest.csv'}", flush=True)
    mt5.shutdown()


if __name__ == "__main__":
    main()
