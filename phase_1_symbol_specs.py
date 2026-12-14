"""Phase 1 - dump MT5 contract specs (digits, point, contract size, swaps, stops level, trading hours mode)
for the 32-pair universe to output/phase1_audit/symbol_specs.csv.

These are the real broker values the cost model needs (swap per night, point size, tick value) - never assume
pip sizes for exotics. Run with MT5 open:   python phase_1_symbol_specs.py
"""
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd

from fetch_mt5_ohlcv import PAIRS, resolve_symbol

FIELDS = ["name", "digits", "point", "spread", "trade_contract_size", "trade_tick_size", "trade_tick_value",
          "trade_tick_value_profit", "trade_tick_value_loss", "volume_min", "volume_step", "volume_max",
          "swap_mode", "swap_long", "swap_short", "swap_rollover3days", "trade_stops_level", "currency_profit",
          "currency_margin", "margin_initial"]


def main():
    if not mt5.initialize():
        raise SystemExit(mt5.last_error())
    avail = {s.name for s in mt5.symbols_get()}
    rows = []
    for base in PAIRS:
        sym = resolve_symbol(base, avail)
        info = mt5.symbol_info(sym) if sym else None
        if info is None:
            print(f"[skip] {base}")
            continue
        rows.append({"pair": base, **{f: getattr(info, f) for f in FIELDS}})
    mt5.shutdown()
    out = Path("output/phase1_audit")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "symbol_specs.csv", index=False)
    print(df[["pair", "digits", "point", "trade_contract_size", "swap_mode", "swap_long", "swap_short"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
