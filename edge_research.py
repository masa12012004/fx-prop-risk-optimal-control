"""Reproducible, standard-library-only FX hypothesis screen; NOT a trading bot.

Run: python edge_research.py
All existing dates are development data. No result from this script certifies
an edge or a prop-firm pass. See strategy_forex.md for limitations and protocol.
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import math
import random
import statistics as st
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output' / 'edge_research_v1'
CCYS = {'USD', 'EUR', 'GBP', 'JPY', 'CHF', 'CAD', 'AUD', 'NZD'}
START, END = date(2021, 11, 1), date(2026, 10, 31)  # exclusive end
PERIODS = [('development', START, date(2024, 11, 1)),
           ('historical_evaluation', date(2024, 11, 1), date(2026, 5, 1)),
           ('previously_viewed_recent', date(2026, 5, 1), END)]


@dataclass(frozen=True)
class Config:
    compression: float = 0.55
    adr_days: int = 20
    buffer_pips: float = 2.0
    max_cost_r: float = 0.06
    target_r: float = 1.5
    min_carry: float = 0.5
    signal_hours: tuple = (7, 8, 9)
    flat_hour: int = 20
    commission_usd_lot: float = 7.0
    slippage_pips_side: float = 0.3
    risk_pct: float = 0.25  # fixed initial-capital risk, research units
    max_positions: int = 4
    max_currency_positions: int = 2
    seed: int = 20261104


@dataclass(frozen=True)
class Bar:
    time: datetime
    open: float
    high: float
    low: float
    close: float
    spread_pips: float


def rows(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def pip(pair):
    return 0.01 if pair.endswith('JPY') else 0.0001


def load_bars(path, pair):
    result = {}
    for row in rows(path):
        t = datetime.fromisoformat(row['time'])
        o, h, l, c = (float(row[k]) for k in ('open', 'high', 'low', 'close'))
        if t in result or not all(math.isfinite(v) and v > 0 for v in (o, h, l, c)):
            raise ValueError(f'Invalid or duplicate bar: {pair} {t}')
        if not l <= min(o, c) <= max(o, c) <= h or t.minute or t.second:
            raise ValueError(f'Invalid hourly OHLC: {pair} {t}')
        # These files use 5-digit FX / 3-digit JPY quotes: 10 points per pip.
        result[t] = Bar(t, o, h, l, c, float(row['spread']) / 10)
    return dict(sorted(result.items()))


def resolve_bar(bar, direction, stop, target):
    """Stop gap at open; target gap at target (no favorable gap improvement).
    Both touched => stop first. Entry bar is processed by the caller too.
    """
    if direction * (bar.open - stop) <= 0:
        return bar.open, 'gap_stop'
    if direction * (bar.open - target) >= 0:
        return target, 'target'
    stop_hit = bar.low <= stop if direction == 1 else bar.high >= stop
    target_hit = bar.high >= target if direction == 1 else bar.low <= target
    if stop_hit:
        return stop, 'ambiguous_stop' if target_hit else 'stop'
    if target_hit:
        return target, 'target'
    return None


def conversion_at(quote, at, market):
    if quote == 'USD':
        return 1.0
    pair = quote + 'USD' if quote + 'USD' in market else 'USD' + quote
    bar = market.get(pair, {}).get(at - timedelta(hours=1))
    if bar is None:
        return None
    return bar.close if pair.startswith(quote) else 1 / bar.close


def candidates(pair, bars, market, rate_dates, rates, cfg):
    """Only prior days enter ADR; only completed H1 bars form signals."""
    by_day = defaultdict(dict)
    for t, bar in bars.items():
        by_day[t.date()][t.hour] = bar
    history = deque(maxlen=cfg.adr_days)
    found, issues = [], Counter()
    ps = pip(pair)
    for day, hourly in sorted(by_day.items()):
        if START <= day < END and day.weekday() < 5 and len(history) == cfg.adr_days:
            asia = [hourly[h] for h in range(7) if h in hourly]
            adr = st.mean(history)
            if len(asia) == 7:
                high, low = max(b.high for b in asia), min(b.low for b in asia)
                if (high - low) / adr <= cfg.compression:
                    for hour in cfg.signal_hours:
                        signal = hourly.get(hour)
                        if signal is None:
                            continue
                        direction = 1 if signal.close > high + cfg.buffer_pips * ps else (
                            -1 if signal.close < low - cfg.buffer_pips * ps else 0)
                        if not direction:
                            continue
                        at = signal.time + timedelta(hours=1)
                        entry_bar = bars.get(at)
                        if entry_bar is None:
                            issues['missing_entry_bar'] += 1
                            break
                        entry = entry_bar.open
                        stop = low - cfg.buffer_pips * ps if direction == 1 else high + cfg.buffer_pips * ps
                        distance = direction * (entry - stop)
                        if distance <= 0:
                            break
                        conv = conversion_at(pair[3:], at, market)
                        if conv is None:
                            issues['missing_conversion'] += 1
                            break
                        pv = 100000 * ps * conv
                        # Historical bar spread is a proxy, not a tradable bid/ask quote.
                        spread = max(signal.spread_pips, 1.0 if 'USD' in pair else 2.0)
                        commission = cfg.commission_usd_lot / pv
                        cost = spread + commission + 2 * cfg.slippage_pips_side
                        stop_pips = distance / ps
                        if cost / stop_pips > cfg.max_cost_r or distance > 1.5 * adr:
                            break
                        target = entry + direction * distance * cfg.target_r
                        exit_px = None
                        max_spread = spread
                        for h in range(at.hour, cfg.flat_hour + 1):
                            bt = datetime.combine(day, datetime.min.time()).replace(hour=h)
                            bar = bars.get(bt)
                            if bar is None:
                                issues['missing_bar_after_entry'] += 1
                                break
                            if h == cfg.flat_hour:
                                exit_px, reason, xt = bar.open, 'time_exit', bt
                                break
                            max_spread = max(max_spread, bar.spread_pips)
                            hit = resolve_bar(bar, direction, stop, target)
                            if hit:
                                exit_px, reason = hit
                                # OHLC cannot reveal exact hit time: reserve risk until bar end.
                                xt = bt + timedelta(hours=1)
                                break
                        if exit_px is None:
                            issues['unpriceable_trade'] += 1
                            break
                        # Prior date only. Original monthly vintage/release timing remains unverified.
                        ri = bisect.bisect_left(rate_dates, day) - 1
                        carry = None
                        if ri >= 0:
                            rate = rates[ri]
                            if pair[:3] in rate and pair[3:] in rate:
                                carry = rate[pair[:3]] - rate[pair[3:]]
                        final_cost = max_spread + commission + 2 * cfg.slippage_pips_side
                        found.append(dict(pair=pair, entry_time=at, exit_time=xt,
                                          direction=direction, entry_price=entry, exit_price=exit_px,
                                          stop_price=stop, target_price=target, stop_pips=stop_pips,
                                          gross_r=direction * (exit_px - entry) / distance,
                                          cost_r=final_cost / stop_pips, carry=carry,
                                          reason=reason))
                        break  # first qualifying breakout only, no repeated daily attempts
        # This day's full range only becomes available to subsequent days.
        if day.weekday() < 5 and len(hourly) >= 20:
            history.append(max(b.high for b in hourly.values()) - min(b.low for b in hourly.values()))
    return found, issues


def portfolio(trades, mode, cfg):
    accepted, active = [], []
    for tr in sorted(trades, key=lambda t: (t['entry_time'], t['pair'])):
        carry = tr['carry']
        if mode != 'price_only':
            if carry is None or abs(carry) < cfg.min_carry:
                continue
            unwind = -1 if carry > 0 else 1
            wanted = unwind if mode == 'carry_unwind' else -unwind
            if tr['direction'] != wanted:
                continue
        active = [p for p in active if p['exit_time'] > tr['entry_time']]
        exposure = Counter(ccy for p in active for ccy in (p['pair'][:3], p['pair'][3:]))
        if len(active) >= cfg.max_positions:
            continue
        if any(exposure[c] >= cfg.max_currency_positions for c in (tr['pair'][:3], tr['pair'][3:])):
            continue
        accepted.append(tr)
        active.append(tr)
    return accepted


def calendar(start, end):
    days = []
    while start < end:
        if start.weekday() < 5:
            days.append(start)
        start += timedelta(days=1)
    return days


def block_interval(values, seed, block=20, repetitions=1500):
    """Circular moving-block bootstrap of full-calendar daily portfolio R.
    Descriptive uncertainty only: does not correct historical strategy selection.
    """
    rng = random.Random(seed)
    n = len(values)
    doubled = values + values
    sums = [sum(doubled[i:i + block]) for i in range(n)]
    means = []
    for _ in range(repetitions):
        total = sum(sums[rng.randrange(n)] for _ in range(n // block))
        i = rng.randrange(n)
        total += sum(doubled[i:i + n % block])
        means.append(total / n)
    means.sort()
    return [means[int(repetitions * .025)], means[int(repetitions * .975)]]


def metrics(trades, start, end, cost_mult, cfg):
    selected = [t for t in trades if start <= t['entry_time'].date() < end]
    days = calendar(start, end)
    daily = dict.fromkeys(days, 0.0)
    net = []
    for t in selected:
        r = t['gross_r'] - cost_mult * t['cost_r']
        daily[t['exit_time'].date()] += r
        net.append(r)
    vals = list(daily.values())
    sd = st.stdev(vals) if len(vals) > 1 else 0
    equity, peak, dd = 0.0, 0.0, 0.0
    for x in vals:
        equity += x
        peak = max(peak, equity)
        dd = min(dd, equity - peak)
    ci = block_interval(vals, cfg.seed)
    windows = [sum(vals[i:i + 21]) * cfg.risk_pct for i in range(len(vals) - 20)]
    result = dict(trades=len(net), weekdays=len(vals), mean_trade_r=st.mean(net) if net else None,
                  total_r=sum(net), daily_sharpe=st.mean(vals) / sd * math.sqrt(252) if sd else None,
                  mean_daily_r_ci95=ci, realized_daily_max_dd_pct=dd * cfg.risk_pct,
                  mean_21_session_return_pct=st.mean(windows) if windows else None,
                  windows_21_sessions=len(windows),
                  endpoint_ge_8_pct=sum(x >= 8 for x in windows) / len(windows) if windows else None,
                  endpoint_ge_6_pct=sum(x >= 6 for x in windows) / len(windows) if windows else None)
    return result, daily


def write_csv(path, data):
    if not data:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def main():
    cfg = Config()
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in (ROOT / 'data' / 'H1').glob('*_H1.csv')
                   if p.stem[:3] in CCYS and p.stem[3:6] in CCYS)
    market = {p.stem[:6]: load_bars(p, p.stem[:6]) for p in paths}
    rate_path = ROOT / 'data' / 'rates' / 'rate_best_daily.csv'
    dated_rates = sorted((date.fromisoformat(r['date']),
                          {k: float(v) for k, v in r.items() if k != 'date' and v})
                         for r in rows(rate_path))
    rate_dates, rates = zip(*dated_rates)
    manifest = dict(config=asdict(cfg), universe=sorted(market),
                    periods=[(n, str(a), str(b)) for n, a, b in PERIODS],
                    status='historical hypothesis screen; not untouched OOS',
                    hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in paths + [rate_path, Path(__file__)]})
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    all_trades, issues = [], Counter()
    for pair, bars in market.items():
        trades, errors = candidates(pair, bars, market, rate_dates, rates, cfg)
        all_trades.extend(trades)
        issues.update(errors)
    summaries = []
    for mode in ('carry_unwind', 'with_carry', 'price_only'):
        trades = portfolio(all_trades, mode, cfg)
        write_csv(OUT / f'{mode}_trades.csv', trades)
        for name, start, end in PERIODS:
            for multiplier in (1.0, 1.5, 2.0):
                stat, daily = metrics(trades, start, end, multiplier, cfg)
                summaries.append(dict(strategy=mode, period=name, cost_multiplier=multiplier, **stat))
                if multiplier == 1.0:
                    write_csv(OUT / f'{mode}_{name}_daily.csv',
                              [dict(date=d, net_r=r, return_pct=r * cfg.risk_pct) for d, r in daily.items()])
    (OUT / 'summary.json').write_text(json.dumps(dict(results=summaries, data_issues=dict(issues)), indent=2), encoding='utf-8')
    write_csv(OUT / 'summary.csv', summaries)
    lines = ['# First FX edge screen', '',
             'These are historical development results, not proof of an edge or challenge pass probabilities.',
             'A new close-confirmed breakout is tested; this is not a repaired reproduction of Phase 4c.', '',
             '| Rule | Period | Trades | Net R/trade | Daily Sharpe | 95% interval: mean daily R |',
             '|---|---|---:|---:|---:|---|']
    for r in summaries:
        if r['cost_multiplier'] == 1:
            avg = r['mean_trade_r'] or 0
            sr = r['daily_sharpe'] or 0
            lo, hi = r['mean_daily_r_ci95']
            lines.append(f"| {r['strategy']} | {r['period']} | {r['trades']} | {avg:.4f} | {sr:.3f} | [{lo:.4f}, {hi:.4f}] |")
    lines += ['', f'Data issues: {dict(issues)}', '',
              'Risk is 0.25% of initial capital per position, at most four positions and two per currency.',
              'Daily returns and drawdown use realized R proxies, not exact dollar account equity.',
              '21-session endpoints are NOT first-passage probabilities, rule-compliant pass rates, or independent trials.',
              'An interval containing zero is inconclusive. A positive interval still needs selection-aware and prospective validation.',
              'Bar spreads, publication vintages, USD conversion over the holding period, lot rounding, margin, and intrabar timing remain limitations.',
              'Missing post-entry data makes results incomplete; no missing trade is assumed to break even.',
              'See strategy_forex.md for the research protocol and firm-rule discrepancies.']
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
