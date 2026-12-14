"""Behavior checks for execution, causal signals, and portfolio accounting."""
import unittest
from datetime import datetime, date, timedelta
from edge_research import Bar, Config, resolve_bar, portfolio, metrics, candidates


class ResearchTests(unittest.TestCase):
    def test_entry_bar_stop_and_ambiguous_bar(self):
        b = Bar(datetime(2025, 1, 2, 8), 100, 105, 95, 103, 1)
        self.assertEqual(resolve_bar(b, 1, 98, 104), (98, 'ambiguous_stop'))
        self.assertEqual(resolve_bar(b, -1, 102, 96), (102, 'ambiguous_stop'))

    def test_gap_stop_is_worse_than_stop_price(self):
        b = Bar(datetime(2025, 1, 2, 8), 95, 97, 94, 96, 1)
        self.assertEqual(resolve_bar(b, 1, 98, 104), (95, 'gap_stop'))

    def test_simultaneous_entries_respect_currency_cap(self):
        t = datetime(2025, 1, 2, 8)
        trades = [dict(pair=p, entry_time=t, exit_time=t + timedelta(hours=2), carry=1, direction=-1)
                  for p in ('AUDJPY', 'EURJPY', 'GBPJPY', 'USDJPY')]
        accepted = portfolio(trades, 'price_only', Config())
        self.assertEqual(len(accepted), 2)

    def test_calendar_and_initial_loss_drawdown(self):
        tr = dict(entry_time=datetime(2025, 1, 6, 8), exit_time=datetime(2025, 1, 6, 9), gross_r=-1, cost_r=.1)
        stats, daily = metrics([tr], date(2025, 1, 6), date(2025, 2, 10), 1, Config())
        self.assertEqual(len(daily), 25)
        self.assertAlmostEqual(stats['realized_daily_max_dd_pct'], -.275)
        self.assertEqual(sum(x != 0 for x in daily.values()), 1)

    def test_future_prices_do_not_change_prior_signals(self):
        cfg = Config(adr_days=2, max_cost_r=.5)
        bars = {}
        start = datetime(2025, 1, 6)
        for d in range(4):
            for h in range(21):
                t = start + timedelta(days=d, hours=h)
                if d < 2:
                    b = Bar(t, 1.1, 1.12, 1.08, 1.1, 1)
                elif h < 7:
                    b = Bar(t, 1.1, 1.102, 1.098, 1.1, 1)
                elif h == 7:
                    b = Bar(t, 1.1, 1.105, 1.099, 1.104, 1)
                else:
                    b = Bar(t, 1.104, 1.105, 1.103, 1.104, 1)
                bars[t] = b
        rd, rr = [date(2025, 1, 1)], [{'EUR': 2, 'USD': 4}]
        first, _ = candidates('EURUSD', bars, {'EURUSD': bars}, rd, rr, cfg)
        cut = start + timedelta(days=3)
        changed = {t: (b if t < cut else Bar(t, 2, 3, 1, 2, 1)) for t, b in bars.items()}
        second, _ = candidates('EURUSD', changed, {'EURUSD': changed}, rd, rr, cfg)
        before = lambda ts: [t for t in ts if t['entry_time'] < cut]
        self.assertTrue(before(first))
        self.assertEqual(before(first), before(second))


if __name__ == '__main__':
    unittest.main()
