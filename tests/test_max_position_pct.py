"""Optional ceiling on one position's cost (max_position_pct).

Regression for issue #36: the 100-share lot floor bought one lot whatever it
cost, so position size was set by the share price of the candidate, not by
configuration (¥9,000 x 100 = 90% of ¥1M at position_size_pct 0.1). The
ceiling is opt-in; the default keeps the old sizing. No network.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kabu_trader.paper_trader import PaperTrader, Position

TS = "2026-12-10 10:00:00"
# Example-config defaults from the issue.
BASE = {"initial_capital": 1000000, "position_size_pct": 0.1, "max_positions": 5,
        "shares_per_lot": 100, "commission_rate": 0.00088, "commission_min": 88,
        "reentry_cooldown_days": 0}


def _buy(price, broker=None, **cfg):
    with tempfile.TemporaryDirectory() as tmp:
        t = PaperTrader({**BASE, **cfg}, state_dir=Path(tmp), live_broker=broker)
        cash0 = t.cash
        trade = t._buy("9999.T", "X", price, 5, [], TS)
        return t, trade, cash0


class DefaultUnchangedTests(unittest.TestCase):
    def test_issue_table_without_cap(self):
        for cfg in ({}, {"max_position_pct": None}, {"max_position_pct": 0}):
            for price in (900, 1500, 3000, 4500, 9000):
                _, trade, _ = _buy(float(price), **cfg)
                self.assertEqual(trade["shares"], 100, (cfg, price))


class CapTests(unittest.TestCase):
    def test_issue_table_with_quarter_cap(self):
        expect = {900: 100, 1500: 100, 3000: None, 4500: None, 9000: None}
        for price, shares in expect.items():
            t, trade, cash0 = _buy(float(price), max_position_pct=0.25)
            if shares is None:
                self.assertIsNone(trade, price)
                self.assertEqual(t.positions, {}, price)
                self.assertEqual(t.cash, cash0, price)
            else:
                self.assertEqual(trade["shares"], shares, price)

    def test_lot_cost_boundary(self):
        # Cap = 250,000: a lot at exactly 2,500 fits, one yen above does not.
        _, trade, _ = _buy(2500.0, max_position_pct=0.25)
        self.assertEqual(trade["shares"], 100)
        _, trade, _ = _buy(2501.0, max_position_pct=0.25)
        self.assertIsNone(trade)
        _, trade, _ = _buy(2499.0, max_position_pct=0.25)
        self.assertEqual(trade["shares"], 100)

    def test_budget_above_cap_is_trimmed_to_whole_lots(self):
        # Budget 500,000 (0.5) > cap 250,000: 1,000 -> 2 lots, 1,250 -> 2 lots
        # (exactly the cap), 800 -> 3 lots.
        for price, shares in ((1000.0, 200), (1250.0, 200), (800.0, 300)):
            _, trade, _ = _buy(price, position_size_pct=0.5, max_position_pct=0.25)
            self.assertEqual(trade["shares"], shares, price)
            self.assertLessEqual(trade["shares"] * price, 250000)

    def test_cap_above_budget_changes_nothing(self):
        _, trade, _ = _buy(450.0, max_position_pct=0.25)   # budget 100,000
        self.assertEqual(trade["shares"], 200)

    def test_us_lot_of_one(self):
        cfg = {"initial_capital": 10000, "shares_per_lot": 1, "max_position_pct": 0.1}
        _, trade, _ = _buy(1200.0, **cfg)
        self.assertIsNone(trade)
        _, trade, _ = _buy(500.0, **cfg)
        self.assertEqual(trade["shares"], 2)

    def test_live_order_not_sent_for_over_cap_name(self):
        b = mock.MagicMock()
        b.get_account_summary.return_value = {"AvailableFunds": 1e9}
        b.get_orders.return_value = []
        _, trade, _ = _buy(4500.0, broker=b, max_position_pct=0.25)
        self.assertIsNone(trade)
        b.place_order.assert_not_called()


class RotationTests(unittest.TestCase):
    def _full_book(self, tmp, **cfg):
        t = PaperTrader({**BASE, "max_positions": 1, "max_position_pct": 0.25,
                         "rotation_min_hold_hours": 0, "rotation_min_score_margin": 0,
                         **cfg}, state_dir=Path(tmp))
        t.positions["1111.T"] = Position("1111.T", "Loser", 1000.0, 100,
                                         "2026-12-01 10:00:00", 3, [])
        return t

    def test_no_rotation_into_an_over_cap_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = self._full_book(tmp)
            r = t.process_signal("9999.T", "X", "STRONG_BUY", 9, 4500.0, [], TS,
                                 current_prices={"1111.T": 900.0})
            self.assertIsNone(r)
            self.assertIn("1111.T", t.positions)   # the loser was not sold
            self.assertEqual(t.trade_log, [])

    def test_rotation_into_an_allowed_name_still_happens(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = self._full_book(tmp)
            r = t.process_signal("9999.T", "X", "STRONG_BUY", 9, 1500.0, [], TS,
                                 current_prices={"1111.T": 900.0})
            self.assertEqual(r["ticker"], "9999.T")
            self.assertNotIn("1111.T", t.positions)


if __name__ == "__main__":
    unittest.main()
