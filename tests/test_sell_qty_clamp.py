"""A live SELL never asks for more shares than the broker holds.

Regression for issue #34: _sell only checked that the ticker appeared in the
broker's positions and then sold the ledger's share count (ledger 300 /
broker 100 sent a 300-share SELL). No network; the broker is a fake.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kabu_trader.paper_trader import PaperTrader, Position

TS = "2026-12-10 10:00:00"
CFG = {"initial_capital": 1000000, "commission_rate": 0.00088, "commission_min": 88,
       "position_size_pct": 0.2, "max_positions": 3, "shares_per_lot": 100,
       "stop_loss_pct": 0.05, "take_profit_pct": 0.15, "atr_stop_enabled": False,
       "trailing_stop_enabled": False, "max_hold_days": 0, "reentry_cooldown_days": 0}


class FakeBroker:
    def __init__(self, cached, fresh=None, status="Filled"):
        self.cached = cached          # shares in the (cached) positions list
        self.fresh = fresh            # uncached read; None = same as cached
        self.status = status
        self.placed = []

    def get_positions(self, fresh=False):
        return [{"ticker": "7203.T", "shares": self.cached}] if self.cached else []

    def get_position_shares(self, ticker, fresh=True):
        if isinstance(self.fresh, Exception):
            raise self.fresh
        return self.cached if self.fresh is None else self.fresh

    def place_order(self, **kw):
        self.placed.append(kw)
        filled = kw["shares"] if self.status == "Filled" else 0
        return {"order_id": str(len(self.placed)), "status": self.status,
                "filled_shares": filled, "avg_fill_price": 900.0 if filled else 0.0}


def _run(local, broker, price=900.0, entry=1000.0):
    with tempfile.TemporaryDirectory() as tmp:
        notify = mock.MagicMock()
        t = PaperTrader(CFG, state_dir=Path(tmp), live_broker=broker, notify=notify)
        t.positions["7203.T"] = Position("7203.T", "Toyota", entry, local,
                                         "2026-12-08 10:00:00", 5, [])
        actions = t.check_stop_loss_take_profit({"7203.T": price}, TS)
        return t, notify, actions


def _mismatch_alerts(notify):
    return [c for c in notify.call_args_list if "share mismatch" in c.args[0]]


class SellQuantityTests(unittest.TestCase):
    def test_ledger_above_broker_sells_only_what_is_held(self):
        b = FakeBroker(cached=100)
        t, notify, (trade,) = _run(300, b)
        self.assertEqual([o["shares"] for o in b.placed], [100])
        self.assertEqual(trade["shares"], 100)
        self.assertEqual(t.positions["7203.T"].shares, 200)
        (alert,) = _mismatch_alerts(notify)
        self.assertIn("ledger holds 300 shares, broker reports 100", alert.args[1])

    def test_unapplied_consolidation_sells_the_broker_count(self):
        # 5:1 consolidation not applied locally: ledger 500 @ 1,000, broker
        # 100 @ 5,000; the x5 price trips take-profit.
        b = FakeBroker(cached=100)
        t, notify, _ = _run(500, b, price=5000.0)
        self.assertEqual([o["shares"] for o in b.placed], [100])
        self.assertEqual(len(_mismatch_alerts(notify)), 1)

    def test_boundary_around_the_ledger_count(self):
        for held, sent in ((99, 99), (100, 100), (101, 100)):
            b = FakeBroker(cached=held)
            _, notify, _ = _run(100, b)
            self.assertEqual([o["shares"] for o in b.placed], [sent], held)
            self.assertEqual(len(_mismatch_alerts(notify)), 0 if held == 100 else 1, held)

    def test_broker_above_ledger_sells_the_ledger_count_and_alerts(self):
        b = FakeBroker(cached=300)
        t, notify, _ = _run(100, b)
        self.assertEqual([o["shares"] for o in b.placed], [100])
        self.assertNotIn("7203.T", t.positions)
        (alert,) = _mismatch_alerts(notify)
        self.assertIn("200 more stay at the broker", alert.args[1])

    def test_nothing_held_sends_nothing(self):
        for held in (0, -100):
            b = FakeBroker(cached=held)
            t, _, _ = _run(100, b)
            self.assertEqual(b.placed, [], held)
            self.assertEqual(t.positions["7203.T"].shares, 100)

    def test_stale_short_cached_count_is_rechecked_uncached(self):
        b = FakeBroker(cached=100, fresh=300)
        t, notify, _ = _run(300, b)
        self.assertEqual([o["shares"] for o in b.placed], [300])
        self.assertEqual(_mismatch_alerts(notify), [])

    def test_bad_uncached_read_never_shrinks_the_cached_count(self):
        for fresh in (0, RuntimeError("503")):
            b = FakeBroker(cached=100, fresh=fresh)
            _, _, _ = _run(300, b)
            self.assertEqual([o["shares"] for o in b.placed], [100], fresh)

    def test_mismatch_alert_once_per_ticker_per_day(self):
        b = FakeBroker(cached=100, status="Cancelled")
        with tempfile.TemporaryDirectory() as tmp:
            notify = mock.MagicMock()
            t = PaperTrader(CFG, state_dir=Path(tmp), live_broker=b, notify=notify)
            t.positions["7203.T"] = Position("7203.T", "Toyota", 1000.0, 300,
                                             "2026-12-08 10:00:00", 5, [])
            for ts in (TS, "2026-12-10 10:01:00", "2026-12-10 10:02:00"):
                t.check_stop_loss_take_profit({"7203.T": 900.0}, ts)
            self.assertEqual(len(b.placed), 3)
            self.assertTrue(all(o["shares"] == 100 for o in b.placed))
            self.assertEqual(len(_mismatch_alerts(notify)), 1)
            t.check_stop_loss_take_profit({"7203.T": 900.0}, "2026-12-11 09:01:00")
            self.assertEqual(len(_mismatch_alerts(notify)), 2)


if __name__ == "__main__":
    unittest.main()
