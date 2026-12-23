"""Live orders are booked only as they fill; working orders are tracked.

Regression for issue #31: a live SELL the broker accepted but had not filled
(Submitted / PreSubmitted, 0 or partial fill) was booked as a full close at
the signal price, and the unfilled BUY path booked the whole order at the
signal price. No network; the broker is a fake.
"""

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from kabu_trader.brokers import ibkr_webapi
from kabu_trader.brokers.ibkr import IBKRBroker
from kabu_trader.monitor import Monitor
from kabu_trader.paper_trader import PaperTrader, Position

TS = "2026-12-10 10:00:00"
CFG = {"initial_capital": 1000000, "commission_rate": 0.00088,
       "commission_min": 88, "position_size_pct": 0.2, "max_positions": 3,
       "shares_per_lot": 100, "stop_loss_pct": 0.05, "atr_stop_enabled": False,
       "trailing_stop_enabled": False, "max_hold_days": 0,
       "reentry_cooldown_days": 0}


class FakeBroker:
    def __init__(self, held=None):
        self.held = dict(held or {})
        self.placed = []
        self.next_result = {}
        self.status = {}
        self.orders = []
        self.available = 1e9
        self.status_calls = []
        self.cancelled = []
        self.on_cancel = None   # optional: status reply once a cancel lands

    def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        if isinstance(self.on_cancel, Exception):
            raise self.on_cancel
        if self.on_cancel is not None:
            self.status[order_id] = self.on_cancel
        return True

    def get_positions(self):
        return [{"ticker": t, "shares": s, "avg_cost": 0.0} for t, s in self.held.items()]

    def place_order(self, **kw):
        self.placed.append(kw)
        return dict(self.next_result)

    def get_order_status(self, order_id):
        self.status_calls.append(order_id)
        v = self.status.get(order_id)
        if isinstance(v, Exception):
            raise v
        return v or {"order_id": order_id, "status": "", "filled_shares": 0,
                     "avg_fill_price": 0.0}

    def get_account_summary(self):
        return {"AvailableFunds": self.available}

    def get_orders(self):
        return list(self.orders)


def _trader(tmp, broker, **cfg):
    notify = mock.MagicMock()
    t = PaperTrader({**CFG, **cfg}, state_dir=Path(tmp), live_broker=broker,
                    notify=notify)
    return t, notify


def _hold(t, ticker="7203.T", entry=1000.0, shares=100):
    t.positions[ticker] = Position(ticker, "Toyota", entry, shares,
                                   "2026-12-08 10:00:00", 5, [])


def _sell_reply(status, filled=0, avg=0.0, oid="7"):
    return {"order_id": oid, "status": status, "filled_shares": filled,
            "avg_fill_price": avg}


class SellWorkingOrderTests(unittest.TestCase):
    def test_unfilled_stop_loss_keeps_position_and_is_not_resent(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = _sell_reply("Submitted")
            t, _ = _trader(tmp, b)
            _hold(t)
            cash0 = t.cash

            self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 900.0}, TS), [])
            self.assertEqual(t.positions["7203.T"].shares, 100)
            self.assertEqual(t.cash, cash0)
            self.assertFalse([x for x in t.trade_log if x["action"] == "SELL"])
            self.assertEqual(t.pending_orders["7203.T"]["order_id"], "7")

            # Following cycles still see the stop, but must not sell again.
            t.check_stop_loss_take_profit({"7203.T": 890.0}, "2026-12-10 10:01:00")
            t.process_signal("7203.T", "Toyota", "STRONG_SELL", -6, 890.0, [],
                             "2026-12-10 10:05:00")
            self.assertEqual(len(b.placed), 1)

            # The working order survives a restart.
            t2 = PaperTrader(CFG, state_dir=Path(tmp), live_broker=b)
            self.assertEqual(t2.pending_orders["7203.T"]["order_id"], "7")
            self.assertEqual(t2.positions["7203.T"].shares, 100)

    def test_partial_fill_books_only_the_filled_shares(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = _sell_reply("Submitted", 50, 905.0)
            t, _ = _trader(tmp, b)
            _hold(t)
            cash0 = t.cash
            (trade,) = t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            self.assertEqual((trade["shares"], trade["price"]), (50, 905.0))
            self.assertAlmostEqual(trade["pnl"], -95.0 * 50)
            self.assertEqual(t.positions["7203.T"].shares, 50)
            self.assertAlmostEqual(t.cash, cash0 + 50 * 905.0 - t._commission(50 * 905.0))
            self.assertEqual(t.pending_orders["7203.T"]["filled"], 50)
            self.assertNotIn("7203.T", t.last_exit)

    def test_fill_on_later_poll_closes_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = _sell_reply("PreSubmitted")
            t, notify = _trader(tmp, b)
            _hold(t)
            cash0 = t.cash
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)

            b.status["7"] = _sell_reply("Filled", 100, 898.0)
            (trade,) = t.poll_pending_orders("2026-12-10 12:30:05")
            self.assertEqual((trade["action"], trade["shares"], trade["price"]),
                             ("SELL", 100, 898.0))
            self.assertEqual(trade["reason"], "stop_loss")
            self.assertNotIn("7203.T", t.positions)
            self.assertEqual(t.pending_orders, {})
            self.assertEqual(t.last_exit["7203.T"], "2026-12-10 12:30:05")
            self.assertAlmostEqual(t.cash, cash0 + 89800 - t._commission(89800))
            notify.assert_not_called()
            # Persisted: the reloaded ledger has no working order left.
            state = json.loads((Path(tmp) / "state.json").read_text())
            self.assertEqual(state["pending_orders"], {})

    def test_partial_then_rest_books_incremental_price_and_one_commission(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = _sell_reply("Submitted", 50, 905.0)
            t, _ = _trader(tmp, b)
            _hold(t)
            cash0 = t.cash
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            # Broker reports the cumulative average over both fills.
            b.status["7"] = _sell_reply("Filled", 100, 901.0)
            (trade,) = t.poll_pending_orders("2026-12-10 10:01:00")
            self.assertEqual(trade["shares"], 50)
            self.assertAlmostEqual(trade["price"], 897.0)
            self.assertNotIn("7203.T", t.positions)
            # Same cash as one 100-share fill at the average: commission is
            # charged once per order, not once per partial booking.
            self.assertAlmostEqual(t.cash, cash0 + 90100 - t._commission(90100))

    def test_poll_without_new_fill_changes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = _sell_reply("Submitted", 50, 905.0)
            t, notify = _trader(tmp, b)
            _hold(t)
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            cash1 = t.cash
            b.status["7"] = _sell_reply("Submitted", 50, 905.0)
            self.assertEqual(t.poll_pending_orders("2026-12-10 10:01:00"), [])
            self.assertEqual(t.cash, cash1)
            self.assertEqual(t.positions["7203.T"].shares, 50)
            self.assertIn("7203.T", t.pending_orders)
            notify.assert_not_called()

    def test_cancelled_order_releases_ticker_alerts_and_allows_resend(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = _sell_reply("Submitted")
            t, notify = _trader(tmp, b)
            _hold(t)
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            b.status["7"] = _sell_reply("Cancelled")
            self.assertEqual(t.poll_pending_orders("2026-12-10 15:31:00"), [])
            self.assertEqual(t.pending_orders, {})
            self.assertEqual(t.positions["7203.T"].shares, 100)
            notify.assert_called_once()
            self.assertIn("ended unfilled", notify.call_args.args[0])
            # The stop is evaluated again and a fresh SELL goes out.
            b.next_result = _sell_reply("Filled", 100, 880.0, oid="8")
            (trade,) = t.check_stop_loss_take_profit({"7203.T": 880.0},
                                                     "2026-12-11 09:00:30")
            self.assertEqual(len(b.placed), 2)
            self.assertNotIn("7203.T", t.positions)
            self.assertEqual(trade["shares"], 100)

    def test_full_fill_boundary(self):
        # filled == ordered: booked in full, nothing left working.
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = _sell_reply("Filled", 100, 899.0)
            t, _ = _trader(tmp, b)
            _hold(t)
            (trade,) = t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            self.assertEqual((trade["shares"], trade["price"]), (100, 899.0))
            self.assertNotIn("7203.T", t.positions)
            self.assertEqual(t.pending_orders, {})
        # One share short of the order: the remainder is still tracked.
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = _sell_reply("Submitted", 99, 899.0)
            t, _ = _trader(tmp, b)
            _hold(t)
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            self.assertEqual(t.positions["7203.T"].shares, 1)
            self.assertEqual(t.pending_orders["7203.T"]["filled"], 99)

    def test_filled_without_price_books_signal_price(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = _sell_reply("Filled", 100, 0.0)
            t, _ = _trader(tmp, b)
            _hold(t)
            (trade,) = t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            self.assertEqual(trade["price"], 900.0)

    def test_status_unknown_kept_same_day_dropped_next_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = _sell_reply("Submitted")
            t, notify = _trader(tmp, b)
            _hold(t)
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            b.status["7"] = RuntimeError("order not found")
            self.assertEqual(t.poll_pending_orders("2026-12-10 10:30:00"), [])
            self.assertIn("7203.T", t.pending_orders)
            notify.assert_not_called()
            # A DAY order from an earlier session cannot still be working,
            # unless it reached the broker after the close: two lists without
            # it, half a minute apart (issue #84).
            self.assertEqual(t.poll_pending_orders("2026-12-11 08:00:00"), [])
            self.assertIn("7203.T", t.pending_orders)
            notify.assert_not_called()
            self.assertEqual(t.poll_pending_orders("2026-12-11 08:00:29"), [])
            self.assertIn("7203.T", t.pending_orders)        # within the half minute: one look
            self.assertEqual(t.poll_pending_orders("2026-12-11 08:00:30"), [])
            self.assertEqual(t.pending_orders, {})
            self.assertEqual(t.positions["7203.T"].shares, 100)
            notify.assert_called_once()
            self.assertIn("status unknown", notify.call_args.args[0])

    def test_still_working_alert_fires_once_at_the_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = _sell_reply("Submitted")
            t, notify = _trader(tmp, b, pending_order_alert_minutes=60)
            _hold(t)
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            b.status["7"] = _sell_reply("Submitted")
            t.poll_pending_orders("2026-12-10 10:59:59")
            notify.assert_not_called()
            t.poll_pending_orders("2026-12-10 11:00:00")
            self.assertEqual(notify.call_count, 1)
            self.assertIn("still working", notify.call_args.args[0])
            t.poll_pending_orders("2026-12-10 11:30:00")
            self.assertEqual(notify.call_count, 1)
            self.assertEqual(len(b.placed), 1)  # never cancelled or re-sent


class BuyWorkingOrderTests(unittest.TestCase):
    def test_unfilled_buy_is_not_booked_and_not_resent(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker()
            b.next_result = _sell_reply("PreSubmitted", oid="21")
            t, notify = _trader(tmp, b)
            cash0 = t.cash
            self.assertIsNone(t.process_signal(
                "6762.T", "TDK", "STRONG_BUY", 7, 1000.0, [], TS, atr=30.0))
            self.assertNotIn("6762.T", t.positions)
            self.assertEqual(t.cash, cash0)
            self.assertEqual(t.pending_orders["6762.T"]["side"], "BUY")
            t.process_signal("6762.T", "TDK", "STRONG_BUY", 7, 1000.0, [],
                             "2026-12-10 10:05:00", atr=30.0)
            self.assertEqual(len(b.placed), 1)
            notify.assert_not_called()

    def test_buy_fill_on_later_poll_opens_position_at_fill(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker()
            b.next_result = _sell_reply("PreSubmitted", oid="21")
            t, _ = _trader(tmp, b)
            cash0 = t.cash
            t.process_signal("6762.T", "TDK", "STRONG_BUY", 7, 1000.0, ["r"], TS, atr=30.0)
            shares = b.placed[0]["shares"]
            b.status["21"] = _sell_reply("Filled", shares, 1010.0, oid="21")
            (trade,) = t.poll_pending_orders("2026-12-10 12:30:02")
            pos = t.positions["6762.T"]
            self.assertEqual((pos.shares, pos.entry_price, pos.entry_atr),
                             (shares, 1010.0, 30.0))
            self.assertEqual(pos.signal_score, 7)
            self.assertEqual((trade["action"], trade["shares"]), ("BUY", shares))
            self.assertAlmostEqual(
                t.cash, cash0 - shares * 1010.0 - t._commission(shares * 1010.0))
            self.assertEqual(t.pending_orders, {})

    def test_partial_buy_then_rest_averages_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker()
            b.next_result = _sell_reply("Submitted", 100, 1000.0, oid="21")
            t, _ = _trader(tmp, b)
            cash0 = t.cash
            trade = t.process_signal("6762.T", "TDK", "BUY", 4, 1000.0, [], TS)
            self.assertEqual(b.placed[0]["shares"], 200)
            self.assertEqual(trade["shares"], 100)
            self.assertEqual(t.positions["6762.T"].shares, 100)
            b.status["21"] = _sell_reply("Filled", 200, 1005.0, oid="21")
            (trade,) = t.poll_pending_orders("2026-12-10 10:02:00")
            self.assertEqual((trade["shares"], trade["price"]), (100, 1010.0))
            pos = t.positions["6762.T"]
            self.assertEqual(pos.shares, 200)
            self.assertAlmostEqual(pos.entry_price, 1005.0)
            self.assertAlmostEqual(t.cash, cash0 - 201000 - t._commission(201000))

    def test_working_buy_takes_a_position_slot(self):
        for max_positions, expect_orders in ((1, 1), (2, 2)):
            with tempfile.TemporaryDirectory() as tmp:
                b = FakeBroker()
                b.next_result = _sell_reply("PreSubmitted", oid="21")
                t, _ = _trader(tmp, b, max_positions=max_positions)
                t.process_signal("6762.T", "TDK", "BUY", 4, 1000.0, [], TS)
                t.process_signal("8035.T", "TEL", "BUY", 4, 1000.0, [], TS)
                self.assertEqual(len(b.placed), expect_orders, max_positions)

    def test_budget_holds_back_unfilled_buy(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker()
            b.next_result = _sell_reply("PreSubmitted", oid="21")
            t, _ = _trader(tmp, b)
            t.process_signal("6762.T", "TDK", "BUY", 4, 1000.0, [], TS)
            shares = b.placed[0]["shares"]
            reserve = shares * 1000.0 * 1.05
            b.available = 500000.0
            b.orders = [{"ticker": "6762.T", "side": "BUY", "status": "PreSubmitted",
                         "remaining": shares}]
            self.assertAlmostEqual(t._live_buy_budget(), 500000.0 - reserve)
            b.available = 1e9
            self.assertAlmostEqual(t._live_buy_budget(), t.cash - reserve)


class ReviewFixTests(unittest.TestCase):
    """Problems found in review of the first version of this change."""

    def test_a_working_sell_is_saved_before_any_later_cycle(self):
        # The fast-stop loop saves only when a fill is booked: a working SELL
        # lived in memory only, and a restart re-sent it (double sell).
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = _sell_reply("Submitted")
            t, _ = _trader(tmp, b)
            _hold(t)
            t._save()
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            state = json.loads((Path(tmp) / "state.json").read_text())
            self.assertEqual(state["pending_orders"]["7203.T"]["order_id"], "7")
            restarted = PaperTrader(CFG, state_dir=Path(tmp), live_broker=b)
            restarted.check_stop_loss_take_profit({"7203.T": 890.0}, "2026-12-10 10:01:00")
            self.assertEqual(len(b.placed), 1)

    def _partly_filled_buy(self, tmp, b):
        b.next_result = _sell_reply("Submitted", 100, 1000.0, oid="31")
        t, notify = _trader(tmp, b, position_size_pct=0.3)
        t.process_signal("6762.T", "TDK", "BUY", 4, 1000.0, [], TS)
        self.assertEqual(b.placed[0]["shares"], 300)
        self.assertEqual(t.positions["6762.T"].shares, 100)
        b.held["6762.T"] = 100
        b.next_result = _sell_reply("Filled", 100, 895.0, oid="32")
        return t, notify

    def test_b_exit_cancels_rest_of_partly_filled_buy_then_sells(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(time, "sleep"):
            b = FakeBroker()
            t, notify = self._partly_filled_buy(tmp, b)
            b.on_cancel = _sell_reply("Cancelled", 100, 1000.0, oid="31")
            (trade,) = t.check_stop_loss_take_profit({"6762.T": 900.0}, "2026-12-10 10:05:00")
            self.assertEqual(b.cancelled, ["31"])
            self.assertEqual(b.placed[-1]["side"], "SELL")
            self.assertEqual(b.placed[-1]["shares"], 100)
            self.assertEqual(trade["reason"], "stop_loss")
            self.assertNotIn("6762.T", t.positions)
            self.assertEqual(t.pending_orders, {})
            notify.assert_not_called()  # our own cancel is not "ended unfilled"

    def test_b_unconfirmed_cancel_sells_on_a_later_cycle_without_recancelling(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(time, "sleep") as sleep:
            b = FakeBroker()
            t, _ = self._partly_filled_buy(tmp, b)
            b.status["31"] = _sell_reply("Submitted", 100, 1000.0, oid="31")
            t.check_stop_loss_take_profit({"6762.T": 900.0}, "2026-12-10 10:05:00")
            self.assertEqual(b.cancelled, ["31"])
            self.assertEqual(len(b.placed), 1)          # no SELL yet
            self.assertEqual(sleep.call_count, 5)       # bounded wait
            # The cancel request survives a restart.
            t = PaperTrader(CFG, state_dir=Path(tmp), live_broker=b)
            self.assertTrue(t.pending_orders["6762.T"]["cancel_requested_at"])
            # The cancel lands; meanwhile 100 more shares had filled.
            b.status["31"] = _sell_reply("Cancelled", 200, 1000.0, oid="31")
            b.held["6762.T"] = 200
            b.next_result = _sell_reply("Filled", 200, 895.0, oid="32")
            t.check_stop_loss_take_profit({"6762.T": 900.0}, "2026-12-10 10:06:00")
            self.assertEqual(b.cancelled, ["31"])       # not cancelled twice
            self.assertEqual(b.placed[-1]["shares"], 200)
            self.assertNotIn("6762.T", t.positions)

    def test_b_cancel_failure_holds_the_sell_and_alerts_once(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(time, "sleep"):
            b = FakeBroker()
            t, notify = self._partly_filled_buy(tmp, b)
            b.on_cancel = RuntimeError("cancel rejected")
            for minute in (5, 6, 7):
                t.check_stop_loss_take_profit({"6762.T": 900.0}, f"2026-12-10 10:0{minute}:00")
            self.assertEqual(len(b.placed), 1)
            self.assertEqual(notify.call_count, 1)
            self.assertIn("blocked by a working BUY", notify.call_args.args[0])

    def test_b_readonly_broker_skips_the_cancel_and_keeps_the_alert(self):
        # Issue #40: read-only is a configured state, not a cancel failure.
        # The cancel is not attempted and nothing alerts — and the one-time
        # alert is not used up, so a cancel that really fails after read-only
        # is lifted is still reported.
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(time, "sleep"):
            b = FakeBroker()
            t, notify = self._partly_filled_buy(tmp, b)
            b.readonly = True
            for minute in (5, 6, 7):
                t.check_stop_loss_take_profit({"6762.T": 900.0}, f"2026-12-10 10:0{minute}:00")
            self.assertEqual(b.cancelled, [])
            self.assertEqual(len(b.placed), 1)
            self.assertEqual(notify.call_count, 0)
            state = json.loads((Path(tmp) / "state.json").read_text())
            order = state["pending_orders"]["6762.T"]
            self.assertFalse(order.get("cancel_alerted"))
            self.assertFalse(order.get("cancel_requested_at"))
            # Restart with read-only off; the broker rejects the cancel.
            b.readonly = False
            b.on_cancel = RuntimeError("cancel rejected")
            t, notify = _trader(tmp, b, position_size_pct=0.3)
            for minute in (8, 9):
                t.check_stop_loss_take_profit({"6762.T": 900.0}, f"2026-12-10 10:0{minute}:00")
            self.assertEqual(b.cancelled, ["31", "31"])
            self.assertEqual(notify.call_count, 1)
            self.assertIn("blocked by a working BUY", notify.call_args.args[0])

    def test_b_working_sell_still_blocks_a_second_sell(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = _sell_reply("Submitted")
            t, _ = _trader(tmp, b)
            _hold(t)
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            t.check_stop_loss_take_profit({"7203.T": 880.0}, "2026-12-10 10:01:00")
            self.assertEqual(b.cancelled, [])
            self.assertEqual(len(b.placed), 1)

    def _full_book(self, tmp, b):
        t, _ = _trader(tmp, b, max_positions=2, rotation_enabled=True,
                       rotation_min_hold_hours=24, rotation_max_pnl_pct=-0.02,
                       rotation_min_score_margin=2)
        _hold(t, "7203.T", 1000.0)
        _hold(t, "9984.T", 1000.0)
        return t

    def test_c_rotation_waits_for_the_sell_to_fill(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100, "9984.T": 100})
            b.next_result = _sell_reply("Submitted", oid="41")
            t = self._full_book(tmp, b)
            prices = {"7203.T": 900.0, "9984.T": 1010.0}
            self.assertIsNone(t.process_signal("6762.T", "TDK", "STRONG_BUY", 9, 1000.0,
                                               [], TS, current_prices=prices))
            self.assertEqual([o["side"] for o in b.placed], ["SELL"])
            self.assertEqual(t._slots_used(), 2)
            # Once the SELL fills, the freed slot takes the next STRONG_BUY.
            b.status["41"] = _sell_reply("Filled", 100, 898.0, oid="41")
            t.poll_pending_orders("2026-12-10 10:01:00")
            b.next_result = _sell_reply("Filled", 200, 1000.0, oid="42")
            t.process_signal("6762.T", "TDK", "STRONG_BUY", 9, 1000.0, [],
                             "2026-12-10 10:05:00", current_prices=prices)
            self.assertEqual([o["side"] for o in b.placed], ["SELL", "BUY"])
            self.assertEqual(len(t.positions), 2)

    def test_c_rotation_buys_after_an_immediate_fill(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100, "9984.T": 100})
            b.next_result = _sell_reply("Filled", 100, 898.0, oid="41")
            t = self._full_book(tmp, b)
            b_results = iter([_sell_reply("Filled", 100, 898.0, oid="41"),
                              _sell_reply("Filled", 200, 1000.0, oid="42")])
            b.place_order = lambda **kw: (b.placed.append(kw), next(b_results))[1]
            trade = t.process_signal("6762.T", "TDK", "STRONG_BUY", 9, 1000.0, [], TS,
                                     current_prices={"7203.T": 900.0, "9984.T": 1010.0})
            self.assertEqual(trade["action"], "BUY")
            self.assertEqual(sorted(t.positions), ["6762.T", "9984.T"])

    def test_d_accepted_without_order_id_is_tracked_not_resent(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = {"status": "Submitted", "filled_shares": 0, "avg_fill_price": 0}
            t, notify = _trader(tmp, b)
            _hold(t)
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            t.check_stop_loss_take_profit({"7203.T": 890.0}, "2026-12-10 10:01:00")
            self.assertEqual(len(b.placed), 1)
            self.assertEqual(notify.call_count, 1)
            self.assertIn("without an order id", notify.call_args.args[0])
            # No id to poll and none in the order list yet: never polled as "".
            t.poll_pending_orders("2026-12-10 10:02:00")
            self.assertEqual(b.status_calls, [])
            self.assertIn("7203.T", t.pending_orders)
            # The order shows up in the broker's list: adopted, then booked.
            b.orders = [{"order_id": "55", "ticker": "7203.T", "side": "BUY", "status": "Filled"},
                        {"order_id": "77", "ticker": "7203.T", "side": "SELL",
                         "status": "Submitted"}]
            b.status["77"] = _sell_reply("Filled", 100, 897.0, oid="77")
            (trade,) = t.poll_pending_orders("2026-12-10 10:03:00")
            self.assertEqual(b.status_calls, ["77"])
            self.assertEqual((trade["shares"], trade["price"]), (100, 897.0))
            self.assertNotIn("7203.T", t.positions)

    def test_d_no_id_and_no_status_is_still_a_failure(self):
        # No sign the order exists at all: not tracked (failure alert, as before).
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            b.next_result = {"status": "", "filled_shares": 0}
            t, notify = _trader(tmp, b)
            _hold(t)
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            self.assertEqual(t.pending_orders, {})
            self.assertIn("FAILED", notify.call_args.args[0])


class ReviewRound2Tests(unittest.TestCase):
    """Second review of this change: orders that never end, past-day
    status failures, a fill reported before the status flips, rotation and
    re-lit BUY signals around working orders, replies without an id."""

    def _working_sell(self, tmp, status="Submitted"):
        b = FakeBroker({"7203.T": 100})
        b.next_result = _sell_reply(status)
        t, notify = _trader(tmp, b)
        _hold(t)
        t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
        self.assertIn("7203.T", t.pending_orders)
        return b, t, notify

    def test_2_status_stuck_non_terminal_is_dropped_after_its_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            b, t, notify = self._working_sell(tmp)
            b.status["7"] = _sell_reply("Submitted")       # never changes
            t.poll_pending_orders("2026-12-10 14:00:00")    # same day: kept
            self.assertIn("7203.T", t.pending_orders)
            notify.reset_mock()
            # Next day: the broker's list no longer has it -> dropped, alerted.
            # After two lists half a minute apart (issue #84): an order held
            # overnight may be missing from the first list of a session.
            t.poll_pending_orders("2026-12-11 09:00:30")
            self.assertIn("7203.T", t.pending_orders)
            notify.assert_not_called()
            t.poll_pending_orders("2026-12-11 09:01:00")
            self.assertEqual(t.pending_orders, {})
            notify.assert_called_once()
            self.assertIn("no longer in the broker's order list", notify.call_args.args[1])
            # The stop works again (5 days on it used to stay blocked).
            b.next_result = _sell_reply("Filled", 100, 860.0, oid="8")
            t.check_stop_loss_take_profit({"7203.T": 860.0}, "2026-12-11 09:01:00")
            self.assertEqual(len(b.placed), 2)
            self.assertNotIn("7203.T", t.positions)

    def test_2_past_day_order_still_listed_working_keeps_tracking(self):
        with tempfile.TemporaryDirectory() as tmp:
            b, t, _ = self._working_sell(tmp)
            b.status["7"] = _sell_reply("Submitted")
            b.orders = [{"order_id": "7", "ticker": "7203.T", "side": "SELL",
                         "status": "PreSubmitted", "filled": 0}]
            t.poll_pending_orders("2026-12-11 09:00:30")
            self.assertIn("7203.T", t.pending_orders)
            t.check_stop_loss_take_profit({"7203.T": 860.0}, "2026-12-11 09:01:00")
            self.assertEqual(len(b.placed), 1)

    def test_2_past_day_order_listed_as_ended_books_its_fills(self):
        with tempfile.TemporaryDirectory() as tmp:
            b, t, notify = self._working_sell(tmp)
            b.status["7"] = _sell_reply("Submitted")
            b.orders = [{"order_id": "7", "ticker": "7203.T", "side": "SELL",
                         "status": "Cancelled", "filled": 40, "avg_fill_price": 899.0}]
            notify.reset_mock()
            t.poll_pending_orders("2026-12-11 09:00:30")
            self.assertEqual(t.pending_orders, {})
            self.assertEqual(t.positions["7203.T"].shares, 60)
            self.assertIn("ended unfilled", notify.call_args.args[0])

    def test_6_one_failed_read_after_its_day_does_not_drop_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            b, t, notify = self._working_sell(tmp)
            b.status["7"] = RuntimeError("503")
            b.get_orders = mock.MagicMock(side_effect=RuntimeError("503"))
            notify.reset_mock()
            for i in (1, 2):
                t.poll_pending_orders(f"2026-12-11 09:0{i}:00")
                self.assertIn("7203.T", t.pending_orders, i)
                t.check_stop_loss_take_profit({"7203.T": 880.0}, f"2026-12-11 09:0{i}:30")
            self.assertEqual(len(b.placed), 1)        # no second SELL
            notify.assert_not_called()
            # The count survives a restart; the third failure in a row ends it.
            t = PaperTrader(CFG, state_dir=Path(tmp), live_broker=b, notify=notify)
            t.poll_pending_orders("2026-12-11 09:03:00")
            self.assertEqual(t.pending_orders, {})
            notify.assert_called_once()
            self.assertIn("could not be confirmed in 3 checks", notify.call_args.args[1])

    def test_6_failure_count_resets_when_the_list_is_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            b, t, _ = self._working_sell(tmp)
            b.status["7"] = RuntimeError("503")
            real = b.get_orders
            b.get_orders = mock.MagicMock(side_effect=RuntimeError("503"))
            t.poll_pending_orders("2026-12-11 09:01:00")
            t.poll_pending_orders("2026-12-11 09:02:00")
            b.orders = [{"order_id": "7", "ticker": "7203.T", "side": "SELL",
                         "status": "Submitted", "filled": 0}]
            b.get_orders = real
            t.poll_pending_orders("2026-12-11 09:03:00")   # listed: alive
            self.assertEqual(t.pending_orders["7203.T"]["check_failures"], 0)

    def test_6_failed_status_read_resolved_from_the_order_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            b, t, _ = self._working_sell(tmp)
            b.status["7"] = RuntimeError("order not found")
            b.orders = [{"order_id": "7", "ticker": "7203.T", "side": "SELL",
                         "status": "Filled", "filled": 100, "avg_fill_price": 897.0}]
            (trade,) = t.poll_pending_orders("2026-12-11 08:00:00")
            self.assertEqual((trade["shares"], trade["price"]), (100, 897.0))
            self.assertNotIn("7203.T", t.positions)
            self.assertEqual(t.pending_orders, {})

    def test_7_all_shares_booked_ends_tracking_whatever_the_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker()
            b.next_result = _sell_reply("PreSubmitted", oid="21")
            t, _ = _trader(tmp, b)
            t.process_signal("6762.T", "TDK", "BUY", 4, 1000.0, [], TS)
            b.status["21"] = _sell_reply("Submitted", 200, 1000.0, oid="21")  # lagging status
            t.poll_pending_orders("2026-12-10 10:01:00")
            self.assertEqual(t.positions["6762.T"].shares, 200)
            self.assertEqual(t.pending_orders, {})
            b.held["6762.T"] = 200
            b.next_result = _sell_reply("Filled", 200, 900.0, oid="22")
            t.check_stop_loss_take_profit({"6762.T": 900.0}, "2026-12-10 10:02:00")
            self.assertEqual([o["side"] for o in b.placed], ["BUY", "SELL"])
        # One share short: still tracked (boundary).
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker()
            b.next_result = _sell_reply("PreSubmitted", oid="21")
            t, _ = _trader(tmp, b)
            t.process_signal("6762.T", "TDK", "BUY", 4, 1000.0, [], TS)
            b.status["21"] = _sell_reply("Submitted", 199, 1000.0, oid="21")
            t.poll_pending_orders("2026-12-10 10:01:00")
            self.assertIn("6762.T", t.pending_orders)

    def test_4_repeated_strong_buys_never_exceed_max_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100, "9984.T": 100})
            t, _ = _trader(tmp, b, max_positions=2, rotation_enabled=True,
                           rotation_min_hold_hours=24, rotation_max_pnl_pct=-0.02,
                           rotation_min_score_margin=2)
            _hold(t, "7203.T", 1000.0)
            _hold(t, "9984.T", 1000.0)
            prices = {"7203.T": 900.0, "9984.T": 950.0}
            for i, new in enumerate(("6762.T", "8035.T", "6098.T", "4063.T")):
                b.next_result = _sell_reply("Submitted", oid=f"{50 + i}")
                t.process_signal(new, "X", "STRONG_BUY", 9, 1000.0, [],
                                 f"2026-12-10 10:0{i}:00", current_prices=prices)
                self.assertLessEqual(t._slots_used(), 2, new)
                self.assertLessEqual(len(t.positions), 2, new)
            # Each loser sold once (the pending one is not picked again), no BUY.
            self.assertEqual(sorted(o["ticker"] for o in b.placed), ["7203.T", "9984.T"])
            self.assertTrue(all(o["side"] == "SELL" for o in b.placed))

    def test_5_relit_buy_for_a_working_buy_does_not_rotate(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker({"7203.T": 100})
            t, _ = _trader(tmp, b, max_positions=2, rotation_enabled=True,
                           rotation_min_hold_hours=24, rotation_max_pnl_pct=-0.02,
                           rotation_min_score_margin=2)
            _hold(t, "7203.T", 1000.0)
            b.next_result = _sell_reply("PreSubmitted", oid="61")
            t.process_signal("6762.T", "TDK", "STRONG_BUY", 9, 1000.0, [], TS)
            self.assertEqual(t._slots_used(), 2)
            cash = t.cash
            # The same STRONG_BUY lights up again while its BUY is working.
            b.next_result = _sell_reply("Filled", 100, 950.0, oid="62")
            self.assertIsNone(t.process_signal(
                "6762.T", "TDK", "STRONG_BUY", 9, 1000.0, [], "2026-12-10 10:05:00",
                current_prices={"7203.T": 950.0}))
            self.assertEqual([o["side"] for o in b.placed], ["BUY"])  # loser not sold
            self.assertIn("7203.T", t.positions)
            self.assertEqual(t.cash, cash)

    def test_8_no_order_id_and_no_fill_is_never_silent(self):
        cases = {"Submitted": "tracked", "": "failure", "Cancelled": "failure",
                 "Filled": "booked"}
        for status, outcome in cases.items():
            with tempfile.TemporaryDirectory() as tmp:
                b = FakeBroker({"7203.T": 100})
                b.next_result = {"status": status, "filled_shares": 0, "avg_fill_price": 0}
                t, notify = _trader(tmp, b)
                _hold(t)
                actions = t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
                if outcome == "booked":
                    self.assertEqual(actions[0]["shares"], 100, status)
                    self.assertEqual(actions[0]["price"], 900.0, status)
                else:
                    self.assertEqual(notify.call_count, 1, status)
                    self.assertEqual("7203.T" in t.pending_orders,
                                     outcome == "tracked", status)

    def test_8_tws_status_read_processes_pending_events_first(self):
        b = IBKRBroker.__new__(IBKRBroker)
        b._lock = mock.MagicMock()
        b._ensure = lambda: None
        b._ib = mock.MagicMock()
        b._ib.trades.return_value = []
        b.get_order_status("7")
        self.assertEqual([c[0] for c in b._ib.method_calls][:2], ["sleep", "trades"])
        b._ib.sleep.assert_called_once_with(0)


class StateFileTests(unittest.TestCase):
    def test_ledger_without_pending_orders_still_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = {"initial_capital": 500000, "cash": 123.0,
                   "positions": {"7203.T": Position(
                       "7203.T", "Toyota", 1000.0, 100, TS, 5, []).to_dict()},
                   "trade_log": [], "daily_snapshots": [], "last_exit": {}}
            (Path(tmp) / "state.json").write_text(json.dumps(old))
            t = PaperTrader(CFG, state_dir=Path(tmp))
            self.assertEqual(t.pending_orders, {})
            self.assertEqual(t.positions["7203.T"].shares, 100)
            t._save()
            state = json.loads((Path(tmp) / "state.json").read_text())
            self.assertEqual(state["pending_orders"], {})
            self.assertEqual(state["cash"], 123.0)

    def test_paper_mode_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = PaperTrader(CFG, state_dir=Path(tmp))
            _hold(t)
            (trade,) = t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            self.assertEqual((trade["shares"], trade["price"]), (100, 900.0))
            self.assertNotIn("7203.T", t.positions)
            self.assertEqual(t.pending_orders, {})


class _FakeResult:
    def __init__(self, data):
        self.data = data


class AdapterOrderStatusTests(unittest.TestCase):
    def test_webapi_reads_cum_fill_and_status(self):
        b = ibkr_webapi.IBKRWebAPIBroker.__new__(ibkr_webapi.IBKRWebAPIBroker)
        b._lock = mock.MagicMock()
        client = mock.MagicMock()
        client.order_status.return_value = _FakeResult(
            {"order_status": "Submitted", "cum_fill": "50.0", "average_price": "905.0"})
        b._ensure = lambda: client
        b._ensure_brokerage_session = lambda c=None: None
        self.assertEqual(b.get_order_status(7), {
            "order_id": "7", "status": "Submitted", "filled_shares": 50,
            "avg_fill_price": 905.0})
        client.order_status.assert_called_once_with("7")
        client.order_status.return_value = _FakeResult({})
        self.assertEqual(b.get_order_status("7")["status"], "")

    def test_tws_finds_session_trade(self):
        b = IBKRBroker.__new__(IBKRBroker)
        b._lock = mock.MagicMock()
        b._ensure = lambda: None
        trade = SimpleNamespace(
            order=SimpleNamespace(orderId=7),
            orderStatus=SimpleNamespace(status="Filled", filled=100.0, avgFillPrice=898.0))
        b._ib = mock.MagicMock()
        b._ib.trades.return_value = [trade]
        self.assertEqual(b.get_order_status("7"), {
            "order_id": "7", "status": "Filled", "filled_shares": 100,
            "avg_fill_price": 898.0})
        self.assertEqual(b.get_order_status("8")["status"], "")


class MonitorPollTests(unittest.TestCase):
    def test_fast_loop_polls_even_with_no_open_position(self):
        m = mock.MagicMock()
        m.paper_trader.positions = {}
        m._is_trading_hours.return_value = True
        Monitor._run_fast_stop_check(m)
        m._poll_pending_orders.assert_called_once()
        m._held_price.assert_not_called()

    def test_polled_fills_are_announced(self):
        m = mock.MagicMock()
        m.tz = None
        m.currency_symbol = "¥"
        m.config = {}
        m.paper_trader.pending_orders = {"x": {}}
        sell = {"action": "SELL", "ticker": "7203.T", "name": "Toyota"}
        buy = {"action": "BUY", "ticker": "6762.T", "name": "TDK", "shares": 100,
               "price": 1010.0}
        m.paper_trader.poll_pending_orders.return_value = [sell, buy]
        Monitor._poll_pending_orders(m)
        m._notify_exit_action.assert_called_once_with(sell)
        m._notify.assert_called_once()
        self.assertIn("6762.T", m._notify.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
