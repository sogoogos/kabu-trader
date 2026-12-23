"""Alerts that are neither a storm nor silent, and a loop that survives.

Regression for issue #41:

1. A live SELL that kept failing alerted on every attempt: with the 60 s
   exit check, one LINE + email a minute.
2. A SELL that was not sent because the broker's positions could not be
   read only logged a line.
3. Nothing caught exceptions in the monitor loop: a malformed LLM reply
   ended the process.
4. The LINE push had no timeout, and a connection closed without a reply
   raised into the loop.
5. Reconcile: positions held only by the ledger were not alerted, the alert
   went to LINE only, cash was not compared, and a reconcile that could not
   run told nobody.
6. The daily summary needed LINE even though email is the fallback.
7. The broker watchdog and the Sunday reminder described the IB Gateway and
   its 2FA push while the broker is the OAuth Web API.

Added after the review of the pull request:

8. Reconcile compared the ledger with the broker's cached positions read
   only. With local-only positions alerted (5), a stale or empty cached
   read became a false "not at the broker" for every position.
9. An exit that raised kept the exits of the positions after it from being
   sent.
10. A failure that came back after days kept the alert interval the last
    incident had backed off to.

No network: brokers and notifiers are fakes, LINE is a socket on localhost.
"""

import io
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

from rich.console import Console

from kabu_trader import cli
from kabu_trader import llm_sentiment
from kabu_trader import monitor as monitor_mod
from kabu_trader import notifier as notifier_mod
from kabu_trader.brokers import is_webapi
from kabu_trader.llm_sentiment import LLMSentimentAnalyzer
from kabu_trader.monitor import Monitor
from kabu_trader.notifier import LineNotifier
from kabu_trader.paper_trader import LedgerError, PaperTrader, Position

CFG = {"initial_capital": 1000000, "commission_rate": 0.00088, "commission_min": 88,
       "position_size_pct": 0.1, "max_positions": 3, "shares_per_lot": 100,
       "stop_loss_pct": 0.05, "atr_stop_enabled": False,
       "trailing_stop_enabled": False, "max_hold_days": 0, "reentry_cooldown_days": 0}

REJECTED = {"order_id": "1", "status": "Rejected", "filled_shares": 0}
FILLED = {"order_id": "2", "status": "Filled", "filled_shares": 100,
          "avg_fill_price": 900.0}


def at(minute, day="2026-12-10"):
    """Timestamp `minute` minutes after 10:00 on `day`."""
    h, m = divmod(10 * 60 + minute, 60)
    return f"{day} {h:02d}:{m:02d}:00"


class Broker:
    """positions: dict or an Exception; place: reply dict, Exception, or a
    list of those consumed one per order (the last one repeats)."""

    readonly = False

    def __init__(self, positions=None, place=None):
        self.positions = {"7203.T": 100} if positions is None else positions
        self.place = place if place is not None else dict(FILLED)
        self.placed = []
        self.status = {}
        self.cancelled = []
        self.cancel_error = None

    def get_positions(self, fresh=False):
        if isinstance(self.positions, Exception):
            raise self.positions
        return [{"ticker": t, "shares": s} for t, s in self.positions.items()]

    def get_position_shares(self, ticker, fresh=True):
        if isinstance(self.positions, Exception):
            raise self.positions
        return self.positions.get(ticker, 0)

    def place_order(self, **kw):
        self.placed.append(kw)
        reply = self.place
        if isinstance(reply, list):
            reply = reply.pop(0) if len(reply) > 1 else reply[0]
        if isinstance(reply, Exception):
            raise reply
        return dict(reply)

    def get_order_status(self, order_id):
        return dict(self.status.get(str(order_id), {}))

    def cancel_order(self, order_id):
        if self.cancel_error is not None:
            raise self.cancel_error
        self.cancelled.append(str(order_id))
        self.status[str(order_id)] = {"status": "Cancelled", "filled_shares":
                                      self.status.get(str(order_id), {}).get("filled_shares", 0)}
        return True     # the broker took the request (issue #80: the answer is read)

    def get_orders(self):
        return []

    def get_account_summary(self):
        return {"AvailableFunds": 10_000_000}


class _LedgerCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        out = redirect_stdout(io.StringIO())
        self.out = out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)

    def trader(self, broker, **cfg):
        self.notify = mock.MagicMock(return_value=True)
        t = PaperTrader({**CFG, **cfg}, state_dir=Path(self._tmp.name),
                        live_broker=broker, notify=self.notify)
        self.hold(t)
        return t

    @staticmethod
    def hold(t, ticker="7203.T"):
        t.positions[ticker] = Position(ticker, "Toyota", 1000.0, 100,
                                       "2026-12-08 10:00:00", 5, [])

    def alerts(self):
        return [(c[0][0], c[0][1]) for c in self.notify.call_args_list]

    def subjects(self):
        return [s for s, _ in self.alerts()]

    def stop_check(self, t, minute, ticker="7203.T", day="2026-12-10"):
        return t.check_stop_loss_take_profit({ticker: 900.0}, at(minute, day))


class SellFailureAlertTests(_LedgerCase):
    def test_refused_order_alerts_three_times_in_ninety_minutes_not_ninety(self):
        for place in (RuntimeError("HTTP 500 order rejected"), REJECTED):
            with self.subTest(place=place):
                b = Broker(place=place)
                t = self.trader(b)
                for i in range(90):
                    self.stop_check(t, i)
                # The exit is retried every time; only the alert is limited.
                self.assertEqual(len(b.placed), 90)
                self.assertIn("7203.T", t.positions)
                self.assertEqual(self.subjects(), [
                    "[kabu-trader] Live SELL FAILED: 7203.T",
                    "[kabu-trader] Live SELL still failing: 7203.T (31 attempts)",
                    "[kabu-trader] Live SELL still failing: 7203.T (61 attempts)",
                ])
                for call in self.notify.call_args_list:
                    self.assertEqual(call[1], {"force_email": True})

    def test_unreadable_positions_alert_instead_of_a_log_line(self):
        b = Broker(positions=ConnectionError("positions endpoint down"))
        t = self.trader(b)
        for i in range(90):
            self.assertEqual(self.stop_check(t, i), [])
        self.assertEqual(b.placed, [])          # nothing is sent blind
        self.assertIn("7203.T", t.positions)    # and nothing is booked
        self.assertEqual(len(self.alerts()), 3)
        subject, body = self.alerts()[0]
        self.assertEqual(subject, "[kabu-trader] Live SELL FAILED: 7203.T")
        self.assertIn("stop_loss SELL for 7203.T failed", body)
        self.assertIn("positions could not be read", body)
        self.assertIn("no order was sent", body)
        self.assertIn("ConnectionError: positions endpoint down", body)

    def test_an_order_call_that_raised_is_not_reported_as_refused(self):
        # A timeout does not say whether the broker took the order.
        t = self.trader(Broker(place=TimeoutError("Reached max retries (3) for POST")))
        self.stop_check(t, 0)
        _, body = self.alerts()[0]
        self.assertIn("the broker did not confirm the order "
                      "(TimeoutError: Reached max retries (3) for POST)", body)
        self.assertNotIn("not accepted", body)

    def test_first_alert_says_what_happens_next(self):
        t = self.trader(Broker(place=RuntimeError("no trading permission")))
        self.stop_check(t, 0)
        (_, body), = self.alerts()
        self.assertIn("RuntimeError: no trading permission", body)
        self.assertIn("The position is kept", body)
        self.assertIn("retried on every check", body)
        self.assertIn("Next alert in 30 min", body)

    def test_repeat_alert_counts_the_attempts(self):
        t = self.trader(Broker(place=dict(REJECTED)))
        for i in range(31):
            self.stop_check(t, i)
        _, body = self.alerts()[1]
        self.assertIn("31 failed attempts since 2026-12-10 10:00:00", body)
        self.assertIn("30 since the last alert", body)
        self.assertIn("status=Rejected", body)

    def test_repeat_boundary_is_the_configured_minute(self):
        t = self.trader(Broker(place=dict(REJECTED)),
                        sell_failure_alert_repeat_minutes=10)
        self.stop_check(t, 0)
        self.stop_check(t, 9)
        self.assertEqual(len(self.alerts()), 1)
        self.stop_check(t, 10)
        self.assertEqual(len(self.alerts()), 2)
        self.stop_check(t, 19)
        self.assertEqual(len(self.alerts()), 2)
        self.stop_check(t, 20)
        self.assertEqual(len(self.alerts()), 3)

    def test_unusable_repeat_setting_means_the_default_not_a_storm(self):
        for bad in (None, "often", [5]):
            with self.subTest(bad=bad):
                t = self.trader(Broker(place=dict(REJECTED)),
                                sell_failure_alert_repeat_minutes=bad)
                self.assertEqual(t.sell_failure_alert_repeat_minutes, 30)
                for i in range(30):
                    self.stop_check(t, i)
                self.assertEqual(len(self.alerts()), 1)
        t = self.trader(Broker(place=dict(REJECTED)),
                        sell_failure_alert_repeat_minutes=-5)
        self.assertEqual(t.sell_failure_alert_repeat_minutes, 0)

    def test_zero_repeat_alerts_every_time_as_before(self):
        t = self.trader(Broker(place=dict(REJECTED)),
                        sell_failure_alert_repeat_minutes=0)
        for i in range(5):
            self.stop_check(t, i)
        self.assertEqual(len(self.alerts()), 5)
        self.assertNotIn("Next alert", self.alerts()[0][1])

    def test_each_ticker_has_its_own_alerts(self):
        b = Broker(positions={"7203.T": 100, "6758.T": 100}, place=dict(REJECTED))
        t = self.trader(b)
        self.hold(t, "6758.T")
        t.check_stop_loss_take_profit({"7203.T": 900.0}, at(0))
        t.check_stop_loss_take_profit({"7203.T": 900.0, "6758.T": 900.0}, at(1))
        self.assertEqual(self.subjects(), [
            "[kabu-trader] Live SELL FAILED: 7203.T",
            "[kabu-trader] Live SELL FAILED: 6758.T"])

    def test_a_fill_ends_the_streak_and_the_next_failure_alerts_at_once(self):
        b = Broker(place=[dict(REJECTED), dict(REJECTED), dict(FILLED),
                          dict(REJECTED)])
        t = self.trader(b)
        self.stop_check(t, 0)
        self.stop_check(t, 1)
        (trade,) = self.stop_check(t, 2)
        self.assertEqual(trade["action"], "SELL")
        self.assertNotIn("7203.T", t.positions)
        self.assertEqual(t._sell_failing, {})
        self.assertEqual(len(self.alerts()), 1)
        # Bought again, and its SELL fails three minutes after the first
        # alert: a new failure, not attempt 3 of the old one.
        self.hold(t)
        self.stop_check(t, 3)
        self.assertEqual(self.subjects()[1], "[kabu-trader] Live SELL FAILED: 7203.T")

    def test_a_failure_after_a_quiet_spell_is_a_new_failure(self):
        t = self.trader(Broker(place=dict(REJECTED)))
        self.stop_check(t, 0)
        self.stop_check(t, 1)
        # Same streak up to and including the repeat interval...
        self.stop_check(t, 31)
        self.assertEqual(self.subjects()[-1],
                         "[kabu-trader] Live SELL still failing: 7203.T (3 attempts)")
        # ...a new one after it.
        self.stop_check(t, 62)
        self.assertEqual(self.subjects()[-1], "[kabu-trader] Live SELL FAILED: 7203.T")
        self.assertIn("failed:", self.alerts()[-1][1])
        self.assertEqual(t._sell_failing["7203.T"]["failures"], 1)
        self.assertEqual(t._sell_failing["7203.T"]["since"], at(62))

    def test_quiet_spell_boundary(self):
        t = self.trader(Broker(place=dict(REJECTED)))
        self.stop_check(t, 0)
        self.stop_check(t, 30)       # exactly the interval: same streak
        self.assertEqual(t._sell_failing["7203.T"]["failures"], 2)
        t2 = self.trader(Broker(place=dict(REJECTED)))
        self.stop_check(t2, 0)
        self.stop_check(t2, 31)      # past it: new streak
        self.assertEqual(t2._sell_failing["7203.T"]["failures"], 1)

    def test_short_repeat_still_needs_fifteen_quiet_minutes(self):
        t = self.trader(Broker(place=dict(REJECTED)),
                        sell_failure_alert_repeat_minutes=5)
        self.stop_check(t, 0)
        self.stop_check(t, 15)
        self.assertEqual(t._sell_failing["7203.T"]["failures"], 2)
        self.stop_check(t, 31)
        self.assertEqual(t._sell_failing["7203.T"]["failures"], 1)

    def test_next_morning_alerts_again(self):
        t = self.trader(Broker(place=dict(REJECTED)))
        self.stop_check(t, 0, day="2026-12-10")
        self.stop_check(t, 1, day="2026-12-10")
        self.stop_check(t, -55, day="2026-12-11")   # 09:05 the next day
        self.assertEqual(self.subjects(), [
            "[kabu-trader] Live SELL FAILED: 7203.T",
            "[kabu-trader] Live SELL FAILED: 7203.T"])

    def test_a_time_that_cannot_be_read_never_silences_the_alert(self):
        t = self.trader(Broker(place=dict(REJECTED)))
        for _ in range(3):
            t._sell("7203.T", 900.0, "stop_loss", "not a time")
        self.assertEqual(len(self.alerts()), 3)

    def test_a_clock_that_went_backwards_alerts(self):
        t = self.trader(Broker(place=dict(REJECTED)))
        self.stop_check(t, 10)
        self.stop_check(t, 5)
        self.assertEqual(len(self.alerts()), 2)

    def test_a_different_kind_of_failure_alerts_at_once(self):
        # Five minutes of unreadable positions, then the order is refused
        # for a reason a human has to act on.
        b = Broker(positions=ConnectionError("503"))
        t = self.trader(b)
        for i in range(5):
            self.stop_check(t, i)
        self.assertEqual(self.subjects(), ["[kabu-trader] Live SELL FAILED: 7203.T"])
        b.positions = {"7203.T": 100}
        b.place = RuntimeError("no trading permission for TSE")
        for i in range(5, 29):
            self.stop_check(t, i)
        self.assertEqual(self.subjects(), [
            "[kabu-trader] Live SELL FAILED: 7203.T",
            "[kabu-trader] Live SELL failing for a new reason: 7203.T"])
        body = self.alerts()[1][1]
        self.assertIn("now for a different reason", body)
        self.assertIn("no trading permission for TSE", body)
        self.assertIn("6 failed attempts since 2026-12-10 10:00:00", body)
        # The interval restarts with that alert: 10:05 + 30 min.
        for i in range(29, 36):
            self.stop_check(t, i)
        self.assertEqual(len(self.alerts()), 3)
        self.assertEqual(self.subjects()[2],
                         "[kabu-trader] Live SELL still failing: 7203.T (36 attempts)")

    def test_a_kind_seen_before_in_the_streak_waits_for_the_interval(self):
        b = Broker(positions=ConnectionError("503"))
        t = self.trader(b)
        self.stop_check(t, 0)                              # positions
        b.positions = {"7203.T": 100}
        b.place = dict(REJECTED)
        self.stop_check(t, 1)                              # order: new kind
        b.positions = ConnectionError("503")
        for i in range(2, 20):                             # flapping between the two
            b.positions = ConnectionError("503") if i % 2 else {"7203.T": 100}
            self.stop_check(t, i)
        self.assertEqual(len(self.alerts()), 2)

    def test_three_kinds_are_three_alerts_at_most(self):
        b = Broker(positions=ConnectionError("503"))
        t = self.trader(b)
        self.stop_check(t, 0)                                           # positions
        b.positions = {"7203.T": 100}
        b.place = {"order_id": "7", "status": "Submitted", "filled_shares": 0}
        b.status["7"] = {"status": "Cancelled", "filled_shares": 0}
        self.stop_check(t, 1)
        t.poll_pending_orders(at(2))                                    # ended
        b.place = dict(REJECTED)
        self.stop_check(t, 3)                                           # order
        self.assertEqual(self.subjects(), [
            "[kabu-trader] Live SELL FAILED: 7203.T",
            "[kabu-trader] Live SELL failing for a new reason: 7203.T",
            "[kabu-trader] Live SELL failing for a new reason: 7203.T"])
        for i in range(4, 20):
            self.stop_check(t, i)
        self.assertEqual(len(self.alerts()), 3)

    def test_refused_and_rejected_are_the_same_kind(self):
        b = Broker(place=[RuntimeError("HTTP 500"), dict(REJECTED)])
        t = self.trader(b)
        self.stop_check(t, 0)
        self.stop_check(t, 1)
        self.assertEqual(len(self.alerts()), 1)

    def test_order_that_would_not_be_sent_anyway_is_not_a_failure(self):
        # Read-only broker (#58: a configured state, quiet) and a closed
        # market: with the positions unreadable on top, still no alert.
        b = Broker(positions=ConnectionError("503"))
        b.readonly = True
        t = self.trader(b)
        for i in range(3):
            self.assertEqual(self.stop_check(t, i), [])
        self.assertEqual(self.alerts(), [])
        self.assertEqual(t._sell_failing, {})

        b2 = Broker(positions=ConnectionError("503"))
        self.notify = mock.MagicMock(return_value=True)
        t2 = PaperTrader(CFG, state_dir=Path(self._tmp.name), live_broker=b2,
                         notify=self.notify, order_gate=lambda side: "market closed")
        self.hold(t2)
        for i in range(3):
            self.assertEqual(self.stop_check(t2, i), [])
        self.assertEqual(self.alerts(), [])
        self.assertEqual(b2.placed, [])

    def test_open_gate_does_not_silence_the_alert(self):
        b = Broker(positions=ConnectionError("503"))
        self.notify = mock.MagicMock(return_value=True)
        t = PaperTrader(CFG, state_dir=Path(self._tmp.name), live_broker=b,
                        notify=self.notify, order_gate=lambda side: None)
        self.hold(t)
        self.stop_check(t, 0)
        self.assertEqual(len(self.alerts()), 1)

    def test_signal_sell_failure_is_limited_too(self):
        t = self.trader(Broker(place=dict(REJECTED)))
        for i in range(5):
            t.process_signal("7203.T", "Toyota", "STRONG_SELL", -6, 990.0, [], at(i))
        (subject, body), = self.alerts()
        self.assertIn("signal SELL for 7203.T failed", body)

    def test_order_the_broker_accepts_and_then_ends_is_limited_too(self):
        b = Broker(place={"order_id": "7", "status": "Submitted", "filled_shares": 0})
        b.status["7"] = {"status": "Cancelled", "filled_shares": 0}
        t = self.trader(b)
        for i in range(10):
            self.stop_check(t, 2 * i)          # accepted, kept as working
            t.poll_pending_orders(at(2 * i + 1))   # broker ended it unfilled
        self.assertEqual(len(b.placed), 10)
        self.assertEqual(self.subjects(),
                         ["[kabu-trader] Live SELL order ended unfilled: 7203.T"])
        body = self.alerts()[0][1]
        self.assertIn("ended Cancelled with 0/100 shares filled", body)
        self.assertIn("stop_loss SELL for 7203.T failed", body)

    def test_buy_that_ends_unfilled_keeps_its_own_alert(self):
        b = Broker(positions={})
        t = self.trader(b)
        t.pending_orders["6758.T"] = {
            "order_id": "9", "side": "BUY", "shares": 100, "filled": 0,
            "filled_value": 0.0, "signal_price": 500.0, "submitted_at": at(0)}
        b.status["9"] = {"status": "Cancelled", "filled_shares": 0}
        t.poll_pending_orders(at(1))
        self.assertEqual(self.subjects(),
                         ["[kabu-trader] Live BUY order ended unfilled: 6758.T"])
        self.assertEqual(t._sell_failing, {})

    def test_buy_failure_alert_is_unchanged(self):
        b = Broker(positions={}, place=RuntimeError("no cash"))
        t = self.trader(b)
        del t.positions["7203.T"]
        t.process_signal("6758.T", "Sony", "STRONG_BUY", 7, 500.0, [], at(0))
        self.assertEqual(self.subjects(),
                         ["[kabu-trader] Live BUY order FAILED: 6758.T"])

    def test_paper_ledger_has_nothing_to_alert(self):
        notify = mock.MagicMock()
        t = PaperTrader(CFG, state_dir=Path(self._tmp.name), notify=notify)
        self.hold(t)
        (trade,) = t.check_stop_loss_take_profit({"7203.T": 900.0}, at(0))
        self.assertEqual(trade["reason"], "stop_loss")
        notify.assert_not_called()

    def test_alert_that_cannot_be_sent_does_not_stop_the_retry(self):
        b = Broker(place=dict(REJECTED))
        t = self.trader(b)
        self.notify.side_effect = RuntimeError("LINE and email both down")
        self.assertEqual(self.stop_check(t, 0), [])
        self.assertEqual(self.stop_check(t, 1), [])
        self.assertEqual(len(b.placed), 2)


class SaveFailingTests(_LedgerCase):
    """A failed ledger save neither stops the exits nor lets the ledger keep
    opening positions that exist only in memory."""

    DISK_FULL = OSError(28, "No space left on device")
    FILL = {"order_id": "5", "status": "Filled", "filled_shares": 100,
            "avg_fill_price": 500.0}

    def _no_disk(self):
        return mock.patch("kabu_trader.paper_trader._atomic_write",
                          side_effect=self.DISK_FULL)

    def _buy(self, t, ticker, minute=0):
        return t.process_signal(ticker, ticker, "STRONG_BUY", 7, 500.0, [], at(minute))

    def test_failed_save_stops_new_buys_until_a_save_works(self):
        b = Broker(positions={}, place=dict(self.FILL))
        t = self.trader(b)
        del t.positions["7203.T"]
        self.assertFalse(t.save_failing)
        with self._no_disk():
            # The order in flight when the disk filled up is booked in
            # memory and returned, so that it is announced.
            trade = self._buy(t, "6758.T")
            self.assertEqual((trade["action"], trade["ticker"]), ("BUY", "6758.T"))
            self.assertTrue(t.save_failing)
            self.assertIn("6758.T", t.positions)
            self.assertEqual(len(b.placed), 1)
            # No further position is opened while saving fails.
            self.assertIsNone(self._buy(t, "9432.T", 1))
            self.assertEqual(len(b.placed), 1)
            self.assertNotIn("9432.T", t.positions)
            self.assertIn("BUY 9432.T not sent: the ledger cannot be saved (OSError",
                          self.out.getvalue())
        # The disk works again: the very next signal buys.
        trade = self._buy(t, "9432.T", 2)
        self.assertEqual(trade["action"], "BUY")
        self.assertFalse(t.save_failing)
        self.assertEqual(len(b.placed), 2)
        reloaded = PaperTrader(CFG, state_dir=Path(self._tmp.name), live_broker=b)
        self.assertEqual(sorted(reloaded.positions), ["6758.T", "9432.T"])

    def test_every_due_exit_goes_out_in_the_same_check_and_is_returned(self):
        tickers = ["7203.T", "6758.T", "9984.T"]
        b = Broker(positions={t: 100 for t in tickers}, place=dict(self.FILL))
        t = self.trader(b)
        for ticker in tickers[1:]:
            self.hold(t, ticker)
        with self._no_disk():
            sold = t.check_stop_loss_take_profit({x: 900.0 for x in tickers}, at(0))
        self.assertEqual(sorted(a["ticker"] for a in sold), sorted(tickers))
        self.assertEqual([o["side"] for o in b.placed], ["SELL"] * 3)
        self.assertEqual(t.positions, {})
        self.assertTrue(t.save_failing)
        # One alert about the ledger, not one per failed save.
        self.assertEqual(self.subjects(), ["[kabu-trader] Ledger could NOT be saved"])
        body = self.alerts()[0][1]
        self.assertIn("OSError: [Errno 28] No space left on device", body)
        self.assertIn("Do NOT restart the monitor", body)
        self.assertIn("no new position is opened; exits go on", body)

    def test_alert_repeats_hourly_and_the_end_is_announced(self):
        b = Broker()
        t = self.trader(b)
        clock = [1000.0]
        with mock.patch("kabu_trader.paper_trader.time.time", lambda: clock[0]):
            with self._no_disk():
                for i in range(61):                       # a save a minute
                    t.positions["7203.T"].high_water_mark = 2000.0 + i
                    t.check_stop_loss_take_profit({"7203.T": 1000.0}, at(i))
                    if i == 59:
                        self.assertEqual(len(self.alerts()), 1)   # 59 min: not yet
                    clock[0] += 60
                self.assertEqual(self.subjects(), [
                    "[kabu-trader] Ledger could NOT be saved"] * 2)
                self.assertIn("61 failed save(s)", self.alerts()[1][1])
            t.positions["7203.T"].high_water_mark = 3000.0
            t.check_stop_loss_take_profit({"7203.T": 1000.0}, at(61))
        self.assertFalse(t.save_failing)
        self.assertEqual(self.subjects()[-1], "[kabu-trader] Ledger saved again")
        self.assertIn("after 61 failed save(s)", self.alerts()[-1][1])
        self.assertEqual(len(self.alerts()), 3)
        # And a later working save says nothing.
        t.positions["7203.T"].high_water_mark = 4000.0
        t.check_stop_loss_take_profit({"7203.T": 1000.0}, at(62))
        self.assertEqual(len(self.alerts()), 3)

    def test_a_later_spell_counts_from_one_and_is_quiet_within_the_hour(self):
        t = self.trader(Broker())
        clock = [1000.0]

        def failed_check(minute):
            with self._no_disk():
                t.positions["7203.T"].high_water_mark += 1
                t.check_stop_loss_take_profit({"7203.T": 1000.0}, at(minute))

        def working_check(minute):
            t.positions["7203.T"].high_water_mark += 1
            t.check_stop_loss_take_profit({"7203.T": 1000.0}, at(minute))

        with mock.patch("kabu_trader.paper_trader.time.time", lambda: clock[0]):
            for i in range(3):
                failed_check(i)
            working_check(3)
            self.assertEqual(self.subjects(), [
                "[kabu-trader] Ledger could NOT be saved",
                "[kabu-trader] Ledger saved again"])
            self.assertIn("after 3 failed save(s)", self.alerts()[1][1])
            # Ten minutes later it fails again, twice: inside the hour, so
            # no second alert, and then no "saved again" for it either.
            clock[0] += 600
            failed_check(13)
            failed_check(14)
            self.assertEqual(t._save_failures, 2)
            working_check(15)
            self.assertEqual(len(self.alerts()), 2)
            self.assertIn("Ledger: saved again after 2 failed save(s)", self.out.getvalue())
            # A spell after the hour is alerted again, with its own count.
            clock[0] += 3600
            failed_check(80)
            self.assertEqual(self.subjects()[-1], "[kabu-trader] Ledger could NOT be saved")
            self.assertIn("; 1 failed save(s) since", self.alerts()[-1][1])

    def _partly_filled_buy(self, b):
        """100 of a 200-share BUY filled, the rest still working; stop due."""
        t = self.trader(b)
        t.pending_orders["7203.T"] = {
            "order_id": "9", "side": "BUY", "shares": 200, "filled": 100,
            "filled_value": 100000.0, "signal_price": 1000.0, "submitted_at": at(0),
            "name": "Toyota", "score": 5, "reasons": [], "atr": None}
        b.status["9"] = {"status": "Submitted", "filled_shares": 100,
                         "avg_fill_price": 1000.0}
        return t

    def test_exit_through_a_working_buy_is_not_cut_short_by_a_failed_save(self):
        b = Broker()
        t = self._partly_filled_buy(b)
        with self._no_disk():
            (sale,) = self.stop_check(t, 1)
        self.assertEqual(b.cancelled, ["9"])                     # the BUY was cancelled
        self.assertEqual([o["side"] for o in b.placed], ["SELL"])    # and the stop sent
        self.assertEqual(sale["reason"], "stop_loss")
        self.assertEqual(t.pending_orders, {})
        self.assertTrue(t.save_failing)

    def test_cancel_that_fails_still_alerts_when_the_save_fails_too(self):
        b = Broker()
        b.cancel_error = RuntimeError("cancel refused")
        t = self._partly_filled_buy(b)
        with self._no_disk():
            self.assertEqual(self.stop_check(t, 1), [])
        self.assertEqual(b.placed, [])
        self.assertIn("[kabu-trader] Live exit blocked by a working BUY: 7203.T",
                      self.subjects())
        self.assertTrue(t.pending_orders["7203.T"]["cancel_alerted"])

    def test_cancel_not_confirmed_yet_waits_without_raising(self):
        b = Broker()
        t = self._partly_filled_buy(b)
        # Taken by the broker, no status change.
        b.cancel_order = lambda order_id: b.cancelled.append(str(order_id)) or True
        with self._no_disk(), mock.patch("kabu_trader.paper_trader.time.sleep"):
            self.assertEqual(self.stop_check(t, 1), [])
        self.assertEqual(b.cancelled, ["9"])
        self.assertEqual(b.placed, [])
        self.assertEqual(t.pending_orders["7203.T"]["cancel_requested_at"], at(1))

    def test_fills_of_working_orders_are_still_returned(self):
        b = Broker()
        t = self.trader(b)
        t.pending_orders["7203.T"] = {
            "order_id": "9", "side": "SELL", "shares": 100, "filled": 0,
            "filled_value": 0.0, "signal_price": 900.0, "submitted_at": at(0),
            "reason": "stop_loss"}
        b.status["9"] = {"status": "Filled", "filled_shares": 100, "avg_fill_price": 899.0}
        with self._no_disk():
            (trade,) = t.poll_pending_orders(at(1))
        self.assertEqual((trade["action"], trade["price"]), ("SELL", 899.0))
        self.assertEqual(t.pending_orders, {})
        self.assertTrue(t.save_failing)

    def test_snapshot_and_corporate_actions_do_not_raise_either(self):
        t = self.trader(Broker())
        with self._no_disk():
            t.take_daily_snapshot({"7203.T": 1000.0}, at(0))
            t.apply_corporate_actions({"7203.T": {
                "splits": [{"date": "2026-12-09", "ratio": 2.0}], "dividends": []}})
        self.assertTrue(t.save_failing)
        self.assertEqual(t.positions["7203.T"].shares, 200)

    def test_exit_check_with_nothing_to_sell_marks_it_and_does_not_raise(self):
        t = self.trader(Broker())
        with self._no_disk():
            t.positions["7203.T"].high_water_mark = 1200.0      # something to save
            self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 1000.0}, at(0)), [])
        self.assertTrue(t.save_failing)

    def test_paper_ledger_holds_buys_too_and_only_logs(self):
        notify = mock.MagicMock()
        t = PaperTrader(CFG, state_dir=Path(self._tmp.name), notify=notify)
        with self._no_disk():
            self.assertEqual(self._buy(t, "6758.T")["action"], "BUY")
            self.assertIsNone(self._buy(t, "9432.T", 1))
            self.assertEqual(sorted(t.positions), ["6758.T"])
        self.assertIn("Ledger: save failed (OSError", self.out.getvalue())
        self._buy(t, "9432.T", 2)
        self.assertEqual(sorted(t.positions), ["6758.T", "9432.T"])
        self.assertIn("Ledger: saved again after", self.out.getvalue())

    def test_no_rotation_while_saving_fails(self):
        b = Broker(positions={"7203.T": 100})
        t = self.trader(b, max_positions=1, rotation_enabled=True,
                        rotation_min_hold_hours=0, rotation_min_score_margin=0)
        t.save_failing = True
        with self._no_disk():
            action = t.process_signal(
                "6758.T", "Sony", "STRONG_BUY", 9, 500.0, [], at(0),
                current_prices={"7203.T": 970.0, "6758.T": 500.0})
        self.assertIsNone(action)
        self.assertEqual(b.placed, [])              # the loser was not sold
        self.assertIn("7203.T", t.positions)

    def test_rotation_works_when_saving_does(self):
        b = Broker(positions={"7203.T": 100})
        t = self.trader(b, max_positions=1, rotation_enabled=True,
                        rotation_min_hold_hours=0, rotation_min_score_margin=0)
        t.process_signal("6758.T", "Sony", "STRONG_BUY", 9, 500.0, [], at(0),
                         current_prices={"7203.T": 970.0, "6758.T": 500.0})
        self.assertEqual([o["side"] for o in b.placed], ["SELL", "BUY"])

    def test_ledger_that_cannot_be_serialized_holds_buys_too(self):
        t = PaperTrader(CFG, state_dir=Path(self._tmp.name))
        self._buy(t, "6758.T")
        t.trade_log.append({"action": "NOTE", "what": object()})    # not JSON
        with self.assertRaises(TypeError):
            t._save()
        self.assertTrue(t.save_failing)
        self.assertIsNone(self._buy(t, "9432.T", 1))
        self.assertEqual(sorted(t.positions), ["6758.T"])
        # Refused by the BUY itself, with the reason in the log.
        self.assertIn("BUY 9432.T not sent: the ledger cannot be saved (TypeError",
                      self.out.getvalue())
        t.trade_log.pop()
        self._buy(t, "9432.T", 2)
        self.assertEqual(sorted(t.positions), ["6758.T", "9432.T"])
        self.assertFalse(t.save_failing)

    def test_csv_failure_counts_as_a_failed_save(self):
        t = PaperTrader(CFG, state_dir=Path(self._tmp.name))
        self._buy(t, "6758.T")
        with mock.patch.object(t, "_save_trades_csv", side_effect=self.DISK_FULL):
            with self.assertRaises(OSError):
                t._save()
        self.assertTrue(t.save_failing)
        t._save()
        self.assertFalse(t.save_failing)

    def test_reset_still_raises(self):
        t = PaperTrader(CFG, state_dir=Path(self._tmp.name))
        with self._no_disk():
            with self.assertRaises(OSError):
                t.reset()

    def test_nothing_is_alerted_while_orders_are_on_hold(self):
        t = self.trader(Broker())
        t.ledger_recovery = "loaded from the previous copy"     # on hold (#59)
        with self._no_disk():
            self.assertIs(t._save_soft(), True)                 # nothing is written
        self.assertFalse(t.save_failing)
        self.assertEqual(self.alerts(), [])


# --------------------------------------------------------------------------
# LLM reply parsing
# --------------------------------------------------------------------------

GOOD = {"score": 2, "confidence": 0.8, "reasoning": "ok", "key_factors": ["a"]}
NEWS = {"1111.T": ("A", []), "2222.T": ("B", [])}


def _analyzer(reply):
    a = LLMSentimentAnalyzer.__new__(LLMSentimentAnalyzer)
    a.enabled = True
    a._cache_path = None
    a._cache = {}
    a._rate_limited_until = 0.0
    a.model = "x"
    a.client = mock.MagicMock()
    msg = mock.MagicMock()
    msg.content = reply if isinstance(reply, str) else json.dumps(reply)
    a.client.chat.completions.create.return_value = mock.MagicMock(
        choices=[mock.MagicMock(message=msg)])
    return a


class LLMBatchParsingTests(unittest.TestCase):
    def _batch(self, reply):
        a = _analyzer(reply)
        with redirect_stdout(io.StringIO()) as out:
            result = a.analyze_batch(NEWS)
        return a, result, out.getvalue()

    def test_malformed_entry_is_dropped_and_the_rest_kept(self):
        bad_entries = {
            "null score": {"score": None, "confidence": 0.5},
            "text score": {"score": "3 (bullish)"},
            "text confidence": {"score": 1, "confidence": "high"},
            "list score": {"score": [3]},
            "bool score": {"score": True},
            "null confidence": {"score": 1, "confidence": None},
        }
        for label, bad in bad_entries.items():
            with self.subTest(label):
                a, result, out = self._batch({"1111.T": bad, "2222.T": GOOD})
                self.assertEqual(sorted(result), ["2222.T"])
                self.assertEqual(result["2222.T"]["score"], 2)
                # Not cached either: the ticker is asked again next refresh.
                self.assertEqual(sorted(a._cache), ["2222.T"])
                self.assertIn("unusable entry for 1111.T skipped", out)

    def test_non_finite_numbers_are_dropped(self):
        for literal in ("NaN", "Infinity", "-Infinity", "1e999"):
            with self.subTest(literal):
                reply = ('{"1111.T": {"score": %s}, "2222.T": %s}'
                         % (literal, json.dumps(GOOD)))
                _, result, _ = self._batch(reply)
                self.assertEqual(sorted(result), ["2222.T"])
                reply = ('{"1111.T": {"score": 1, "confidence": %s}, "2222.T": %s}'
                         % (literal, json.dumps(GOOD)))
                _, result, _ = self._batch(reply)
                self.assertEqual(sorted(result), ["2222.T"])

    def test_reply_that_is_not_an_object_yields_nothing(self):
        for reply in ([GOOD], "3", "null", '"text"'):
            with self.subTest(reply=reply):
                a, result, out = self._batch(reply)
                self.assertEqual(result, {})
                self.assertEqual(a._cache, {})
                self.assertIn("LLM batch analysis failed", out)

    def test_what_parsed_before_still_parses_the_same(self):
        _, result, _ = self._batch({
            "1111.T": {"score": "3", "confidence": "0.25"},
            "2222.T": {"score": 9.7, "confidence": 7}})
        self.assertEqual((result["1111.T"]["score"], result["1111.T"]["confidence"]),
                         (3, 0.25))
        self.assertIs(type(result["1111.T"]["score"]), int)
        # Clamped to the documented ranges, truncated like int() did.
        self.assertEqual((result["2222.T"]["score"], result["2222.T"]["confidence"]),
                         (5, 1.0))
        _, result, _ = self._batch({"1111.T": {"score": -3.9}, "2222.T": {}})
        self.assertEqual(result["1111.T"]["score"], -3)
        self.assertEqual(result["1111.T"]["confidence"], 0.5)   # default
        self.assertEqual((result["2222.T"]["score"], result["2222.T"]["confidence"]),
                         (0, 0.5))

    def test_entry_that_is_not_an_object_is_skipped_as_before(self):
        _, result, _ = self._batch({"1111.T": "bullish", "2222.T": GOOD})
        self.assertEqual(sorted(result), ["2222.T"])

    def test_refresh_survives_a_malformed_batch(self):
        a = _analyzer({"1111.T": {"score": "3 (bullish)"}, "2222.T": GOOD})
        with mock.patch("kabu_trader.news_fetcher.fetch_stock_news", return_value=[]), \
                redirect_stdout(io.StringIO()):
            result = a.analyze_multiple(["1111.T", "2222.T"], {})
        self.assertEqual(sorted(result), ["2222.T"])


class LLMClientTimeoutTests(unittest.TestCase):
    def _build(self, cfg):
        fake_openai = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"openai": fake_openai}), \
                redirect_stdout(io.StringIO()):
            LLMSentimentAnalyzer({"enabled": True, "api_key": "k", **cfg})
        return fake_openai.OpenAI.call_args[1]

    def test_client_gets_a_short_timeout_and_one_retry(self):
        kwargs = self._build({})
        self.assertEqual(kwargs["timeout"], 60)
        self.assertEqual(kwargs["max_retries"], 1)
        self.assertEqual(kwargs["api_key"], "k")

    def test_both_can_be_configured(self):
        kwargs = self._build({"timeout_seconds": 20, "max_retries": 0})
        self.assertEqual((kwargs["timeout"], kwargs["max_retries"]), (20, 0))


# --------------------------------------------------------------------------
# LINE push
# --------------------------------------------------------------------------

class _Server:
    """One-connection-at-a-time TCP server on localhost. `handler(conn)`
    decides what the peer sees."""

    def __init__(self, handler):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port = self.sock.getsockname()[1]
        self.conns = []
        self._handler = handler
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.conns.append(conn)
            try:
                self._handler(conn)
            except OSError:
                pass

    def close(self):
        for c in self.conns:
            try:
                c.close()
            except OSError:
                pass
        self.sock.close()


def _read_request(conn):
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(4096)
        if not chunk:
            break
        data += chunk
    return data


def _reply(status_line, headers=b""):
    def handler(conn):
        _read_request(conn)
        conn.sendall(b"HTTP/1.1 " + status_line + b"\r\n" + headers
                     + b"Content-Length: 2\r\nConnection: close\r\n\r\n{}")
        conn.close()
    return handler


class LineSendTests(unittest.TestCase):
    def _send(self, handler, timeout=0.5):
        server = _Server(handler)
        self.addCleanup(server.close)
        n = LineNotifier({"enabled": True, "channel_access_token": "t",
                          "user_id": "u", "timeout_seconds": timeout})
        url = f"http://127.0.0.1:{server.port}/push"
        t0 = time.monotonic()
        with mock.patch.object(notifier_mod, "LINE_API_URL", url), \
                redirect_stdout(io.StringIO()) as out:
            result = n.send("hello")
        return result, time.monotonic() - t0, out.getvalue(), n

    def test_server_that_does_not_answer_costs_the_timeout_not_the_loop(self):
        def handler(conn):
            # Holds the connection open without a reply, far longer than
            # the 0.5 s timeout. It does let go in the end, so that a send
            # without a timeout fails this test instead of hanging it.
            _read_request(conn)
            time.sleep(3)
            conn.close()
        result, took, out, _ = self._send(handler)
        self.assertIs(result, False)
        self.assertGreaterEqual(took, 0.4)
        self.assertLess(took, 2)
        self.assertIn("LINE send failed", out)

    def test_connection_closed_without_a_reply_returns_false(self):
        def handler(conn):
            _read_request(conn)
            conn.close()
        result, _, out, _ = self._send(handler)
        self.assertIs(result, False)
        self.assertIn("LINE send failed", out)

    def test_reply_that_is_not_http_returns_false(self):
        def handler(conn):
            _read_request(conn)
            conn.sendall(b"\x00\x01garbage\r\n\r\n")
            conn.close()
        result, _, _, _ = self._send(handler)
        self.assertIs(result, False)

    def test_connection_refused_returns_false(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()                       # nothing listens here now
        n = LineNotifier({"enabled": True, "channel_access_token": "t", "user_id": "u"})
        with mock.patch.object(notifier_mod, "LINE_API_URL", f"http://127.0.0.1:{port}/"), \
                redirect_stdout(io.StringIO()):
            self.assertIs(n.send("x"), False)

    def test_ok_reply_is_true(self):
        result, _, _, _ = self._send(_reply(b"200 OK"))
        self.assertIs(result, True)

    def test_server_error_is_false(self):
        result, _, out, _ = self._send(_reply(b"500 Internal Server Error"))
        self.assertIs(result, False)
        self.assertIn("HTTP 500", out)

    def test_rate_limit_still_backs_off(self):
        result, _, _, n = self._send(_reply(b"429 Too Many Requests", b"Retry-After: 120\r\n"))
        self.assertIs(result, False)
        self.assertGreater(n._rate_limited_until, time.time() + 100)
        self.assertLess(n._rate_limited_until, time.time() + 130)

    def test_default_timeout_is_ten_seconds(self):
        n = LineNotifier({"enabled": True, "channel_access_token": "t", "user_id": "u"})
        self.assertEqual(n.timeout, 10)
        seen = {}

        def fake_urlopen(req, timeout=None):
            seen["timeout"] = timeout
            raise OSError("stop here")
        with mock.patch.object(notifier_mod, "urlopen", fake_urlopen), \
                redirect_stdout(io.StringIO()):
            self.assertIs(n.send("x"), False)
        self.assertEqual(seen["timeout"], 10)


# --------------------------------------------------------------------------
# Monitor loop
# --------------------------------------------------------------------------

class _Stop(BaseException):
    """Ends the endless loop from inside a fake sleep."""


def _monitor(broker_type=None, repeat=None):
    m = Monitor.__new__(Monitor)
    m.market_name = "JP"
    m.tz = ZoneInfo("Asia/Tokyo")
    m.monitor_config = {"trading_hours_start": "09:00", "trading_hours_end": "15:00",
                        "fast_stop_interval_seconds": 60, "interval_seconds": 300,
                        "timezone": "Asia/Tokyo"}
    if repeat is not None:
        m.monitor_config["error_alert_repeat_seconds"] = repeat
    m.config = {"broker": {"enabled": True, "type": broker_type}} if broker_type else {}
    m.console = mock.MagicMock()
    m.currency_symbol = "¥"
    m.watchlist = []
    m.names = {}
    m._last_fast_stop = 0.0
    m._in_fast_stop = False
    m._last_summary_date = ""
    m._last_sunday_reminder_date = ""
    m._broker_down_since = None
    m._broker_alerted_at = 0.0
    m.paper_trader = None
    m.line = mock.MagicMock(enabled=True)
    m.email = mock.MagicMock(enabled=True)
    m.fetcher = mock.MagicMock()
    m._notify = mock.MagicMock(return_value=True)
    return m


def _now(year, month, day, hour, minute):
    class _DT(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(year, month, day, hour, minute, tzinfo=tz)
    return mock.patch.object(monitor_mod, "datetime", _DT)


def _boom(exc):
    def fn(*a, **k):
        raise exc
    return fn


OFF_HOURS_STEPS = ["_poll_pending_orders", "_check_breaking_news", "_refresh_sentiment",
                   "_refresh_earnings", "_check_corporate_actions", "_send_daily_summary",
                   "_send_sunday_reminder", "_check_broker_health", "_check_gap_risk",
                   "_auto_retrain"]


class _MonitorCase(unittest.TestCase):
    def setUp(self):
        out = redirect_stdout(io.StringIO())
        self.out = out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)

    def subjects(self, m):
        return [c[0][0] for c in m._notify.call_args_list]


class LoopSurvivesTests(_MonitorCase):
    def _loop(self, m, rounds):
        """Run run_continuous for `rounds` sleeps; returns the sleep count."""
        sleeps = []

        def sleep(interval):
            sleeps.append(interval)
            if len(sleeps) >= rounds:
                raise _Stop()
        m._sleep_with_fast_stops = sleep
        with mock.patch.object(monitor_mod, "calendar_available", lambda: True):
            with self.assertRaises(_Stop):
                m.run_continuous()
        return sleeps

    def test_cycle_that_raises_does_not_end_the_loop(self):
        m = _monitor()
        m._is_trading_hours = lambda: True
        m._check_broker_health = mock.MagicMock()
        m._check_breaking_news = mock.MagicMock()
        m._trade_cycle = mock.MagicMock(side_effect=ValueError(
            "invalid literal for int() with base 10: '3 (bullish)'"))
        sleeps = self._loop(m, 12)
        self.assertEqual(m._trade_cycle.call_count, 12)
        # Every round still sleeps the full interval: no busy loop.
        self.assertEqual(sleeps, [300] * 12)
        self.assertEqual(self.subjects(m), ["[kabu-trader JP] Monitor error: Trading cycle"])
        self.assertEqual(m._notify.call_args[1], {"force_email": True})

    def test_failing_step_does_not_starve_the_steps_after_it(self):
        for failing in OFF_HOURS_STEPS:
            with self.subTest(failing):
                m = _monitor()
                m._is_trading_hours = lambda: False
                for name in OFF_HOURS_STEPS:
                    setattr(m, name, mock.MagicMock())
                getattr(m, failing).side_effect = KeyError("boom")
                m._run_cycle()
                for name in OFF_HOURS_STEPS:
                    self.assertEqual(getattr(m, name).call_count, 1, name)
                self.assertEqual(len(self.subjects(m)), 1)

    def test_news_failure_in_trading_hours_still_trades(self):
        m = _monitor()
        m._is_trading_hours = lambda: True
        m._check_broker_health = mock.MagicMock(side_effect=RuntimeError("x"))
        m._check_breaking_news = mock.MagicMock(side_effect=RuntimeError("y"))
        m._trade_cycle = mock.MagicMock()
        m._run_cycle()
        m._trade_cycle.assert_called_once_with()
        self.assertEqual(self.subjects(m), [
            "[kabu-trader JP] Monitor error: Broker health check",
            "[kabu-trader JP] Monitor error: Breaking-news check"])

    def test_failed_trading_cycle_is_followed_by_an_exit_check(self):
        # With fast_stop_interval_seconds unset the sleep runs no exit
        # check, so a cycle that fails every round would leave none at all.
        m = _monitor()
        m.monitor_config["fast_stop_interval_seconds"] = 0
        m._is_trading_hours = lambda: True
        m._check_broker_health = mock.MagicMock()
        m._check_breaking_news = mock.MagicMock()
        m._trade_cycle = mock.MagicMock(side_effect=ValueError("bad"))
        m._run_fast_stop_check = mock.MagicMock()
        with mock.patch.object(time, "sleep", lambda s: None):
            for _ in range(3):
                m._run_cycle()
                m._sleep_with_fast_stops(300)
        self.assertEqual(m._run_fast_stop_check.call_count, 3)

    def test_working_trading_cycle_is_not_followed_by_an_extra_exit_check(self):
        m = _monitor()
        m._is_trading_hours = lambda: True
        m._check_broker_health = mock.MagicMock()
        m._check_breaking_news = mock.MagicMock()
        m._trade_cycle = mock.MagicMock()
        m._run_fast_stop_check = mock.MagicMock()
        m._run_cycle()
        m._run_fast_stop_check.assert_not_called()

    def test_the_fallback_exit_check_may_fail_too(self):
        m = _monitor()
        m._is_trading_hours = lambda: True
        m._check_broker_health = mock.MagicMock()
        m._check_breaking_news = mock.MagicMock()
        m._trade_cycle = mock.MagicMock(side_effect=ValueError("bad"))
        m._run_fast_stop_check = mock.MagicMock(side_effect=RuntimeError("quotes"))
        m._run_cycle()                                  # does not raise
        self.assertEqual(self.subjects(m), [
            "[kabu-trader JP] Monitor error: Trading cycle",
            "[kabu-trader JP] Monitor error: Exit check"])

    def test_failure_of_the_hours_check_itself_is_reported(self):
        m = _monitor()
        m._is_trading_hours = _boom(KeyError("trading_hours_start"))
        sleeps = self._loop(m, 3)
        self.assertEqual(sleeps, [300] * 3)
        self.assertEqual(self.subjects(m), ["[kabu-trader JP] Monitor error: Monitor cycle"])

    def test_ctrl_c_still_stops_the_loop(self):
        m = _monitor()
        m._is_trading_hours = lambda: True
        m._check_broker_health = mock.MagicMock()
        m._check_breaking_news = mock.MagicMock()
        m._trade_cycle = mock.MagicMock(side_effect=KeyboardInterrupt())
        # Raises, so that a loop that wrongly went on fails this test
        # instead of spinning in it.
        m._sleep_with_fast_stops = mock.MagicMock(
            side_effect=AssertionError("the loop went on after Ctrl-C"))
        m._run_fast_stop_check = mock.MagicMock()
        with mock.patch.object(monitor_mod, "calendar_available", lambda: True):
            m.run_continuous()                  # returns, does not raise
        m._sleep_with_fast_stops.assert_not_called()
        m._run_fast_stop_check.assert_not_called()
        m._notify.assert_not_called()

    def test_exit_is_not_swallowed(self):
        m = _monitor()
        m._is_trading_hours = lambda: True
        m._check_broker_health = mock.MagicMock(side_effect=SystemExit(2))
        with self.assertRaises(SystemExit):
            m._run_cycle()

    def test_run_once_still_raises_for_the_one_shot_command(self):
        m = _monitor()
        m._check_broker_health = mock.MagicMock()
        m._check_breaking_news = mock.MagicMock()
        m._trade_cycle = mock.MagicMock(side_effect=ValueError("bad"))
        with self.assertRaises(ValueError):
            m.run_once()
        m._notify.assert_not_called()

    def test_run_once_runs_the_same_steps_in_the_same_order(self):
        m = _monitor()
        order = []
        for name in ("_check_broker_health", "_check_breaking_news", "_analyze_signals",
                     "_send_line_alerts", "_execute_paper_trades", "_build_price_table",
                     "_build_alerts_panel", "_build_paper_panel"):
            setattr(m, name, mock.MagicMock(side_effect=lambda *a, n=name: order.append(n)))
        m.fetcher.fetch_current_prices.side_effect = lambda w: order.append("prices") or []
        with _now(2026, 12, 10, 10, 0):
            m.run_once()
        self.assertEqual(order, [
            "_check_broker_health", "_check_breaking_news", "_analyze_signals",
            "_send_line_alerts", "prices", "_execute_paper_trades",
            "_build_price_table", "_build_alerts_panel", "_build_paper_panel"])


class ExitCheckSurvivesTests(_MonitorCase):
    def test_exit_check_that_raises_does_not_cut_the_sleep_short(self):
        m = _monitor()
        m._run_fast_stop_check = mock.MagicMock(
            side_effect=OSError(28, "No space left on device"))
        slept = []
        with mock.patch.object(time, "sleep", slept.append):
            m._sleep_with_fast_stops(300)
        self.assertEqual(slept, [60] * 5)
        self.assertEqual(m._run_fast_stop_check.call_count, 4)   # and it keeps being tried
        self.assertEqual(self.subjects(m), ["[kabu-trader JP] Monitor error: Exit check"])

    def test_exit_check_during_a_refresh_is_reported_too(self):
        m = _monitor()
        m._run_fast_stop_check = mock.MagicMock(side_effect=RuntimeError("quote feed"))
        with mock.patch.object(time, "monotonic", lambda: 1000.0):
            m._fast_stop_tick()
        self.assertFalse(m._in_fast_stop)
        self.assertEqual(self.subjects(m), ["[kabu-trader JP] Monitor error: Exit check"])

    def test_working_exit_check_is_unchanged(self):
        m = _monitor()
        m._run_fast_stop_check = mock.MagicMock()
        slept = []
        with mock.patch.object(time, "sleep", slept.append):
            m._sleep_with_fast_stops(300)
        self.assertEqual(slept, [60] * 5)
        self.assertEqual(m._run_fast_stop_check.call_count, 4)
        m._notify.assert_not_called()


class FailureReportTests(_MonitorCase):
    def _fail(self, m, where="Trading cycle", exc=None):
        try:
            raise exc if exc is not None else ValueError("bad score")
        except Exception as e:  # noqa: BLE001
            m._report_failure(where, e)

    def test_first_failure_alerts_with_what_and_where(self):
        m = _monitor()
        self._fail(m)
        (call,) = m._notify.call_args_list
        subject, body = call[0]
        self.assertEqual(subject, "[kabu-trader JP] Monitor error: Trading cycle")
        self.assertIn("Trading cycle failed: ValueError: bad score", body)
        self.assertIn("test_alerting_resilience.py", body)      # where it was raised
        self.assertIn("The monitor keeps running", body)
        self.assertIn("Next alert for this error in 1 h", body)
        self.assertIn("tries this step again on its next round", body)
        self.assertNotIn("exits may NOT", body)
        self.assertEqual(call[1], {"force_email": True})
        # The traceback goes to the log, in full.
        self.assertIn("Traceback (most recent call last)", self.out.getvalue())
        self.assertIn("MONITOR ERROR: Trading cycle failed: ValueError: bad score",
                      self.out.getvalue())

    def test_same_failure_repeats_hourly_with_a_count(self):
        m = _monitor()
        clock = [1000.0]
        with mock.patch.object(time, "time", lambda: clock[0]):
            self._fail(m)
            for _ in range(11):                 # 5-minute cycles for 55 min
                clock[0] += 300
                self._fail(m)
            self.assertEqual(len(self.subjects(m)), 1)
            clock[0] += 299                     # 59 min 59 s after the alert
            self._fail(m)
            self.assertEqual(len(self.subjects(m)), 1)
            clock[0] += 1                       # one hour: due
            self._fail(m)
        self.assertEqual(self.subjects(m)[1],
                         "[kabu-trader JP] Monitor error: Trading cycle (x14)")
        body = m._notify.call_args[0][1]
        self.assertIn("14 failures of this kind since the monitor started", body)
        self.assertIn("13 since the last alert", body)

    def test_repeat_interval_is_configurable(self):
        m = _monitor(repeat=600)
        clock = [1000.0]
        with mock.patch.object(time, "time", lambda: clock[0]):
            self._fail(m)
            self.assertIn("in 10 min", m._notify.call_args[0][1])
            clock[0] += 599
            self._fail(m)
            self.assertEqual(len(self.subjects(m)), 1)
            clock[0] += 1
            self._fail(m)
            self.assertEqual(len(self.subjects(m)), 2)
        self.assertIn("in 20 min", m._notify.call_args[0][1])

    def _alert_hours(self, where, hours, repeat=None):
        """Fail `where` every 5 minutes for `hours`; hours at which it alerted."""
        m = _monitor(repeat=repeat)
        clock = [0.0]
        alerted = []
        with mock.patch.object(time, "time", lambda: clock[0]):
            for _ in range(int(hours * 12) + 1):
                before = m._notify.call_count
                self._fail(m, where)
                if m._notify.call_count > before:
                    alerted.append(clock[0] / 3600)
                clock[0] += 300
        return alerted, m

    def test_a_step_that_keeps_failing_alerts_less_and_less_often(self):
        alerted, m = self._alert_hours("Breaking-news check", 96)
        # 1 h, 2 h, 4 h, 8 h, 16 h apart, then once a day.
        self.assertEqual(alerted, [0, 1, 3, 7, 15, 31, 55, 79])
        self.assertIn("in 24 h", m._notify.call_args[0][1])

    def _fail_at(self, m, clock, t, where="Trading cycle"):
        """Fail `where` at time `t`; True if that sent an alert."""
        clock[0] = float(t)
        before = m._notify.call_count
        self._fail(m, where)
        return m._notify.call_count > before

    def _three_hours(self, m, clock):
        """Fail every 5 minutes for 3 h: alerts at 0, 1 h and 3 h, the next
        one would be due at 7 h."""
        alerted = [t / 3600 for t in range(0, 3 * 3600 + 1, 300)
                   if self._fail_at(m, clock, t)]
        self.assertEqual(alerted, [0, 1, 3])

    def test_a_failure_after_a_long_quiet_spell_starts_over(self):
        m = _monitor()
        clock = [0.0]
        with mock.patch.object(time, "time", lambda: clock[0]):
            self._three_hours(m, clock)
            again = 3 * 3600 + monitor_mod.ERROR_INCIDENT_GAP_S   # exactly the gap
            self.assertTrue(self._fail_at(m, clock, again))
            self.assertIn("in 1 h", m._notify.call_args[0][1])
            self.assertFalse(self._fail_at(m, clock, again + 3599))
            self.assertTrue(self._fail_at(m, clock, again + 3600))
            self.assertIn("in 2 h", m._notify.call_args[0][1])
        # The count is still the one since the monitor started.
        self.assertIn("(x40)", self.subjects(m)[-1])

    def test_a_shorter_quiet_spell_continues_the_back_off(self):
        m = _monitor()
        clock = [0.0]
        with mock.patch.object(time, "time", lambda: clock[0]):
            self._three_hours(m, clock)
            again = 3 * 3600 + monitor_mod.ERROR_INCIDENT_GAP_S - 1
            self.assertTrue(self._fail_at(m, clock, again))     # 4 h have long passed
            self.assertIn("in 8 h", m._notify.call_args[0][1])
            self.assertFalse(self._fail_at(m, clock, again + 3600))

    def test_a_step_failing_in_trading_hours_only_is_one_incident_overnight(self):
        # Every 5 minutes for 6.5 h a day; the 17.5 h night is not a new
        # incident, so the days after the first get one alert each.
        m = _monitor()
        clock = [0.0]
        per_day = []
        with mock.patch.object(time, "time", lambda: clock[0]):
            for day in range(5):
                per_day.append(sum(
                    self._fail_at(m, clock, day * 86400 + i * 300) for i in range(79)))
        self.assertEqual(per_day, [3, 1, 1, 1, 1])

    def test_a_once_a_day_step_alerts_every_day(self):
        # A minute earlier each day: 23 h 59 min apart, just under the cap.
        m = _monitor()
        clock = [0.0]
        with mock.patch.object(time, "time", lambda: clock[0]):
            days = [self._fail_at(m, clock, d * (86400 - 60), "Daily summary")
                    for d in range(9)]
        self.assertEqual(days, [True] * 9)

    def test_exit_check_keeps_alerting_every_hour(self):
        alerted, m = self._alert_hours(monitor_mod.EXIT_CHECK, 6)
        self.assertEqual(alerted, [0, 1, 2, 3, 4, 5, 6])
        body = m._notify.call_args[0][1]
        self.assertIn("Stop-loss and other exits may NOT be executing", body)
        self.assertIn("in 1 h", body)

    def test_a_long_base_interval_is_not_shortened_by_the_cap(self):
        alerted, _ = self._alert_hours("Model retrain", 150, repeat=48 * 3600)
        self.assertEqual(alerted, [0, 48, 96, 144])

    def test_unusable_repeat_setting_falls_back_to_an_hour(self):
        for bad in ("soon", None, [1]):
            with self.subTest(bad=bad):
                m = _monitor()
                m.monitor_config["error_alert_repeat_seconds"] = bad
                self._fail(m)
                self.assertIn("in 1 h", m._notify.call_args[0][1])

    def test_spans_read_naturally(self):
        self.assertEqual(monitor_mod._span(600), "10 min")
        self.assertEqual(monitor_mod._span(3599), "59.9833 min")
        self.assertEqual(monitor_mod._span(3600), "1 h")
        self.assertEqual(monitor_mod._span(5400), "1.5 h")
        self.assertEqual(monitor_mod._span(86400), "24 h")

    def test_another_step_or_another_error_alerts_at_once(self):
        m = _monitor()
        self._fail(m, "Trading cycle", ValueError("a"))
        self._fail(m, "Trading cycle", ValueError("b"))      # same kind: quiet
        self._fail(m, "Trading cycle", KeyError("c"))        # other error
        self._fail(m, "Exit check", ValueError("d"))         # other step
        self.assertEqual(self.subjects(m), [
            "[kabu-trader JP] Monitor error: Trading cycle",
            "[kabu-trader JP] Monitor error: Trading cycle",
            "[kabu-trader JP] Monitor error: Exit check"])

    def test_reporter_never_raises(self):
        m = _monitor()
        m._notify.side_effect = RuntimeError("LINE and email down")
        self._fail(m)                                   # must not raise
        self.assertIn("Could not report the failure of Trading cycle",
                      self.out.getvalue())
        m2 = _monitor()
        del m2.monitor_config                           # reporter itself broken
        self._fail(m2)

    def test_error_text_with_markup_or_great_length_is_safe(self):
        m = _monitor()
        m.console = Console(file=io.StringIO())         # a real console
        self._fail(m, exc=ValueError("closing tag [/red] and [bold"))
        self.assertEqual(len(self.subjects(m)), 1)
        self._fail(m, "Exit check", RuntimeError("x" * 5000))
        body = m._notify.call_args[0][1]
        self.assertLess(len(body), 1500)
        self.assertIn("x" * 300 + "...", body)

    def test_failures_are_counted_per_day_for_the_summary(self):
        m = _monitor()
        with _now(2026, 12, 10, 10, 0):
            self._fail(m)
            self._fail(m)
        self.assertEqual(m._failures_on, ("2026-12-10", 2))
        with _now(2026, 12, 11, 9, 5):
            self._fail(m)
        self.assertEqual(m._failures_on, ("2026-12-11", 1))

    def test_state_is_per_monitor(self):
        a, b = _monitor(), _monitor()
        self._fail(a)
        self.assertIsNone(b._failure_alerts)
        self.assertEqual(b._failures_on, ("", 0))
        self.assertIsNone(Monitor._failure_alerts)


class DailySummaryTests(_MonitorCase):
    def _summary(self, line, email, failures=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        m = _monitor()
        m.line.enabled = line
        m.email.enabled = email
        m.paper_trader = PaperTrader(CFG, state_dir=Path(tmp.name))
        if failures:
            m._failures_on = failures
        with _now(2026, 12, 10, 15, 40):
            m._send_daily_summary()
        return m

    def test_email_alone_is_enough(self):
        m = self._summary(line=False, email=True)
        (call,) = m._notify.call_args_list
        self.assertEqual(call[0][0], "[kabu-trader JP] Daily summary 2026-12-10")
        self.assertEqual(m._last_summary_date, "2026-12-10")

    def test_line_alone_is_enough(self):
        m = self._summary(line=True, email=False)
        self.assertEqual(m._notify.call_count, 1)

    def test_no_channel_no_summary(self):
        m = self._summary(line=False, email=False)
        m._notify.assert_not_called()
        self.assertEqual(m._last_summary_date, "")

    def test_summary_mentions_todays_loop_errors(self):
        m = self._summary(True, True, failures=("2026-12-10", 3))
        self.assertIn("Loop errors today: 3", m._notify.call_args[0][1])

    def test_summary_says_when_the_ledger_is_not_being_saved(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        m = _monitor()
        m.paper_trader = PaperTrader(CFG, state_dir=Path(tmp.name))
        m.paper_trader.save_failing = True
        with _now(2026, 12, 10, 15, 40):
            m._send_daily_summary()
        self.assertIn("LEDGER NOT SAVED", m._notify.call_args[0][1])
        m = self._summary(True, True)
        self.assertNotIn("LEDGER NOT SAVED", m._notify.call_args[0][1])

    def test_no_line_about_errors_on_a_clean_day_or_for_yesterdays(self):
        m = self._summary(True, True)
        self.assertNotIn("Loop errors", m._notify.call_args[0][1])
        m = self._summary(True, True, failures=("2026-12-09", 3))
        self.assertNotIn("Loop errors", m._notify.call_args[0][1])


class BrokerTextTests(_MonitorCase):
    def _down(self, broker_type):
        m = _monitor(broker_type)
        m.config["broker"]["health_alert_after_seconds"] = 0
        broker = mock.MagicMock()
        broker.is_healthy.return_value = (False, "ConnectionError: not established")
        m.paper_trader = mock.MagicMock(live_broker=broker)
        m._is_watchdog_window = lambda: True
        m._check_broker_health()
        return m, broker

    def test_web_api_alert_does_not_talk_about_the_gateway(self):
        for kind in ("webapi", "ibkr_webapi", "oauth", "WebAPI"):
            with self.subTest(kind):
                m, _ = self._down(kind)
                subject, body = m._notify.call_args[0]
                self.assertEqual(subject, "[kabu-trader JP] IBKR Web API DOWN (0m)")
                self.assertIn("Reason: ConnectionError: not established", body)
                self.assertIn("reconnects by itself", body)
                for stale in ("Gateway DOWN", "ib-gateway", "IB Key", "docker restart"):
                    self.assertNotIn(stale, body)
                self.assertEqual(m._notify.call_args[1], {"force_email": True})

    def test_gateway_alert_is_unchanged(self):
        m, _ = self._down("ibkr")
        subject, body = m._notify.call_args[0]
        self.assertEqual(subject, "[kabu-trader JP] IBKR Gateway DOWN (0m)")
        self.assertIn("docker restart ib-gateway", body)
        self.assertIn("IB Key push", body)

    def test_recovery_names_the_same_thing(self):
        for kind, label in (("webapi", "IBKR Web API"), ("ibkr", "IBKR Gateway")):
            with self.subTest(kind):
                m, broker = self._down(kind)
                broker.is_healthy.return_value = (True, "ok")
                m._check_broker_health()
                subject, body = m._notify.call_args[0]
                self.assertEqual(subject, f"[kabu-trader JP] {label} RECOVERED")
                self.assertIn(f"{label} RECOVERED", body)

    def test_sunday_reminder_for_the_web_api_has_no_gateway_steps(self):
        m = _monitor("webapi")
        m.paper_trader = mock.MagicMock(live_broker=object())
        with _now(2026, 12, 13, 20, 5):               # a Sunday evening
            m._send_sunday_reminder()
        subject, body = m._notify.call_args[0]
        self.assertIn("Sunday reminder", subject)
        self.assertIn("09:00", body)
        for stale in ("4001", "ib-gateway", "IB Key", "verify Gateway"):
            self.assertNotIn(stale, subject + body)
        self.assertEqual(m._last_sunday_reminder_date, "2026-12-13")
        with _now(2026, 12, 13, 20, 10):
            m._send_sunday_reminder()                 # once a day
        self.assertEqual(m._notify.call_count, 1)

    def test_sunday_reminder_for_the_gateway_is_unchanged(self):
        m = _monitor("ibkr")
        m.paper_trader = mock.MagicMock(live_broker=object())
        with _now(2026, 12, 13, 20, 5):
            m._send_sunday_reminder()
        subject, body = m._notify.call_args[0]
        self.assertIn("verify Gateway for Monday open", subject)
        self.assertIn("docker restart ib-gateway", body)

    def test_adapter_kind_comes_from_broker_type(self):
        self.assertTrue(is_webapi({"type": "webapi"}))
        self.assertTrue(is_webapi({"type": "OAuth"}))
        self.assertFalse(is_webapi({"type": "ibkr"}))
        self.assertFalse(is_webapi({}))
        self.assertFalse(is_webapi(None))
        self.assertEqual(cli._WEBAPI_TYPES, ("webapi", "ibkr_webapi", "oauth"))


# --------------------------------------------------------------------------
# reconcile
# --------------------------------------------------------------------------

LEDGER = {
    "initial_capital": 1000000, "cash": 700000,
    "positions": {"7203.T": {
        "ticker": "7203.T", "name": "Toyota", "entry_price": 3000.0,
        "shares": 100, "entry_date": "2026-12-01 09:05:00",
        "signal_score": 5, "high_water_mark": 3000.0}},
    "trade_log": [], "daily_snapshots": [], "last_exit": {},
    "pending_orders": {},
}


class ReconcileBroker:
    """positions: the cached listing; fresh: the uncached listing (None =
    the same as the cached one). Either can be an Exception. by_id: what
    the per-ticker uncached read (matched on the contract id) answers, a
    dict or an Exception; None = the adapter has no such read."""

    def __init__(self, positions, summary=None, connect=None, fresh=None, by_id=None):
        self.positions = positions
        self.fresh = fresh
        self.reads = []
        self.asked = []
        if by_id is not None:
            def get_position_shares(ticker, fresh=True):
                self.asked.append(ticker)
                if isinstance(by_id, Exception):
                    raise by_id
                return by_id.get(ticker, 0)
            self.get_position_shares = get_position_shares
        self.summary = summary if summary is not None else {"TotalCashValue": 700000.0}
        self.connect_error = connect
        self.disconnected = 0

    def connect(self):
        if self.connect_error:
            raise self.connect_error

    def disconnect(self):
        self.disconnected += 1

    def get_positions(self, fresh=False):
        self.reads.append(fresh)
        rows = self.fresh if fresh and self.fresh is not None else self.positions
        if isinstance(rows, Exception):
            raise rows
        return [{"ticker": t, "shares": s} for t, s in rows.items()]

    def get_account_summary(self):
        if isinstance(self.summary, Exception):
            raise self.summary
        return dict(self.summary)


class ReconcileTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.ledger = self.dir / "state.json"
        self.ledger.write_text(json.dumps(LEDGER))
        buf = io.StringIO()
        self.out = buf
        p = mock.patch.object(cli, "console", Console(file=buf, width=200, color_system=None))
        p.start()
        self.addCleanup(p.stop)
        out = redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)

    def _run(self, broker, broker_cfg=None, line_ok=True, email_ok=True):
        """Returns (exit code or None, LINE messages, emails)."""
        config = {"market": {"state_dir": str(self.dir), "name": "JP"},
                  "backtest": dict(CFG), "watchlist_names": {"7203.T": "Toyota"},
                  "broker": {"enabled": True, "type": "webapi", **(broker_cfg or {})}}
        self.line = mock.MagicMock()
        self.line.return_value.send.return_value = line_ok
        self.email = mock.MagicMock()
        self.email.return_value.send.return_value = email_ok
        build = broker if callable(broker) else (lambda *a, **k: broker)
        code = None
        with mock.patch.object(cli, "load_config", return_value=config), \
                mock.patch.object(cli, "_build_live_broker", build), \
                mock.patch("kabu_trader.notifier.LineNotifier", self.line), \
                mock.patch("kabu_trader.email_notifier.EmailNotifier", self.email):
            try:
                cli.cmd_reconcile(mock.Mock(config=None))
            except SystemExit as e:
                code = e.code
        lines = [c[0][0] for c in self.line.return_value.send.call_args_list]
        emails = [c[0] for c in self.email.return_value.send.call_args_list]
        return code, lines, emails

    def test_match_is_quiet_and_exits_zero(self):
        b = ReconcileBroker({"7203.T": 100})
        code, lines, emails = self._run(b)
        self.assertIsNone(code)
        self.assertEqual((lines, emails), ([], []))
        self.assertEqual(b.disconnected, 1)
        self.assertIn("match", self.out.getvalue())

    def test_drift_goes_to_line_and_email(self):
        code, lines, emails = self._run(ReconcileBroker({"7203.T": 200}))
        self.assertEqual(code, cli.RECONCILE_DRIFT_EXIT_CODE)
        self.assertEqual(len(lines), 1)
        self.assertIn("7203.T Toyota: local=100, broker=200", lines[0])
        (subject, body), = emails
        self.assertEqual(subject, "[kabu-trader JP] Reconcile drift")
        self.assertEqual(body, lines[0])
        self.assertIn("alert sent", self.out.getvalue())

    def test_email_still_goes_out_when_line_is_over_its_quota(self):
        code, lines, emails = self._run(ReconcileBroker({"7203.T": 200}), line_ok=False)
        self.assertEqual(code, 1)
        self.assertEqual(len(emails), 1)
        self.assertIn("alert sent", self.out.getvalue())

    def test_line_alone_counts_as_sent_when_email_fails(self):
        code, lines, emails = self._run(ReconcileBroker({"7203.T": 200}), email_ok=False)
        self.assertEqual(code, 1)
        self.assertEqual((len(lines), len(emails)), (1, 1))
        self.assertIn("alert sent", self.out.getvalue())
        self.assertNotIn("NO alert", self.out.getvalue())

    def test_says_so_when_no_alert_could_be_sent(self):
        code, _, _ = self._run(ReconcileBroker({"7203.T": 200}),
                               line_ok=False, email_ok=False)
        self.assertEqual(code, 1)
        self.assertIn("NO alert could be sent", self.out.getvalue())

    def test_position_only_in_the_ledger_is_drift(self):
        code, lines, emails = self._run(ReconcileBroker({}))
        self.assertEqual(code, cli.RECONCILE_DRIFT_EXIT_CODE)
        self.assertIn("7203.T Toyota: local=100 (not at the broker)", lines[0])
        self.assertEqual(len(emails), 1)
        self.assertIn("LOCAL ONLY", self.out.getvalue())

    def test_position_only_at_the_broker_is_drift(self):
        code, lines, _ = self._run(ReconcileBroker({"7203.T": 100, "6758.T": 300}))
        self.assertEqual(code, 1)
        self.assertIn("6758.T: broker=300 (not in local)", lines[0])
        self.assertNotIn("7203.T", lines[0])

    def test_cash_is_printed_and_not_alerted_without_a_tolerance(self):
        b = ReconcileBroker({"7203.T": 100}, {"TotalCashValue": 650000.0})
        code, lines, emails = self._run(b)
        self.assertIsNone(code)
        self.assertEqual((lines, emails), ([], []))
        out = self.out.getvalue()
        self.assertIn("Cash: ledger minus broker = +50,000; no tolerance set", out)
        # The balances themselves stay out of the (cron) log.
        self.assertNotIn("700,000", out)
        self.assertNotIn("650,000", out)

    def test_cash_beyond_the_tolerance_is_drift(self):
        b = ReconcileBroker({"7203.T": 100}, {"TotalCashValue": 650000.0})
        code, lines, emails = self._run(b, {"reconcile_cash_tolerance": 49999})
        self.assertEqual(code, cli.RECONCILE_DRIFT_EXIT_CODE)
        self.assertIn("cash: ledger minus broker = +50,000 (tolerance 49,999)", lines[0])
        self.assertNotIn("700,000", lines[0])
        self.assertEqual(len(emails), 1)

    def test_cash_at_the_tolerance_is_not(self):
        for broker_cash in (650000.0, 750000.0):
            with self.subTest(broker_cash):
                b = ReconcileBroker({"7203.T": 100}, {"TotalCashValue": broker_cash})
                code, lines, _ = self._run(b, {"reconcile_cash_tolerance": 50000})
                self.assertIsNone(code)
                self.assertEqual(lines, [])
                self.assertIn("within the tolerance of 50,000", self.out.getvalue())

    def test_cash_short_at_the_broker_or_over_both_count(self):
        b = ReconcileBroker({"7203.T": 100}, {"TotalCashValue": 760000.0})
        code, lines, _ = self._run(b, {"reconcile_cash_tolerance": 50000})
        self.assertEqual(code, 1)
        self.assertIn("ledger minus broker = -60,000", lines[0])

    def test_unreadable_cash_does_not_spoil_the_positions_result(self):
        for summary in (RuntimeError("summary 500"), {}, {"TotalCashValue": "n/a"}):
            with self.subTest(summary=summary):
                b = ReconcileBroker({"7203.T": 100}, summary)
                code, lines, _ = self._run(b, {"reconcile_cash_tolerance": 1})
                self.assertIsNone(code)
                self.assertEqual(lines, [])
                self.assertIn("Cash: not compared", self.out.getvalue())
                self.assertEqual(b.disconnected, 1)

    def test_bad_tolerance_is_reported_not_fatal(self):
        b = ReconcileBroker({"7203.T": 100}, {"TotalCashValue": 1.0})
        code, lines, _ = self._run(b, {"reconcile_cash_tolerance": "lots"})
        self.assertIsNone(code)
        self.assertIn("is not a number", self.out.getvalue())

    def test_broker_that_cannot_be_reached_alerts_and_exits_two(self):
        cases = {
            "connect": ReconcileBroker({}, connect=ConnectionError("no session")),
            "positions": ReconcileBroker(RuntimeError("positions 503")),
        }
        for label, b in cases.items():
            with self.subTest(label):
                code, lines, emails = self._run(b)
                self.assertEqual(code, cli.RECONCILE_FAILED_EXIT_CODE)
                self.assertIn("Reconcile could NOT run", lines[0])
                self.assertEqual(emails[0][0], "[kabu-trader JP] Reconcile could NOT run")
                self.assertEqual(b.disconnected, 1)

    def test_adapter_that_cannot_be_built_alerts_and_exits_two(self):
        code, lines, emails = self._run(_boom(RuntimeError("ibind is required")))
        self.assertEqual(code, 2)
        self.assertIn("RuntimeError: ibind is required", lines[0])
        self.assertEqual(len(emails), 1)

    def test_unusable_ledger_alerts_and_exits_two(self):
        self.ledger.write_text("{ not json")
        code, lines, _ = self._run(ReconcileBroker({"7203.T": 100}))
        self.assertEqual(code, 2)
        self.assertIn("LedgerError", lines[0])
        self.assertEqual(self.ledger.read_text(), "{ not json")     # untouched

    def test_reconcile_never_writes_the_ledger(self):
        before = self.ledger.read_bytes()
        self._run(ReconcileBroker({"7203.T": 200}))
        self.assertEqual(self.ledger.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["state.json"])

    # --- the cached positions read is not trusted on its own ---

    def test_a_matching_cached_read_needs_no_second_read(self):
        b = ReconcileBroker({"7203.T": 100}, fresh={})
        code, lines, _ = self._run(b)
        self.assertIsNone(code)
        self.assertEqual(b.reads, [False])
        self.assertNotIn("Positions:", self.out.getvalue())

    def test_an_empty_or_stale_cached_read_is_not_drift(self):
        for cached in ({}, {"7203.T": 50}, {"7203.T": 0}):
            with self.subTest(cached=cached):
                b = ReconcileBroker(cached, fresh={"7203.T": 100})
                code, lines, emails = self._run(b)
                self.assertIsNone(code)
                self.assertEqual((lines, emails), ([], []))
                self.assertEqual(b.reads, [False, True])
                self.assertIn("match", self.out.getvalue())
                self.assertNotIn("LOCAL ONLY", self.out.getvalue())
        self.assertIn("Positions: cached / uncached read differ for 7203.T (0 / 100); "
                      "the larger count is used", self.out.getvalue())

    def test_a_position_neither_read_shows_is_still_drift(self):
        b = ReconcileBroker({})
        code, lines, _ = self._run(b)
        self.assertEqual(code, cli.RECONCILE_DRIFT_EXIT_CODE)
        self.assertIn("local=100 (not at the broker)", lines[0])
        self.assertEqual(b.reads, [False, True])
        # The two reads agreed: nothing to say about them.
        self.assertNotIn("Positions:", self.out.getvalue())

    def test_a_short_uncached_reply_does_not_shrink_the_cached_read(self):
        b = ReconcileBroker({"7203.T": 100, "6758.T": 300}, fresh={})
        code, lines, _ = self._run(b)
        self.assertEqual(code, 1)
        self.assertIn("6758.T: broker=300 (not in local)", lines[0])
        self.assertNotIn("7203.T Toyota:", lines[0])        # no drift line for it

    def test_a_position_only_the_uncached_read_shows_is_reported(self):
        b = ReconcileBroker({}, fresh={"7203.T": 100, "6758.T": 300})
        code, lines, _ = self._run(b)
        self.assertEqual(code, 1)
        self.assertIn("6758.T: broker=300 (not in local)", lines[0])
        self.assertNotIn("7203.T Toyota:", lines[0])

    def test_a_short_position_is_not_dropped_for_being_negative(self):
        b = ReconcileBroker({}, fresh={"7203.T": 100, "9999.T": -100})
        code, lines, _ = self._run(b)
        self.assertEqual(code, 1)
        self.assertIn("9999.T: broker=-100 (not in local)", lines[0])

    def test_a_failed_uncached_read_leaves_the_cached_result(self):
        b = ReconcileBroker({}, fresh=RuntimeError("portfolio2 503"))
        code, lines, _ = self._run(b)
        self.assertEqual(code, cli.RECONCILE_DRIFT_EXIT_CODE)       # as before the second read
        self.assertIn("local=100 (not at the broker)", lines[0])
        self.assertIn("Positions: the uncached read failed (RuntimeError: portfolio2 503)",
                      self.out.getvalue())
        self.assertEqual(b.disconnected, 1)

    def test_an_adapter_without_an_uncached_read_still_reconciles(self):
        class Old(ReconcileBroker):
            def get_positions(self):
                return [{"ticker": "7203.T", "shares": 200}]

        code, lines, _ = self._run(Old({}))
        self.assertEqual(code, 1)
        self.assertIn("7203.T Toyota: local=100, broker=200", lines[0])

    def test_two_rows_for_one_ticker_are_added_up(self):
        class Split(ReconcileBroker):
            def get_positions(self, fresh=False):
                return [{"ticker": "7203.T", "shares": 60}, {"ticker": "7203.T", "shares": 40}]

        code, lines, _ = self._run(Split({}))
        self.assertIsNone(code)

    # --- the uncached listing names its rows from a text field ---

    def test_a_ledger_position_is_confirmed_by_contract_id(self):
        # Cached read empty, and the uncached listing shows the shares under
        # a name that is not the ticker: no drift, and no phantom position.
        b = ReconcileBroker({}, fresh={"TOYOTA.T": 100}, by_id={"7203.T": 100})
        code, lines, emails = self._run(b)
        self.assertIsNone(code)
        self.assertEqual((lines, emails), ([], []))
        self.assertEqual(b.asked, ["7203.T"])
        out = self.out.getvalue()
        self.assertIn("match", out)
        self.assertNotIn("TOYOTA.T │", out)                 # not a row of the table
        self.assertIn("Positions: cached / uncached read differ for 7203.T (0 / 100); "
                      "the larger count is used; not counted from the uncached listing: "
                      "TOYOTA.T (100), it holds no more shares", out)

    def test_an_unrecognised_row_counts_when_the_listing_holds_more(self):
        # 400 shares listed, 100 accounted for: something else is there.
        b = ReconcileBroker({}, fresh={"TOYOTA.T": 100, "SONY.T": 300},
                            by_id={"7203.T": 100})
        code, lines, _ = self._run(b)
        self.assertEqual(code, 1)
        self.assertIn("SONY.T: broker=300 (not in local)", lines[0])
        self.assertNotIn("7203.T Toyota:", lines[0])
        self.assertNotIn("not counted", lines[0])

    def test_an_unrecognised_row_boundary_is_the_share_total(self):
        for listed, drift in (({"X.T": 100}, False), ({"X.T": 101}, True)):
            with self.subTest(listed=listed):
                b = ReconcileBroker({}, fresh=listed, by_id={"7203.T": 100})
                code, lines, _ = self._run(b)
                self.assertEqual(code, 1 if drift else None)

    def test_only_rows_nobody_knows_can_be_left_out(self):
        # A ticker the cached read shows is not "unrecognised", however few
        # shares the uncached listing holds.
        b = ReconcileBroker({"7203.T": 100, "6758.T": 50}, fresh={"6758.T": 50})
        code, lines, _ = self._run(b)
        self.assertEqual(code, 1)
        self.assertIn("6758.T: broker=50 (not in local)", lines[0])
        self.assertNotIn("not counted", lines[0])
        # Nor is a ticker the ledger holds.
        b = ReconcileBroker({"6758.T": 300}, fresh={"7203.T": 100})
        code, lines, _ = self._run(b)
        self.assertEqual(code, 1)
        self.assertIn("6758.T: broker=300 (not in local)", lines[0])
        self.assertNotIn("7203.T Toyota:", lines[0])
        self.assertNotIn("not counted", lines[0])

    def test_a_ticker_that_already_matches_is_not_asked_for_again(self):
        b = ReconcileBroker({}, fresh={"7203.T": 100}, by_id={"7203.T": 100})
        code, _, _ = self._run(b)
        self.assertIsNone(code)
        self.assertEqual(b.asked, [])
        b = ReconcileBroker({"7203.T": 100}, by_id={"7203.T": 100})
        self._run(b)
        self.assertEqual((b.reads, b.asked), ([False], []))

    def test_the_read_by_contract_id_cannot_shrink_a_count(self):
        b = ReconcileBroker({"7203.T": 200}, by_id={"7203.T": 0})
        code, lines, _ = self._run(b)
        self.assertEqual(code, 1)
        self.assertIn("7203.T Toyota: local=100, broker=200", lines[0])
        self.assertEqual(b.asked, ["7203.T"])

    def test_a_failed_read_by_contract_id_leaves_the_listing_result(self):
        b = ReconcileBroker({}, by_id=ConnectionError("conid lookup down"))
        code, lines, _ = self._run(b)
        self.assertEqual(code, cli.RECONCILE_DRIFT_EXIT_CODE)
        self.assertIn("local=100 (not at the broker)", lines[0])
        self.assertIn("Positions: the uncached read of 7203.T failed "
                      "(ConnectionError: conid lookup down)", lines[0])

    def test_every_read_failing_but_the_first_is_still_a_result(self):
        b = ReconcileBroker({}, fresh=RuntimeError("portfolio2 503"),
                            by_id=RuntimeError("portfolio2 503"))
        code, lines, _ = self._run(b)
        self.assertEqual(code, 1)
        self.assertIn("Positions: the uncached read failed (RuntimeError: portfolio2 503); "
                      "the uncached read of 7203.T failed (RuntimeError: portfolio2 503)",
                      lines[0])

    def test_the_listing_fails_and_the_read_by_contract_id_finds_the_shares(self):
        b = ReconcileBroker({}, fresh=RuntimeError("portfolio2 503"), by_id={"7203.T": 100})
        code, lines, _ = self._run(b)
        self.assertIsNone(code)
        self.assertEqual(lines, [])

    def test_the_alert_says_when_the_reads_are_in_doubt(self):
        nothing = "The broker reported no positions at all."
        # The uncached read failed, and the cached one showed nothing.
        code, lines, emails = self._run(ReconcileBroker({}, fresh=RuntimeError("portfolio2 503")))
        self.assertIn("Positions: the uncached read failed (RuntimeError: portfolio2 503)", lines[0])
        self.assertIn(nothing, lines[0])
        self.assertEqual(emails[0][1], lines[0])
        # The two reads differ on a ticker.
        code, lines, _ = self._run(ReconcileBroker({"7203.T": 40}, fresh={"7203.T": 60}))
        self.assertIn("7203.T Toyota: local=100, broker=60", lines[0])
        self.assertIn("Positions: cached / uncached read differ for 7203.T (40 / 60)", lines[0])
        self.assertNotIn(nothing, lines[0])
        # Both reads agree, and the broker does hold something else.
        code, lines, _ = self._run(ReconcileBroker({"6758.T": 300}))
        self.assertIn("local=100 (not at the broker)", lines[0])
        self.assertNotIn("Positions:", lines[0])
        self.assertNotIn(nothing, lines[0])

    def test_no_positions_line_only_when_the_ledger_holds_something(self):
        # An empty ledger against an empty broker is a match, not an alert.
        ledger = json.loads(json.dumps(LEDGER))
        ledger["positions"] = {}
        self.ledger.write_text(json.dumps(ledger))
        code, lines, _ = self._run(ReconcileBroker({}))
        self.assertIsNone(code)
        self.assertEqual(lines, [])
        # A cash alert with nothing held on either side does not carry it.
        b = ReconcileBroker({}, {"TotalCashValue": 600000.0})
        code, lines, _ = self._run(b, {"reconcile_cash_tolerance": 1})
        self.assertEqual(code, 1)
        self.assertIn("cash: ledger minus broker", lines[0])
        self.assertNotIn("no positions at all", lines[0])

    def test_a_row_with_no_shares_is_not_a_position(self):
        b = ReconcileBroker({"7203.T": 100, "6758.T": 0})
        code, lines, _ = self._run(b)
        self.assertIsNone(code)
        self.assertEqual(lines, [])
        self.assertEqual(b.reads, [False])

    # --- a difference on a ticker whose order is still tracked ---

    ORDER = {"order_id": "7", "shares": 100, "filled": 0, "filled_value": 0.0,
             "signal_price": 2900.0, "submitted_at": "2026-12-10 15:24:00"}

    def _track(self, ticker, side):
        ledger = json.loads(json.dumps(LEDGER))
        ledger["pending_orders"] = {ticker: {**self.ORDER, "side": side}}
        self.ledger.write_text(json.dumps(ledger))

    def test_drift_on_a_ticker_with_a_tracked_order_says_so(self):
        note = " [a {} order for it is still tracked: a fill may not be booked yet]"
        cases = [
            ("7203.T", "SELL", {}, "7203.T Toyota: local=100 (not at the broker)"),
            ("7203.T", "SELL", {"7203.T": 40}, "7203.T Toyota: local=100, broker=40"),
            ("6758.T", "BUY", {"7203.T": 100, "6758.T": 300},
             "6758.T: broker=300 (not in local)"),
        ]
        for ticker, side, held, line in cases:
            with self.subTest(line):
                self._track(ticker, side)
                code, lines, _ = self._run(ReconcileBroker(held))
                self.assertEqual(code, 1)           # still drift, still alerted
                self.assertIn(line + note.format(side), lines[0])

    def test_no_such_note_without_a_tracked_order(self):
        self._track("6758.T", "BUY")                # another ticker's order
        for held in ({}, {"7203.T": 40}, {"7203.T": 100, "9984.T": 300}):
            with self.subTest(held=held):
                code, lines, _ = self._run(ReconcileBroker(held))
                self.assertEqual(code, 1)
                self.assertNotIn("still tracked", lines[0])

    def test_broker_not_enabled_does_nothing(self):
        config = {"market": {"state_dir": str(self.dir)}, "backtest": dict(CFG),
                  "broker": {"enabled": False}}
        with mock.patch.object(cli, "load_config", return_value=config), \
                mock.patch.object(cli, "_build_live_broker") as build:
            cli.cmd_reconcile(mock.Mock(config=None))
        build.assert_not_called()

    def test_alert_helper_survives_a_notifier_that_raises(self):
        line = mock.MagicMock()
        line.return_value.send.side_effect = RuntimeError("boom")
        email = mock.MagicMock()
        email.return_value.send.return_value = True
        with mock.patch("kabu_trader.notifier.LineNotifier", line), \
                mock.patch("kabu_trader.email_notifier.EmailNotifier", email):
            sent = cli._reconcile_alert(
                {}, {"currency_symbol": "¥", "market_name": "JP"}, "s", "m")
        self.assertIs(sent, True)
        email.return_value.send.assert_called_once_with("s", "m")


class _PerTicker(Broker):
    """Broker whose order reply depends on the ticker."""

    def __init__(self, replies):
        super().__init__(positions={t: 100 for t in replies})
        self.replies = replies

    def place_order(self, **kw):
        self.placed.append(kw)
        reply = self.replies[kw["ticker"]]
        if isinstance(reply, Exception):
            raise reply
        return dict(reply)


class ExitLoopTests(_LedgerCase):
    """One position's exit raising must not keep the others' from going
    out. It used to: the stop behind it was never sent."""

    # Accepted, with a fill count nothing can parse: booking it raises. The
    # order is at the broker, so it is tracked (#63).
    POISON = {"order_id": "1", "status": "Submitted", "filled_shares": "n/a"}
    # The same for an order that has ended: nothing to track, and the exit
    # is tried again on the next check.
    POISON_ENDED = {"order_id": "1", "status": "Cancelled", "filled_shares": "n/a"}

    def _two(self, first, second):
        b = _PerTicker({first[0]: first[1], second[0]: second[1]})
        t = self.trader(b)
        del t.positions["7203.T"]
        self.hold(t, first[0])
        self.hold(t, second[0])
        return b, t

    @staticmethod
    def _check(t, minute):
        return t.check_stop_loss_take_profit({"1111.T": 900.0, "2222.T": 900.0}, at(minute))

    def test_the_exit_after_one_that_raises_still_goes_out(self):
        b, t = self._two(("1111.T", self.POISON), ("2222.T", FILLED))
        actions = self._check(t, 0)
        self.assertEqual([a["ticker"] for a in actions], ["2222.T"])
        self.assertEqual([o["ticker"] for o in b.placed], ["1111.T", "2222.T"])
        self.assertEqual(sorted(t.positions), ["1111.T"])
        (subject, body), = self.alerts()
        self.assertEqual(subject, "[kabu-trader] Live SELL FAILED: 1111.T")
        self.assertIn("stop_loss SELL for 1111.T failed: an unexpected error (ValueError", body)
        self.assertIn("The order is at the broker and tracked (id 1)", body)
        log = self.out.getvalue()
        self.assertIn("SELL 1111.T (stop_loss) raised ValueError", log)
        self.assertIn("Traceback (most recent call last)", log)

    def test_sales_made_before_the_error_are_returned_and_saved(self):
        b, t = self._two(("2222.T", FILLED), ("1111.T", self.POISON))
        actions = self._check(t, 0)
        self.assertEqual([a["ticker"] for a in actions], ["2222.T"])
        saved = json.loads((Path(self._tmp.name) / "state.json").read_text())
        self.assertEqual(sorted(saved["positions"]), ["1111.T"])

    def test_the_error_alert_is_limited_like_any_failing_sell(self):
        b, t = self._two(("1111.T", self.POISON_ENDED), ("2222.T", FILLED))
        for i in range(31):
            self._check(t, i)
        self.assertEqual(self.subjects(), [
            "[kabu-trader] Live SELL FAILED: 1111.T",
            "[kabu-trader] Live SELL still failing: 1111.T (31 attempts)",
        ])
        self.assertIn("it is not tracked: check the broker's orders", self.alerts()[0][1])
        self.assertEqual([o["ticker"] for o in b.placed].count("1111.T"), 31)

    def test_an_order_that_is_at_the_broker_is_not_sent_again_after_the_error(self):
        b, t = self._two(("1111.T", self.POISON), ("2222.T", FILLED))
        for i in range(31):
            self._check(t, i)
        self.assertEqual([o["ticker"] for o in b.placed], ["1111.T", "2222.T"])
        self.assertEqual(self.subjects(), ["[kabu-trader] Live SELL FAILED: 1111.T"])

    def test_an_exit_that_starts_raising_is_a_new_kind_of_failure(self):
        # Refused for five minutes (one alert), then the reply cannot be
        # booked: that is news, not a repeat to hold back for 30 minutes.
        b, t = self._two(("1111.T", dict(REJECTED)), ("2222.T", FILLED))
        for i in range(5):
            self._check(t, i)
        b.replies["1111.T"] = self.POISON
        self._check(t, 5)
        self.assertEqual(self.subjects(), [
            "[kabu-trader] Live SELL FAILED: 1111.T",
            "[kabu-trader] Live SELL failing for a new reason: 1111.T",
        ])
        self.assertIn("an unexpected error (ValueError", self.alerts()[1][1])

    def test_an_error_that_cannot_be_reported_does_not_stop_the_loop_either(self):
        b, t = self._two(("1111.T", self.POISON), ("2222.T", FILLED))
        with mock.patch.object(t, "_alert_sell_failure", side_effect=RuntimeError("boom")):
            actions = self._check(t, 0)
        self.assertEqual([a["ticker"] for a in actions], ["2222.T"])
        self.assertIn("the error could not be reported (boom)", self.out.getvalue())


if __name__ == "__main__":
    unittest.main()
