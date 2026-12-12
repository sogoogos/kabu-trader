"""An order is not sent again while the first one may be at the broker.

Regression for issue #63:

1. place_order raised after the broker had the order (the reply was lost:
   ibind retries a timed-out request, the order POST included, and then
   raises). The ledger took every exception as "not sent": a SELL was sent
   again on every exit check, a BUY was at the broker without the ledger
   knowing (no position, no stop).
2. A BUY the broker accepted and then ended unfilled was sent again on the
   next signal, every cycle, with an alert each time.
3. When booking the broker's reply raised, the order was at the broker and
   not tracked, and was sent again on the next check. And one tracked order
   that could not be followed stopped the poll, and with it the exit check
   that runs after it.

No network: the broker is a fake; the adapter tests use a fake ibind.
"""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from kabu_trader.brokers import OrderOutcomeUnknown, ibkr_webapi
from kabu_trader.paper_trader import PaperTrader, Position

CFG = {"initial_capital": 1000000, "commission_rate": 0.00088, "commission_min": 88,
       "position_size_pct": 0.1, "max_positions": 3, "shares_per_lot": 100,
       "stop_loss_pct": 0.05, "atr_stop_enabled": False,
       "trailing_stop_enabled": False, "max_hold_days": 0, "reentry_cooldown_days": 0}

FILLED = {"order_id": "2", "status": "Filled", "filled_shares": 100, "avg_fill_price": 900.0}
LOST = OrderOutcomeUnknown("TimeoutError: Reached max retries (3) for POST orders",
                           coid="kt-1-100")


def at(minute, day="2026-12-10"):
    h, m = divmod(10 * 60 + minute, 60)
    return f"{day} {h:02d}:{m:02d}:00"


class Broker:
    """place: reply dict, Exception, or a list of those consumed one per
    order (the last one repeats). orders: rows of the broker's order list,
    or an Exception. status: order id -> status reply."""

    readonly = False

    def __init__(self, positions=None, place=None, orders=None):
        self.positions = {"7203.T": 100} if positions is None else positions
        self.place = place if place is not None else dict(FILLED)
        self.orders = [] if orders is None else orders
        self.placed = []
        self.status = {}
        self.list_reads = 0

    def get_positions(self, fresh=False):
        return [{"ticker": t, "shares": s} for t, s in self.positions.items()]

    def get_position_shares(self, ticker, fresh=True):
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
        reply = self.status.get(str(order_id), {})
        if isinstance(reply, Exception):
            raise reply
        return dict(reply)

    def get_orders(self):
        self.list_reads += 1
        if isinstance(self.orders, Exception):
            raise self.orders
        return [dict(o) for o in self.orders]

    def get_account_summary(self):
        return {"AvailableFunds": 10_000_000}


def row(order_id, side="SELL", status="Submitted", ticker="7203.T", coid="kt-1-100"):
    return {"order_id": order_id, "coid": coid, "ticker": ticker, "side": side,
            "status": status}


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        out = redirect_stdout(io.StringIO())
        self.out = out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)

    def trader(self, broker, held=True, **cfg):
        self.notify = mock.MagicMock(return_value=True)
        t = PaperTrader({**CFG, **cfg}, state_dir=self.dir, live_broker=broker,
                        notify=self.notify)
        if held:
            t.positions["7203.T"] = Position("7203.T", "Toyota", 1000.0, 100,
                                             "2026-12-08 10:00:00", 5, [])
        return t

    def alerts(self):
        return [(c[0][0], c[0][1]) for c in self.notify.call_args_list]

    def subjects(self):
        return [s for s, _ in self.alerts()]

    @staticmethod
    def stop(t, minute, day="2026-12-10"):
        return t.check_stop_loss_take_profit({"7203.T": 900.0}, at(minute, day))

    @staticmethod
    def tick(t, minute, day="2026-12-10"):
        """One exit check as the monitor runs it: follow the tracked orders,
        then look at the exits. Returns the trades of both."""
        trades = t.poll_pending_orders(at(minute, day))
        return trades + t.check_stop_loss_take_profit({"7203.T": 900.0}, at(minute, day))

    @staticmethod
    def buy(t, minute, day="2026-12-10", ticker="6758.T"):
        return t.process_signal(ticker, "Sony", "BUY", 5, 1000.0, ["r"], at(minute, day),
                                current_prices={ticker: 1000.0})


# --------------------------------------------------------------------------- SELL

class LostSellReplyTests(_Case):
    def test_a_sell_whose_reply_was_lost_is_not_sent_again(self):
        b = Broker(place=LOST)
        t = self.trader(b)
        for i in range(3):
            self.assertEqual(self.stop(t, i), [])
        self.assertEqual(len(b.placed), 1)          # it used to be 3
        self.assertIn("7203.T", t.positions)
        order = t.pending_orders["7203.T"]
        self.assertEqual((order["side"], order["shares"], order["order_id"]),
                         ("SELL", 100, ""))
        self.assertIs(order["unconfirmed"], True)
        self.assertEqual(order["coid"], "kt-1-100")
        self.assertEqual(order["reason"], "stop_loss")

    def test_the_alert_says_the_outcome_is_not_known(self):
        t = self.trader(Broker(place=LOST))
        self.stop(t, 0)
        (subject, body), = self.alerts()
        self.assertEqual(subject, "[kabu-trader] Live SELL not confirmed: 7203.T")
        self.assertIn("the broker did not answer, so the order may or may not be there "
                      "(TimeoutError: Reached max retries (3) for POST orders)", body)
        self.assertIn("No other 7203.T order is sent until it is found there, or "
                      "2 look(s) have not shown it.", body)
        self.assertIn("The position is kept.", body)
        self.assertNotIn("retried on every check", body)    # it is not, for now
        self.assertEqual(self.notify.call_args[1], {"force_email": True})

    def test_found_in_the_order_list_it_is_followed_like_any_order(self):
        b = Broker(place=LOST)
        t = self.trader(b)
        self.stop(t, 0)
        b.orders = [row("9")]
        self.assertEqual(self.tick(t, 1), [])                # found, still working
        order = t.pending_orders["7203.T"]
        self.assertEqual(order["order_id"], "9")
        self.assertNotIn("unconfirmed", order)
        self.assertNotIn("absent_checks", order)
        subject, body = self.alerts()[-1]
        self.assertEqual(subject, "[kabu-trader] Live SELL order found at the broker: 7203.T")
        self.assertIn("is at the broker as order 9 (status Submitted)", body)
        b.status["9"] = {"status": "Filled", "filled_shares": 100, "avg_fill_price": 890.0}
        trades = self.tick(t, 2)
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 100, 890.0)])
        self.assertNotIn("7203.T", t.positions)
        self.assertEqual(t.pending_orders, {})
        self.assertEqual(len(b.placed), 1)                   # one order, ever

    def test_an_order_that_filled_before_the_first_look_is_booked(self):
        b = Broker(place=LOST)
        t = self.trader(b)
        self.stop(t, 0)
        b.orders = [row("9", status="Filled")]
        b.status["9"] = {"status": "Filled", "filled_shares": 100, "avg_fill_price": 880.0}
        b.positions = {}
        trades = self.tick(t, 1)
        self.assertEqual([(x["action"], x["price"]) for x in trades], [("SELL", 880.0)])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))
        self.assertEqual(len(b.placed), 1)

    def test_not_in_the_list_twice_it_is_sent_again(self):
        b = Broker(place=[LOST, FILLED])
        t = self.trader(b)
        self.stop(t, 0)
        self.assertEqual(self.tick(t, 1), [])                # look 1 of 2: still tracked
        self.assertEqual(t.pending_orders["7203.T"]["absent_checks"], 1)
        self.assertEqual(len(b.placed), 1)
        trades = self.tick(t, 2)                             # look 2: dropped, re-sent
        self.assertEqual([x["action"] for x in trades], ["SELL"])
        self.assertEqual(len(b.placed), 2)
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))
        self.assertEqual(self.subjects()[:2], [
            "[kabu-trader] Live SELL not confirmed: 7203.T",
            "[kabu-trader] Live SELL failing for a new reason: 7203.T",
        ])
        body = self.alerts()[1][1]
        self.assertIn("is not in the broker's order list (2 look(s)): it counts as not "
                      "placed and is sent again on the next check", body)

    def test_looks_a_few_seconds_apart_count_as_one(self):
        # A full cycle polls twice, and the list may not show a new order
        # at once: a look counts 30 s after the order or the look before.
        b = Broker(place=[LOST, FILLED])
        t = self.trader(b)
        self.stop(t, 0)                                      # sent at 10:00:00

        def look(second):
            t.poll_pending_orders(f"2026-12-10 10:{second // 60:02d}:{second % 60:02d}")
            return t.pending_orders.get("7203.T", {}).get("absent_checks")

        self.assertEqual(look(5), 0)                         # too soon after sending
        self.assertEqual(look(29), 0)
        self.assertEqual(look(30), 1)                        # 30 s: counts
        self.assertEqual(look(35), 1)                        # 5 s after that look
        self.assertEqual(look(59), 1)
        self.assertIsNone(look(60))                          # 30 s after it: dropped
        self.assertEqual(t.pending_orders, {})

    def test_a_clock_that_went_backwards_does_not_stop_the_count(self):
        b = Broker(place=LOST)
        t = self.trader(b)
        self.stop(t, 5)
        t.poll_pending_orders(at(1))                         # "before" it was sent
        self.assertEqual(t.pending_orders["7203.T"]["absent_checks"], 1)

    def test_found_at_once_whatever_the_time(self):
        b = Broker(place=LOST)
        t = self.trader(b)
        self.stop(t, 0)
        b.orders = [row("9")]
        t.poll_pending_orders("2026-12-10 10:00:01")
        self.assertEqual(t.pending_orders["7203.T"]["order_id"], "9")

    def test_the_number_of_looks_is_configurable(self):
        for need in (1, 3):
            with self.subTest(need=need):
                b = Broker(place=[LOST, FILLED])
                t = self.trader(b, unconfirmed_order_checks=need)
                self.stop(t, 0)
                for i in range(1, need):
                    self.tick(t, i)
                    self.assertEqual(len(b.placed), 1)
                self.tick(t, need)
                self.assertEqual(len(b.placed), 2)

    def test_an_unusable_setting_means_two_looks_and_never_none(self):
        for bad, want in (("x", 2), (None, 2), ([1], 2), (0, 1), (-3, 1), ("3", 3)):
            with self.subTest(bad=bad):
                t = self.trader(Broker(), unconfirmed_order_checks=bad)
                self.assertEqual(t.unconfirmed_order_checks, want)
        self.assertEqual(self.trader(Broker()).unconfirmed_order_checks, 2)

    def test_a_list_that_cannot_be_read_is_no_look_at_all(self):
        b = Broker(place=LOST, orders=ConnectionError("orders endpoint down"))
        t = self.trader(b)
        self.stop(t, 0)
        for i in range(1, 6):
            self.assertEqual(self.tick(t, i), [])
        self.assertEqual(t.pending_orders["7203.T"]["absent_checks"], 0)
        self.assertEqual(len(b.placed), 1)
        self.assertEqual(b.list_reads, 5)

    def test_looks_need_not_be_consecutive_but_an_unreadable_list_is_not_one(self):
        b = Broker(place=[LOST, FILLED])
        t = self.trader(b)
        self.stop(t, 0)
        self.tick(t, 1)                                      # look 1
        b.orders = ConnectionError("down")
        self.tick(t, 2)                                      # no look
        self.assertEqual(len(b.placed), 1)
        b.orders = []
        self.tick(t, 3)                                      # look 2
        self.assertEqual(len(b.placed), 2)

    def test_the_client_order_id_decides_when_the_list_carries_it(self):
        # Another SELL for the ticker is working (sent by hand, say): with a
        # different client order id it is not this order.
        b = Broker(place=LOST)
        t = self.trader(b)
        self.stop(t, 0)
        b.orders = [row("7", coid="manual-1")]
        self.tick(t, 1)
        self.assertEqual(t.pending_orders["7203.T"]["order_id"], "")
        self.assertEqual(t.pending_orders["7203.T"]["absent_checks"], 1)
        # Ours appears next to it: picked by its id, not by being alone.
        b.orders = [row("7", coid="manual-1"), row("9")]
        self.tick(t, 2)
        self.assertEqual(t.pending_orders["7203.T"]["order_id"], "9")

    def test_the_client_order_id_alone_is_enough(self):
        # The list names the row differently (no ".T"): ticker and side
        # would not find it, the client order id does.
        b = Broker(place=LOST)
        t = self.trader(b)
        self.stop(t, 0)
        b.orders = [row("9", ticker="7203")]
        self.tick(t, 1)
        self.assertEqual(t.pending_orders["7203.T"]["order_id"], "9")

    def test_a_row_without_an_order_id_is_not_the_order(self):
        b = Broker(place=LOST)
        t = self.trader(b)
        self.stop(t, 0)
        b.orders = [row("")]
        self.tick(t, 1)
        order = t.pending_orders["7203.T"]
        self.assertEqual((order["order_id"], order["absent_checks"]), ("", 1))
        self.assertIs(order["unconfirmed"], True)

    def test_the_order_is_on_disk_before_anything_else_runs(self):
        # Not left to the caller's save: whatever fails after this point in
        # the same check, a restart must not send the order again.
        b = Broker(place=LOST)
        t = self.trader(b)
        self.assertIsNone(t._sell("7203.T", 900.0, "stop_loss", at(0)))
        saved = json.loads((self.dir / "state.json").read_text())
        self.assertIs(saved["pending_orders"]["7203.T"]["unconfirmed"], True)

    def test_without_client_order_ids_ticker_and_side_decide(self):
        b = Broker(place=LOST)
        t = self.trader(b)
        self.stop(t, 0)
        b.orders = [row("5", side="BUY", coid=""), row("6", ticker="6758.T", coid=""),
                    row("9", coid="")]
        self.tick(t, 1)
        self.assertEqual(t.pending_orders["7203.T"]["order_id"], "9")

    def test_a_first_order_that_filled_unseen_is_not_sold_twice(self):
        # Not in the list (two looks), but the shares are gone: the re-send
        # is limited to what the broker holds, which is nothing.
        b = Broker(place=LOST)
        t = self.trader(b)
        self.stop(t, 0)
        b.positions = {}
        self.tick(t, 1)
        self.tick(t, 2)
        self.assertEqual(len(b.placed), 1)
        self.assertIn("[kabu-trader] Live SELL blocked, not held at broker: 7203.T",
                      self.subjects())

    def test_a_restart_does_not_forget_the_order(self):
        b = Broker(place=LOST)
        t = self.trader(b)
        self.stop(t, 0)
        saved = json.loads((self.dir / "state.json").read_text())
        self.assertIs(saved["pending_orders"]["7203.T"]["unconfirmed"], True)
        again = PaperTrader(dict(CFG), state_dir=self.dir, live_broker=b,
                            notify=mock.MagicMock())
        self.assertEqual(again.check_stop_loss_take_profit({"7203.T": 900.0}, at(1)), [])
        self.assertEqual(len(b.placed), 1)
        b.orders = [row("9")]
        again.poll_pending_orders(at(2))
        self.assertEqual(again.pending_orders["7203.T"]["order_id"], "9")

    def test_an_error_that_says_not_sent_is_retried_as_before(self):
        b = Broker(place=RuntimeError("HTTP 400: order rejected"))
        t = self.trader(b)
        for i in range(3):
            self.stop(t, i)
        self.assertEqual(len(b.placed), 3)
        self.assertEqual(t.pending_orders, {})
        self.assertEqual(self.subjects(), ["[kabu-trader] Live SELL FAILED: 7203.T"])
        self.assertIn("retried on every check", self.alerts()[0][1])

    def test_a_reply_lost_once_then_answered_is_one_working_order(self):
        # What used to be two SELLs for one position: the first never
        # tracked, the second sent a minute later.
        b = Broker(place=[LOST, {"order_id": "2", "status": "Submitted", "filled_shares": 0}])
        t = self.trader(b)
        self.stop(t, 0)
        b.orders = [row("1")]
        for i in range(1, 5):
            self.tick(t, i)
        self.assertEqual(len(b.placed), 1)
        self.assertEqual(t.pending_orders["7203.T"]["order_id"], "1")

    def test_an_order_from_yesterday_without_an_id_matches_no_row(self):
        b = Broker(place={"order_id": "", "status": "Submitted", "filled_shares": 0})
        t = self.trader(b)
        self.stop(t, 0)                                      # accepted without an id
        self.assertEqual(t.pending_orders["7203.T"]["order_id"], "")
        # Next day: a row without an id is in the list. It is not this order.
        b.get_orders = lambda: [{"order_id": "", "ticker": "7203.T", "side": "SELL",
                                 "status": "Filled", "filled": 100, "avg_fill_price": 1.0}]
        trades = t.poll_pending_orders(at(0, "2026-12-11"))
        self.assertEqual(trades, [])
        self.assertIn("7203.T", t.positions)                 # nothing booked at 1.0
        self.assertEqual(t.pending_orders, {})
        self.assertIn("[kabu-trader] Live SELL order status unknown: 7203.T", self.subjects())


# --------------------------------------------------------------------------- BUY

class LostBuyReplyTests(_Case):
    def test_a_buy_whose_reply_was_lost_is_tracked_not_forgotten(self):
        b = Broker(place=LOST)
        t = self.trader(b, held=False)
        self.assertIsNone(self.buy(t, 0))
        order = t.pending_orders["6758.T"]
        self.assertEqual((order["side"], order["shares"], order["unconfirmed"]),
                         ("BUY", 100, True))
        self.assertEqual((order["name"], order["score"], order["reasons"]), ("Sony", 5, ["r"]))
        (subject, body), = self.alerts()
        self.assertEqual(subject, "[kabu-trader] Live BUY not confirmed: 6758.T")
        self.assertIn("may or may not be there", body)
        # Not marked "rejected today": that would be a claim about the order.
        self.assertEqual(t._buy_rejected_on, {})
        for i in range(1, 4):
            self.assertIsNone(self.buy(t, i * 5))
        self.assertEqual(len(b.placed), 1)

    def test_found_and_filled_it_becomes_a_position_with_its_stop(self):
        b = Broker(place=LOST)
        t = self.trader(b, held=False)
        self.buy(t, 0)
        b.orders = [row("4", side="BUY", status="Filled", ticker="6758.T")]
        b.status["4"] = {"status": "Filled", "filled_shares": 100, "avg_fill_price": 1010.0}
        trades = t.poll_pending_orders(at(1))
        self.assertEqual([(x["action"], x["ticker"], x["shares"], x["price"]) for x in trades],
                         [("BUY", "6758.T", 100, 1010.0)])
        pos = t.positions["6758.T"]
        self.assertEqual((pos.name, pos.shares, pos.entry_price), ("Sony", 100, 1010.0))
        self.assertEqual(t.pending_orders, {})
        # And the stop works on it.
        b.positions = {"6758.T": 100}
        b.place = dict(FILLED)
        sold = t.check_stop_loss_take_profit({"6758.T": 900.0}, at(2))
        self.assertEqual([x["ticker"] for x in sold], ["6758.T"])

    def test_not_in_the_list_it_counts_as_not_placed_for_the_day(self):
        b = Broker(place=LOST)
        t = self.trader(b, held=False)
        self.buy(t, 0)
        t.poll_pending_orders(at(1))
        self.assertIn("6758.T", t.pending_orders)
        t.poll_pending_orders(at(2))
        self.assertEqual(t.pending_orders, {})
        self.assertEqual(t._buy_rejected_on, {"6758.T": "2026-12-10"})
        subject, body = self.alerts()[-1]
        self.assertEqual(subject, "[kabu-trader] Live BUY was not placed: 6758.T")
        self.assertIn("No further 6758.T BUY is sent on 2026-12-10", body)
        self.assertIsNone(self.buy(t, 10))
        self.assertEqual(len(b.placed), 1)
        b.place = dict(FILLED)
        self.assertIsNotNone(self.buy(t, 0, day="2026-12-11"))   # the next day it may
        self.assertEqual(len(b.placed), 2)

    def test_a_buy_that_was_refused_is_still_just_refused(self):
        b = Broker(place=RuntimeError("HTTP 400: rejected"))
        t = self.trader(b, held=False)
        self.buy(t, 0)
        self.assertEqual(t.pending_orders, {})
        self.assertEqual(t._buy_rejected_on, {"6758.T": "2026-12-10"})
        self.assertEqual(self.subjects(), ["[kabu-trader] Live BUY order FAILED: 6758.T"])


class BuyEndedUnfilledTests(_Case):
    ACCEPTED = {"order_id": "1", "status": "Submitted", "filled_shares": 0}

    def _cycles(self, t, n, day="2026-12-10"):
        for i in range(n):
            t.poll_pending_orders(at(i * 5, day))
            self.buy(t, i * 5, day)

    def test_it_is_not_sent_again_every_cycle(self):
        b = Broker(place=dict(self.ACCEPTED))
        b.status["1"] = {"status": "Inactive", "filled_shares": 0}
        t = self.trader(b, held=False)
        self._cycles(t, 4)
        self.assertEqual(len(b.placed), 1)                   # it used to be 4
        self.assertEqual(self.subjects(),
                         ["[kabu-trader] Live BUY order ended unfilled: 6758.T"])
        self.assertIn("No further 6758.T BUY is sent on 2026-12-10.", self.alerts()[0][1])
        self.assertEqual(t._buy_rejected_on, {"6758.T": "2026-12-10"})

    def test_the_next_day_it_may_be_bought(self):
        b = Broker(place=dict(self.ACCEPTED))
        b.status["1"] = {"status": "Cancelled", "filled_shares": 0}
        t = self.trader(b, held=False)
        self._cycles(t, 2)
        self._cycles(t, 1, day="2026-12-11")
        self.assertEqual(len(b.placed), 2)

    def test_a_partly_filled_buy_that_ended_is_not_marked(self):
        b = Broker(place=dict(self.ACCEPTED))
        b.status["1"] = {"status": "Cancelled", "filled_shares": 0}
        t = self.trader(b, held=False, position_size_pct=0.2)    # 200 shares
        self.buy(t, 0)
        b.status["1"] = {"status": "Cancelled", "filled_shares": 100, "avg_fill_price": 1000.0}
        t.poll_pending_orders(at(5))
        self.assertEqual(t.positions["6758.T"].shares, 100)
        self.assertEqual(t._buy_rejected_on, {})

    def test_a_buy_we_cancelled_ourselves_is_not_marked(self):
        b = Broker(place=dict(self.ACCEPTED))
        t = self.trader(b, held=False)
        self.buy(t, 0)
        t.pending_orders["6758.T"]["cancel_requested_at"] = at(1)
        b.status["1"] = {"status": "Cancelled", "filled_shares": 0}
        t.poll_pending_orders(at(5))
        self.assertEqual(t.pending_orders, {})
        self.assertEqual(t._buy_rejected_on, {})
        self.notify.assert_not_called()

    def test_a_sell_that_ended_unfilled_is_still_sent_again(self):
        # An exit has to keep trying; only its alert is limited (#41).
        b = Broker(place=dict(self.ACCEPTED))
        b.status["1"] = {"status": "Inactive", "filled_shares": 0}
        t = self.trader(b)
        for i in range(3):
            self.tick(t, i)
        self.assertEqual(len(b.placed), 3)


# --------------------------------------------------------------------------- booking

class ReplyNotBookedTests(_Case):
    # Accepted, with a fill count nothing can parse: booking it raises.
    POISON = {"order_id": "1", "status": "Submitted", "filled_shares": "n/a"}

    def test_a_sell_whose_reply_cannot_be_booked_is_tracked_not_resent(self):
        b = Broker(place=dict(self.POISON))
        t = self.trader(b)
        for i in range(5):
            self.assertEqual(self.stop(t, i), [])            # the loop guard reports it
        self.assertEqual(len(b.placed), 1)                   # it used to be 5
        self.assertEqual(t.pending_orders["7203.T"]["order_id"], "1")
        (subject, body), = self.alerts()
        self.assertEqual(subject, "[kabu-trader] Live SELL FAILED: 7203.T")
        self.assertIn("The order is at the broker and tracked (id 1): it is not sent again",
                      body)
        self.assertNotIn("retried on every check", body)
        saved = json.loads((self.dir / "state.json").read_text())
        self.assertEqual(saved["pending_orders"]["7203.T"]["order_id"], "1")

    def test_its_fill_is_booked_once_the_status_can_be_read(self):
        b = Broker(place=dict(self.POISON))
        t = self.trader(b)
        self.stop(t, 0)
        b.status["1"] = {"status": "Filled", "filled_shares": 100, "avg_fill_price": 905.0}
        trades = self.tick(t, 1)
        self.assertEqual([(x["action"], x["price"]) for x in trades], [("SELL", 905.0)])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))
        self.assertEqual(len(b.placed), 1)

    def test_an_accepted_reply_without_an_id_is_tracked_too(self):
        b = Broker(place={"order_id": "", "status": "Submitted", "filled_shares": "n/a"})
        t = self.trader(b)
        self.stop(t, 0)
        self.assertEqual(t.pending_orders["7203.T"]["order_id"], "")
        self.stop(t, 1)
        self.assertEqual(len(b.placed), 1)

    def test_an_order_that_has_ended_is_not_tracked(self):
        for status in ("Cancelled", "Rejected", "Inactive", "Filled"):
            with self.subTest(status=status):
                b = Broker(place={"order_id": "1", "status": status, "filled_shares": "n/a"})
                t = self.trader(b)
                self.stop(t, 0)
                self.assertEqual(t.pending_orders, {})
                body = self.alerts()[0][1]
                self.assertIn("it is not tracked: check the broker's orders", body)

    def test_a_reply_with_neither_id_nor_status_is_not_tracked(self):
        b = Broker(place={"order_id": "", "status": "", "filled_shares": "n/a"})
        t = self.trader(b)
        self.stop(t, 0)
        self.assertEqual(t.pending_orders, {})

    def test_a_buy_whose_reply_cannot_be_booked_is_tracked_and_still_raises(self):
        b = Broker(place=dict(self.POISON))
        t = self.trader(b, held=False)
        with self.assertRaises(ValueError):
            self.buy(t, 0)
        self.assertEqual(t.pending_orders["6758.T"]["side"], "BUY")
        # Saved although the error went past the caller's own save.
        saved = json.loads((self.dir / "state.json").read_text())
        self.assertEqual(saved["pending_orders"]["6758.T"]["order_id"], "1")
        self.assertIsNone(self.buy(t, 5))                    # not sent again
        self.assertEqual(len(b.placed), 1)

    def test_a_fill_booked_before_the_error_is_not_booked_again(self):
        # 40 of 100 filled, and the tracking step raises: the order is kept
        # with 40 booked, and the next poll adds only what is new.
        b = Broker(place={"order_id": "1", "status": "Submitted", "filled_shares": 40,
                          "avg_fill_price": 900.0})
        t = self.trader(b)
        real = t._book_fill

        def book_then_fail(*args):
            real(*args)
            raise RuntimeError("boom")          # after the 40 were booked

        with mock.patch.object(t, "_book_fill", book_then_fail):
            self.stop(t, 0)
        order = t.pending_orders["7203.T"]
        self.assertEqual((order["order_id"], order["filled"]), ("1", 40))
        self.assertEqual(t.positions["7203.T"].shares, 60)
        b.status["1"] = {"status": "Filled", "filled_shares": 100, "avg_fill_price": 900.0}
        trades = t.poll_pending_orders(at(1))
        self.assertEqual([x["shares"] for x in trades], [60])
        self.assertNotIn("7203.T", t.positions)


class PollGuardTests(_Case):
    def _two_orders(self):
        b = Broker(positions={"1111.T": 100, "2222.T": 100},
                   place={"order_id": "x", "status": "Submitted", "filled_shares": 0})
        t = self.trader(b, held=False)
        for i, ticker in enumerate(("1111.T", "2222.T")):
            t.positions[ticker] = Position(ticker, ticker, 1000.0, 100,
                                           "2026-12-08 10:00:00", 5, [])
            b.place["order_id"] = str(i + 1)
            t.check_stop_loss_take_profit({ticker: 900.0}, at(0))
        self.assertEqual(sorted(t.pending_orders), ["1111.T", "2222.T"])
        self.notify.reset_mock()
        return b, t

    def test_a_status_whose_numbers_cannot_be_read_is_a_failed_read(self):
        b, t = self._two_orders()
        b.status["1"] = {"status": "Submitted", "filled_shares": "n/a"}
        b.status["2"] = {"status": "Filled", "filled_shares": 100, "avg_fill_price": 900.0}
        trades = t.poll_pending_orders(at(1))            # used to raise ValueError
        self.assertEqual([x["ticker"] for x in trades], ["2222.T"])
        self.assertEqual(sorted(t.pending_orders), ["1111.T"])
        self.assertIn("order 1 for 1111.T: status unavailable", self.out.getvalue())
        self.notify.assert_not_called()

    def test_an_unreadable_price_is_a_failed_read_too(self):
        b, t = self._two_orders()
        b.status["1"] = {"status": "Filled", "filled_shares": 100, "avg_fill_price": "n/a"}
        b.status["2"] = {"status": "Filled", "filled_shares": 100, "avg_fill_price": 900.0}
        trades = t.poll_pending_orders(at(1))
        self.assertEqual([x["ticker"] for x in trades], ["2222.T"])
        self.assertIn("1111.T", t.positions)             # nothing booked at a made-up price

    def test_one_order_that_cannot_be_followed_does_not_stop_the_others(self):
        b, t = self._two_orders()
        b.status["2"] = {"status": "Filled", "filled_shares": 100, "avg_fill_price": 900.0}
        real = t._poll_order

        def poll(ticker, order, timestamp):
            if ticker == "1111.T":
                raise RuntimeError("cannot follow")
            return real(ticker, order, timestamp)

        with mock.patch.object(t, "_poll_order", poll):
            trades = t.poll_pending_orders(at(1))
            again = t.poll_pending_orders(at(2))
        self.assertEqual([x["ticker"] for x in trades], ["2222.T"])
        self.assertEqual(again, [])
        self.assertEqual(sorted(t.pending_orders), ["1111.T"])       # still tracked
        (subject, body), = self.alerts()                               # once per order
        self.assertEqual(subject, "[kabu-trader] Live SELL order cannot be followed: 1111.T")
        self.assertIn("reading its status raised RuntimeError: cannot follow", body)
        self.assertIn("no other 1111.T order is sent, a stop for it included", body)
        log = self.out.getvalue()
        self.assertEqual(log.count("Traceback (most recent call last)"), 1)
        self.assertEqual(log.count("could not be followed (RuntimeError: cannot follow)"), 2)

    def test_the_exit_check_after_the_poll_still_runs(self):
        # Monitor order: poll, then exits. A third position's stop goes out
        # although an order ahead of it cannot be followed.
        b, t = self._two_orders()
        b.status["1"] = {"status": "Submitted", "filled_shares": "n/a"}
        t.positions["3333.T"] = Position("3333.T", "C", 1000.0, 100,
                                         "2026-12-08 10:00:00", 5, [])
        b.positions["3333.T"] = 100
        b.place = {"order_id": "3", "status": "Filled", "filled_shares": 100,
                   "avg_fill_price": 900.0}
        t.poll_pending_orders(at(1))
        sold = t.check_stop_loss_take_profit(
            {"1111.T": 900.0, "2222.T": 900.0, "3333.T": 900.0}, at(1))
        self.assertEqual([x["ticker"] for x in sold], ["3333.T"])

    def test_a_poll_error_that_cannot_be_reported_is_swallowed_as_well(self):
        b, t = self._two_orders()
        with mock.patch.object(t, "_poll_order", side_effect=RuntimeError("x")), \
                mock.patch.object(t, "_alert_live", side_effect=RuntimeError("alert down")):
            self.assertEqual(t.poll_pending_orders(at(1)), [])
        self.assertIn("the error could not be reported (alert down)", self.out.getvalue())


# --------------------------------------------------------------------------- adapter

class ExternalBrokerError(Exception):
    """Same name and shape as ibind's; the adapter goes by the name."""

    def __init__(self, *args, status_code=None):
        self.status_code = status_code
        super().__init__(*args)


class _Result:
    def __init__(self, data):
        self.data = data


class AdapterOutcomeTests(unittest.TestCase):
    def setUp(self):
        self.fake_ibind = mock.MagicMock()
        for p in (mock.patch.dict(sys.modules, {"ibind": self.fake_ibind}),
                  mock.patch.object(ibkr_webapi.time, "sleep"),
                  mock.patch.object(ibkr_webapi.time, "time", return_value=1700000000.9)):
            p.start()
            self.addCleanup(p.stop)
        self.b = ibkr_webapi.IBKRWebAPIBroker(account_id="U0", paper=False)
        self.client = mock.MagicMock()
        self.client.place_order.return_value = _Result(
            [{"order_id": "1", "order_status": "Submitted"}])
        self.client.order_status.return_value = _Result(
            {"order_status": "Filled", "cum_fill": "100.0", "average_price": "3000.0"})
        self.b._client = self.client
        self.b._ensure_brokerage_session = lambda c=None: None
        self.b._conid_cache["7203.T"] = 123

    def _place(self):
        return self.b.place_order("7203.T", "SELL", 100)

    def test_a_timeout_is_an_unknown_outcome_and_carries_the_client_order_id(self):
        self.client.place_order.side_effect = TimeoutError(
            "IbkrClient: Reached max retries (3) for POST https://api/orders {}")
        with self.assertRaises(OrderOutcomeUnknown) as cm:
            self._place()
        self.assertEqual(cm.exception.coid, "kt-123-1700000000")
        self.assertIn("TimeoutError: IbkrClient: Reached max retries (3)", str(cm.exception))
        self.assertIsInstance(cm.exception.__cause__, TimeoutError)

    def test_errors_that_leave_the_outcome_open(self):
        cases = [
            ExternalBrokerError("IbkrClient: Connection error reset by peer for POST url"),
            ExternalBrokerError("IbkrClient: request error: boom"),
            ExternalBrokerError("IbkrClient: failed to complete request: POST url"),
            ExternalBrokerError("IbkrClient: Timeout error (10S)", status_code=200),
            ExternalBrokerError("IbkrClient: API returned invalid JSON."),
            ExternalBrokerError("While handling questions unknown data was returned: 'x'"),
            ExternalBrokerError("Order couldn't be submitted. Orders are already registered: []"),
            ExternalBrokerError("response error :: 502 :: Bad Gateway", status_code=502),
            ExternalBrokerError("response error :: 503 :: Unavailable", status_code=503),
            ExternalBrokerError("response error :: 504 :: Gateway Timeout", status_code=504),
        ]
        for exc in cases:
            with self.subTest(str(exc)[:50]):
                self.client.place_order.side_effect = exc
                with self.assertRaises(OrderOutcomeUnknown):
                    self._place()

    def test_errors_that_are_the_brokers_answer_stay_what_they_are(self):
        cases = [
            ExternalBrokerError("response error :: 400 :: Bad Request", status_code=400),
            ExternalBrokerError("response error :: 401 :: Unauthorized", status_code=401),
            ExternalBrokerError("response error :: 500 :: Internal Server Error", status_code=500),
            ExternalBrokerError("While handling questions an error was returned: {'error': 'x'}"),
            RuntimeError("A question was not given a positive reply."),
            # Only ibind's own error type is read for these texts.
            RuntimeError("request error: raised somewhere in this process"),
            ValueError("anything else"),
        ]
        for exc in cases:
            with self.subTest(str(exc)[:50]):
                self.client.place_order.side_effect = exc
                with self.assertRaises(type(exc)) as cm:
                    self._place()
                self.assertIs(cm.exception, exc)

    def test_what_fails_before_the_request_is_not_an_unknown_outcome(self):
        self.b.readonly = True
        with self.assertRaises(PermissionError):
            self._place()
        self.b.readonly = False
        self.b._conid_cache.clear()
        self.b._resolve_conid = mock.Mock(side_effect=ValueError("No conid found"))
        with self.assertRaises(ValueError):
            self._place()
        self.b._ensure_brokerage_session = mock.Mock(side_effect=ConnectionError("not established"))
        with self.assertRaises(ConnectionError):
            self._place()
        self.client.place_order.assert_not_called()

    def test_a_reply_that_cannot_be_read_is_an_unknown_outcome(self):
        for data in ("garbage", ["x"], 7):
            with self.subTest(data=data):
                self.client.place_order.return_value = _Result(data)
                with self.assertRaises(OrderOutcomeUnknown) as cm:
                    self._place()
                self.assertIn("could not be read", str(cm.exception))
                self.assertEqual(cm.exception.coid, "kt-123-1700000000")

    def test_a_status_that_cannot_be_parsed_after_acceptance_does_not_raise(self):
        # This used to raise out of place_order with the order accepted.
        for status_reply in ({"order_status": "Submitted", "cum_fill": "1,000", "average_price": "x"},
                             None, "text"):
            with self.subTest(status_reply=status_reply):
                self.client.order_status.return_value = _Result(status_reply)
                r = self._place()
                self.assertEqual((r["order_id"], r["status"], r["filled_shares"]),
                                 ("1", "Submitted", 0))
        self.client.order_status.side_effect = TimeoutError("status timed out")
        r = self._place()
        self.assertEqual((r["order_id"], r["status"], r["filled_shares"]), ("1", "Submitted", 0))

    def test_a_normal_fill_is_still_reported(self):
        r = self._place()
        self.assertEqual((r["status"], r["filled_shares"], r["avg_fill_price"]),
                         ("Filled", 100, 3000.0))

    def test_order_list_rows_carry_the_client_order_id_when_the_broker_gives_it(self):
        self.client.live_orders.return_value = _Result({"orders": [
            {"orderId": 5, "order_ref": "kt-123-1", "ticker": "7203", "currency": "JPY",
             "side": "SELL", "status": "Submitted", "totalSize": "100"},
            {"orderId": 6, "ticker": "7203", "currency": "JPY", "side": "SELL",
             "status": "Filled", "totalSize": "100", "filledQuantity": "100"},
        ]})
        rows = self.b.get_orders()
        self.assertEqual([(r["order_id"], r["coid"]) for r in rows],
                         [("5", "kt-123-1"), ("6", "")])


if __name__ == "__main__":
    unittest.main()
