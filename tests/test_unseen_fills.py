"""A tracked order whose status can no longer be read is booked from the
broker's executions.

The status endpoint answers for the orders the brokerage session knows.
Asked on the live account, 2026-12-18, from a session opened later, for an
order that had filled: HTTP 503, "Order <id> is not found". The order list
of that session did not show the order either. Its executions did.

So a working order that filled while nobody looked, and whose session was
then started again, was never booked: every status read failed, it stayed
"still working" for the rest of the day, and the next day it was dropped
with "status unknown, run reconcile". A BUY left shares at the broker
without a stop; a SELL left the position in the ledger. No lost reply is
needed for this (issue #73 was about that case).

Now, while the status of a tracked order cannot be read, the fills are
taken from the executions: by the order id, or by the client order id the
order was sent under if no row carries that order id. Only fills are taken.
Whether an order that is not filled in full has ended is not decided from
them, and no order is sent because of what they show.

No network: the broker is a fake, and the adapter test uses a fake ibind.
"""

import io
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

COID = "kt-123-1700000000"
WORKING = {"order_id": "5", "status": "Submitted", "filled_shares": 0, "avg_fill_price": 0.0,
           "coid": COID}
NOT_FOUND = RuntimeError('503 :: Service Unavailable :: {"error":"Order 5 is not found"}')
GONE = "[kabu-trader] Live SELL order status unknown: 7203.T"


def at(minute, day="2026-12-10"):
    h, m = divmod(10 * 60 + minute, 60)
    return f"{day} {h:02d}:{m:02d}:00"


def fill(shares=100, price=890.0, side="SELL", coid=COID, order_id="5", eid="e1"):
    """One row of the adapter's get_executions."""
    return {"execution_id": eid, "order_id": order_id, "coid": coid, "side": side,
            "shares": shares, "price": price, "time": "20261210-01:00:30"}


class Broker:
    """place: the reply to an order (the last of a list repeats). orders:
    rows of the order list, or an Exception. executions: rows of
    get_executions, or an Exception. status: order id -> status reply or
    Exception; an id without an entry reads NOT_FOUND."""

    readonly = False

    def __init__(self, positions=None, place=None, executions=None):
        self.positions = {"7203.T": 100} if positions is None else positions
        self.place = dict(WORKING) if place is None else place
        self.orders = []
        self.executions = [] if executions is None else executions
        self.status = {}
        self.placed = []
        self.execution_reads = 0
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
        reply = self.status.get(str(order_id), NOT_FOUND)
        if isinstance(reply, Exception):
            raise reply
        return dict(reply)

    def get_orders(self):
        self.list_reads += 1
        if isinstance(self.orders, Exception):
            raise self.orders
        return [dict(o) for o in self.orders]

    def get_executions(self):
        self.execution_reads += 1
        if isinstance(self.executions, Exception):
            raise self.executions
        return [dict(r) for r in self.executions]

    def cancel_order(self, order_id):
        return True

    def get_account_summary(self):
        return {"AvailableFunds": 10_000_000}


class ListOnlyBroker(Broker):
    """An adapter without executions (the TWS adapter)."""

    get_executions = None


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        out = redirect_stdout(io.StringIO())
        self.out = out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)

    def trader(self, broker, held=True, shares=100, **cfg):
        for old in self.dir.iterdir():
            old.unlink()
        self.notify = mock.MagicMock(return_value=True)
        t = PaperTrader({**CFG, **cfg}, state_dir=self.dir, live_broker=broker,
                        notify=self.notify)
        if held:
            t.positions["7203.T"] = Position("7203.T", "Toyota", 1000.0, shares,
                                             "2026-12-08 10:00:00", 5, [])
            broker.positions = {"7203.T": shares}
        return t

    def subjects(self):
        return [c[0][0] for c in self.notify.call_args_list]

    def bodies(self):
        return [c[0][1] for c in self.notify.call_args_list]

    @staticmethod
    def stop(t, minute, day="2026-12-10"):
        return t.check_stop_loss_take_profit({"7203.T": 900.0}, at(minute, day))

    @staticmethod
    def tick(t, minute, day="2026-12-10"):
        trades = t.poll_pending_orders(at(minute, day))
        return trades + t.check_stop_loss_take_profit({"7203.T": 900.0}, at(minute, day))

    def working_sell(self, shares=100, **kw):
        """A stop SELL the broker took and left working, as order 5."""
        b = Broker(**kw)
        t = self.trader(b, shares=shares)
        self.assertEqual(self.stop(t, 0), [])
        self.assertEqual(t.pending_orders["7203.T"]["order_id"], "5")
        return b, t


# --------------------------------------------------------------------------- SELL

class SellThatEndedUnseenTests(_Case):
    def test_a_sell_that_filled_unseen_is_booked_from_the_executions(self):
        b, t = self.working_sell()
        b.executions = [fill(price=890.0)]                   # filled; its status: not found
        b.positions = {}
        trades = self.tick(t, 1)
        self.assertEqual([(x["action"], x["shares"], x["price"], x["reason"]) for x in trades],
                         [("SELL", 100, 890.0, "stop_loss")])
        self.assertEqual((t.positions, t.pending_orders, t._resend), ({}, {}, {}))
        self.assertEqual(len(b.placed), 1)                   # one order, ever
        self.assertEqual(self.subjects(), [])                # a fill like any other
        self.assertIn("Live SELL order 5 for 7203.T: status unavailable (503 :: Service "
                      'Unavailable :: {"error":"Order 5 is not found"}); 100/100 filled '
                      "according to the broker's executions", self.out.getvalue())

    def test_it_used_to_stay_working_and_end_as_status_unknown(self):
        b = ListOnlyBroker()
        t = self.trader(b)
        self.stop(t, 0)
        b.positions = {}                                     # sold at the broker
        for minute in (1, 2, 30, 90):
            self.assertEqual(self.tick(t, minute), [])
        self.assertIn("7203.T", t.pending_orders)
        self.assertEqual(self.tick(t, 0, "2026-12-11"), [])
        self.assertEqual(self.tick(t, 1, "2026-12-11"), [])  # the second list without it
        self.assertIn("7203.T", t.positions)                 # sold, and still in the ledger
        self.assertIn(GONE, self.subjects())

    def test_cash_is_that_of_a_sale_at_the_fill_price(self):
        b, t = self.working_sell(executions=[fill(price=890.0)])
        cash = t.cash
        self.tick(t, 1)
        self.assertAlmostEqual(t.cash - cash, 100 * 890.0 - 88)

    def test_a_status_that_reads_needs_no_executions(self):
        b, t = self.working_sell(executions=[fill()])
        b.status["5"] = {"status": "Submitted", "filled_shares": 0}
        for minute in (1, 2, 3):
            self.assertEqual(self.tick(t, minute), [])
        self.assertEqual(b.execution_reads, 0)
        self.assertIn("7203.T", t.pending_orders)

    def test_a_status_reply_that_says_nothing_is_one_that_cannot_be_read(self):
        b, t = self.working_sell(executions=[fill()])
        b.status["5"] = {}
        b.positions = {}
        self.assertEqual([x["action"] for x in self.tick(t, 1)], ["SELL"])

    def test_the_order_id_tells_its_rows(self):
        b, t = self.working_sell(executions=[
            fill(100, 880.0, order_id="6", coid="kt-9", eid="a"),    # another order
            fill(100, 890.0, order_id="5", coid="", eid="b"),        # ours, by its id
        ])
        b.positions = {}
        self.assertEqual([(x["shares"], x["price"]) for x in self.tick(t, 1)], [(100, 890.0)])

    def test_without_a_row_under_its_order_id_the_client_order_id_tells_them(self):
        # The id the reply gave and the id on the execution rows may not be
        # the same number; the client order id is the one seen on the rows.
        b, t = self.working_sell(executions=[fill(order_id="77777", coid=COID)])
        b.positions = {}
        self.assertEqual(t.pending_orders["7203.T"]["coid"], COID)
        self.assertEqual([(x["shares"], x["price"]) for x in self.tick(t, 1)], [(100, 890.0)])
        self.assertEqual(t.pending_orders, {})

    def test_rows_under_its_order_id_are_not_mixed_with_others_under_its_client_id(self):
        # A replacement sent under the client order id of a first order
        # shares that id with it; the order id does not.
        b, t = self.working_sell(executions=[
            fill(100, 890.0, order_id="5", eid="a"),
            fill(100, 700.0, order_id="4", coid=COID, eid="b")])
        b.positions = {}
        trades = self.tick(t, 1)
        self.assertEqual([(x["shares"], x["price"]) for x in trades], [(100, 890.0)])
        self.assertEqual(self.subjects(), [])                # nothing exceeds anything

    def test_an_order_that_has_no_client_order_id_is_told_by_its_order_id(self):
        b = Broker(place={k: v for k, v in WORKING.items() if k != "coid"},
                   executions=[fill(coid="kt-other")])
        t = self.trader(b)
        self.stop(t, 0)
        b.positions = {}
        self.assertEqual([x["shares"] for x in self.tick(t, 1)], [100])
        self.assertEqual(t.pending_orders, {})

    def test_an_order_without_either_id_on_the_rows_is_not_found(self):
        b = Broker(place={k: v for k, v in WORKING.items() if k != "coid"},
                   executions=[fill(order_id="77777", coid=COID)])
        t = self.trader(b)
        self.stop(t, 0)
        self.assertNotIn("coid", t.pending_orders["7203.T"])
        self.assertEqual(self.tick(t, 1), [])
        self.assertIn("7203.T", t.pending_orders)

    def test_rows_of_the_other_side_or_without_shares_are_not_taken(self):
        b, t = self.working_sell(executions=[fill(side="BUY", eid="a"), fill(0, eid="b"),
                                             fill(-100, eid="c")])
        self.assertEqual(self.tick(t, 1), [])
        self.assertIn("7203.T", t.pending_orders)
        self.assertIn("an execution under its order id is a BUY; not taken for it",
                      self.out.getvalue())

    def test_a_row_given_twice_counts_once(self):
        b, t = self.working_sell(shares=300, executions=[fill(100, eid="a"), fill(100, eid="a"),
                                                         fill(100, eid=""), fill(100, eid="")])
        trades = t.poll_pending_orders(at(1))
        self.assertEqual([x["shares"] for x in trades], [200])
        self.assertEqual(t.pending_orders["7203.T"]["filled"], 200)

    def test_more_than_the_order_is_never_booked(self):
        b, t = self.working_sell(executions=[fill(100, 880.0, eid="a"), fill(100, 900.0, eid="b")])
        b.positions = {}
        trades = self.tick(t, 1)
        self.assertEqual([(x["shares"], x["price"]) for x in trades], [(100, 890.0)])
        self.assertEqual(self.subjects(),
                         ["[kabu-trader] Live SELL executions exceed the order: 7203.T"])
        self.assertIn("show 200 share(s) for Live SELL order 5 for 7203.T; the order was for "
                      "100. Booking 100. Compare the position at the broker with the ledger.",
                      self.bodies()[0])

    def test_a_row_without_a_price_goes_by_the_signal_price(self):
        b, t = self.working_sell(shares=300, executions=[fill(100, 890.0, eid="a"),
                                                         fill(200, 0, eid="b")])
        b.positions = {}
        trades = self.tick(t, 1)
        self.assertAlmostEqual(trades[0]["price"], (100 * 890.0 + 200 * 900.0) / 300)
        self.assertIn("booked at the signal price where they gave none", self.out.getvalue())

    def test_executions_that_cannot_be_read_leave_it_as_it_was(self):
        for executions in (RuntimeError("503"), None, "x", [3, None, {}], mock.Mock()):
            with self.subTest(executions=executions):
                b, t = self.working_sell()
                b.executions = executions
                b.get_executions = lambda b=b: (_ for _ in ()).throw(b.executions) if isinstance(
                    b.executions, Exception) else b.executions
                self.assertEqual(self.tick(t, 1), [])
                self.assertEqual(t.pending_orders["7203.T"]["filled"], 0)
                self.assertIn("status unavailable", self.out.getvalue())
                self.assertEqual(self.subjects(), [])

    def test_an_adapter_without_executions_is_followed_as_before(self):
        b = ListOnlyBroker()
        t = self.trader(b)
        self.stop(t, 0)
        self.assertEqual(self.tick(t, 1), [])
        self.assertIn("Live SELL order 5 for 7203.T: status unavailable", self.out.getvalue())
        self.assertNotIn("executions", self.out.getvalue())

    def test_the_executions_are_read_at_most_every_30_s_for_an_order(self):
        b, t = self.working_sell()                           # sent at 10:00:00

        def look(second):
            t.poll_pending_orders(f"2026-12-10 10:{second // 60:02d}:{second % 60:02d}")
            return b.execution_reads

        self.assertEqual(look(10), 1)
        self.assertEqual(look(12), 1)                        # a full cycle polls twice
        self.assertEqual(look(39), 1)
        self.assertEqual(look(40), 2)
        self.assertEqual(look(69), 2)
        self.assertEqual(look(70), 3)
        self.assertNotIn("executions_at", t.pending_orders["7203.T"])

    def test_the_found_fill_is_on_disk(self):
        b, t = self.working_sell(executions=[fill()])
        b.positions = {}
        self.tick(t, 1)
        again = PaperTrader(CFG, state_dir=self.dir, live_broker=b, notify=self.notify)
        self.assertEqual((again.positions, again.pending_orders), ({}, {}))
        self.assertEqual(again.trade_log[-1]["action"], "SELL")


class PartFilledUnseenTests(_Case):
    """Only fills are taken from the executions. An order that is not filled
    in full stays tracked, and nothing is sent because of what they show."""

    def test_the_part_is_booked_and_the_order_stays_tracked(self):
        b, t = self.working_sell(shares=300, executions=[fill(100, 890.0)])
        b.positions = {"7203.T": 200}
        trades = self.tick(t, 1)
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 100, 890.0)])
        self.assertEqual(t.positions["7203.T"].shares, 200)
        order = t.pending_orders["7203.T"]
        self.assertEqual((order["order_id"], order["filled"]), ("5", 100))
        for minute in (2, 3, 4, 30):                         # the same rows: nothing more
            self.assertEqual(self.tick(t, minute), [])
        self.assertEqual(len(b.placed), 1)                   # and no second SELL
        self.assertEqual(t._resend, {})
        self.assertEqual(self.out.getvalue().count("according to the broker's executions"), 1)
        self.assertIn("100/300 filled according to the broker's executions",
                      self.out.getvalue())

    def test_a_part_that_grows_is_booked_as_it_grows(self):
        b, t = self.working_sell(shares=300, executions=[fill(100, 890.0, eid="a")])
        t.poll_pending_orders(at(1))
        b.executions.append(fill(200, 880.0, eid="b"))
        b.positions = {}
        trades = t.poll_pending_orders(at(2))
        self.assertEqual([(x["shares"], x["price"]) for x in trades], [(200, 880.0)])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))

    def test_a_status_that_reads_again_goes_on_from_what_is_booked(self):
        b, t = self.working_sell(shares=300, executions=[fill(100, 890.0)])
        t.poll_pending_orders(at(1))
        b.status["5"] = {"status": "Filled", "filled_shares": 300, "avg_fill_price": 886.0}
        b.positions = {}
        trades = t.poll_pending_orders(at(2))
        self.assertEqual([x["shares"] for x in trades], [200])
        self.assertAlmostEqual(trades[0]["price"], (300 * 886.0 - 100 * 890.0) / 200)
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))

    def test_a_fill_booked_by_status_is_not_booked_again_from_the_executions(self):
        b = Broker(place=dict(WORKING, filled_shares=100, avg_fill_price=890.0),
                   executions=[fill(100, 890.0)])
        t = self.trader(b, shares=300)
        trades = self.stop(t, 0)                             # 100 of 300 at once
        self.assertEqual([x["shares"] for x in trades], [100])
        self.assertEqual(t.poll_pending_orders(at(1)), [])   # status gone; the same 100
        self.assertEqual(t.positions["7203.T"].shares, 200)


class ReplacementUnderAReusedIdTests(_Case):
    """A SELL that counted as not placed is sent again under the client
    order id of the first one. If the first one was there after all, its
    executions stand under that id too. They must not be taken for the
    replacement: it would count as filled while it is still working, and
    the next stop would put a second SELL beside it."""

    B7 = {"order_id": "7", "status": "Submitted", "filled_shares": 0, "avg_fill_price": 0.0,
          "coid": COID}

    def replaced(self, second):
        """SELL A for 200: reply lost, it sold 100 unseen and its rest
        ended; nothing showed at the looks, so it was given up. `second` is
        the broker's reply to the replacement B for the 100 still held."""
        b = Broker(place=[OrderOutcomeUnknown("TimeoutError", coid=COID), second])
        t = self.trader(b, shares=200)
        self.stop(t, 0)
        b.positions = {"7203.T": 100}
        self.tick(t, 1)
        self.tick(t, 2)                                      # given up; B goes out
        self.assertEqual([(o["shares"], o.get("coid")) for o in b.placed],
                         [(200, None), (100, COID)])
        return b, t

    def test_the_first_orders_rows_are_not_taken_for_a_replacement_still_working(self):
        b, t = self.replaced(dict(self.B7))
        order = t.pending_orders["7203.T"]
        self.assertEqual((order["order_id"], order["coid"], order["coid_shared"]),
                         ("7", COID, True))
        b.executions = [fill(100, 890.0, order_id="5")]      # the first order's, seen now
        for minute in (3, 4, 5, 30):                         # B's status: not found
            self.assertEqual(self.tick(t, minute), [])
        self.assertEqual(t.pending_orders["7203.T"]["filled"], 0)
        self.assertEqual(len(b.placed), 2)                   # no third SELL beside B

    def test_its_own_rows_are_booked(self):
        b, t = self.replaced(dict(self.B7))
        b.executions = [fill(100, 890.0, order_id="5", eid="a"),
                        fill(100, 880.0, order_id="7", eid="b")]
        b.positions = {}
        trades = self.tick(t, 3)
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 100, 880.0)])
        self.assertEqual(t.pending_orders, {})
        self.assertEqual(self.subjects().count(
            "[kabu-trader] Live SELL executions exceed the order: 7203.T"), 0)

    def test_rows_without_an_order_id_are_not_taken_for_it_either(self):
        b, t = self.replaced(dict(self.B7))
        b.executions = [fill(100, 890.0, order_id="")]       # whose, nobody can say
        self.assertEqual(self.tick(t, 3), [])
        self.assertEqual(t.pending_orders["7203.T"]["filled"], 0)

    def test_a_replacement_found_in_the_list_keeps_the_mark(self):
        b, t = self.replaced(OrderOutcomeUnknown("TimeoutError", coid=COID))
        order = t.pending_orders["7203.T"]
        self.assertEqual((order["order_id"], order["coid_shared"]), ("", True))
        b.orders = [{"order_id": "7", "coid": COID, "ticker": "7203.T", "side": "SELL",
                     "status": "Submitted", "shares": 100}]
        t.poll_pending_orders(at(3))
        self.assertEqual(t.pending_orders["7203.T"]["order_id"], "7")
        b.orders = []                                        # a new session
        b.executions = [fill(100, 890.0, order_id="5")]
        for minute in (4, 5, 6):
            self.assertEqual(self.tick(t, minute), [])
        self.assertEqual(len(b.placed), 2)

    def test_a_replacement_that_got_no_answer_is_not_told_by_the_shared_id(self):
        # It may be working. The first order's rows, taken for it, would end
        # it as filled, and the next stop would put a SELL beside it. That
        # holds with the order list readable (it should show a working
        # order, but that is IBKR's word only) and with it unreadable.
        for orders in ([], RuntimeError("503")):
            with self.subTest(orders=orders):
                b, t = self.replaced(OrderOutcomeUnknown("TimeoutError", coid=COID))
                b.orders = orders
                b.executions = [fill(100, 890.0, order_id="5")]      # the first order's
                for minute in (3, 4):
                    self.assertEqual(t.poll_pending_orders(at(minute)), [])
                self.assertEqual(t.positions["7203.T"].shares, 200)
                self.assertNotIn("[kabu-trader] Live SELL order found among the executions: "
                                 "7203.T", self.subjects())

    def test_that_replacement_ends_with_the_alert_to_look_at_the_position(self):
        # The price of the rule above, if the replacement had filled unseen:
        # nothing is booked, it is given up after its looks, and the next
        # SELL finds nothing to sell. Nothing is sold twice.
        b, t = self.replaced(OrderOutcomeUnknown("TimeoutError", coid=COID))
        b.executions = [fill(100, 890.0, order_id="5", eid="a"),
                        fill(100, 880.0, order_id="7", eid="b")]
        b.positions = {}
        for minute in (3, 4, 5):
            self.assertEqual(self.tick(t, minute), [])
        self.assertEqual(len(b.placed), 2)
        self.assertEqual(t.positions["7203.T"].shares, 200)
        self.assertIn("[kabu-trader] Live SELL blocked, not held at broker: 7203.T",
                      self.subjects())

    def test_a_replacement_the_broker_refused_as_a_twin_stands_for_the_first_order(self):
        # "Refused as a twin" says that the id is taken. It has been used
        # for the first order only, so that is the order at the broker, and
        # it is tracked again as itself: for its own 200 shares, not the
        # 100 the replacement was sized for. Its fill of 100 is then a part
        # and not the whole: it is booked, the tracking goes on, and no
        # stop sells beside a rest that may still be working.
        b, t = self.replaced(OrderOutcomeUnknown("known id", coid=COID, exists=True))
        order = t.pending_orders["7203.T"]
        self.assertEqual((order["order_id"], order["shares"], order["exists"]),
                         ("", 200, True))
        self.assertNotIn("coid_shared", order)
        b.executions = [fill(100, 890.0, order_id="5")]
        trades = self.tick(t, 3)
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 100, 890.0)])
        for minute in (4, 5, 30):
            self.assertEqual(self.tick(t, minute), [])
        self.assertEqual(t.positions["7203.T"].shares, 100)  # what the broker holds
        self.assertEqual(t.pending_orders["7203.T"]["filled"], 100)
        self.assertEqual(len(b.placed), 2)                   # no SELL beside its rest

    def test_a_twin_of_one_of_two_orders_is_still_not_told_by_the_shared_id(self):
        # Two requests went out under the id before the refusal (the first
        # order, and a replacement that got no answer): the refusal does
        # not say which of them is at the broker. Tracked as before, with
        # the size it was sent for, and not told by the shared id.
        b = Broker(place=[OrderOutcomeUnknown("TimeoutError", coid=COID),
                          OrderOutcomeUnknown("TimeoutError", coid=COID),
                          OrderOutcomeUnknown("known id", coid=COID, exists=True)])
        t = self.trader(b, shares=200)
        self.stop(t, 0)
        b.positions = {"7203.T": 100}
        for minute in (1, 2, 3, 4):
            self.tick(t, minute)
        order = t.pending_orders["7203.T"]
        self.assertEqual((order["shares"], order["coid_shared"], order["exists"]),
                         (100, True, True))
        b.executions = [fill(100, 890.0, order_id="5")]
        for minute in (5, 6, 30):
            self.assertEqual(self.tick(t, minute), [])
        self.assertEqual(t.positions["7203.T"].shares, 200)
        self.assertIn("7203.T", t.pending_orders)            # kept, as before #74
        self.assertEqual(len(b.placed), 3)                   # and no SELL beside it
        # With the row the refusal leaves on the list as well: the fill
        # under the id says an order under it filled, so it is kept.
        b.orders = [{"order_id": "L1", "coid": COID, "ticker": "7203.T", "side": "SELL",
                     "status": "Inactive", "shares": 100}]
        for minute in (31, 32, 33, 60):
            self.assertEqual(self.tick(t, minute), [])
        self.assertIn("7203.T", t.pending_orders)
        self.assertEqual(len(b.placed), 3)
        self.assertIn("[kabu-trader] Live SELL has fills that cannot be booked: 7203.T",
                      self.subjects())

    def test_two_replacements_under_one_id_do_not_end_in_a_fourth_order(self):
        # The chain from the review. A: lost, sold 100, its rest ended. B
        # under the same id: arrives and works, no answer, and the list
        # does not show it. B counts as not placed. C under the same id is
        # refused as a twin of B. The first order's fill shows only now.
        b = Broker(place=[OrderOutcomeUnknown("TimeoutError", coid=COID),
                          OrderOutcomeUnknown("TimeoutError", coid=COID),
                          OrderOutcomeUnknown("known id", coid=COID, exists=True)])
        t = self.trader(b, shares=200)
        self.stop(t, 0)
        b.positions = {"7203.T": 100}
        for minute in (1, 2, 3, 4):                          # A given up, B sent, B given up, C sent
            self.tick(t, minute)
        self.assertEqual([(o["shares"], o.get("coid")) for o in b.placed],
                         [(200, None), (100, COID), (100, COID)])
        self.assertIs(t.pending_orders["7203.T"].get("exists"), True)
        b.executions = [fill(100, 890.0, order_id="5")]
        for minute in (5, 6, 7, 30):
            self.assertEqual(self.tick(t, minute), [])
        self.assertEqual(len(b.placed), 3)                   # no SELL beside B
        self.assertIn("7203.T", t.pending_orders)

    def test_an_ordinary_order_is_not_marked(self):
        b, t = self.working_sell()
        self.assertNotIn("coid_shared", t.pending_orders["7203.T"])


class RowsWithoutAnOrderIdTests(_Case):
    def test_they_count_with_the_rows_under_the_order_id(self):
        b, t = self.working_sell(shares=300, executions=[
            fill(100, 890.0, order_id="5", eid="a"), fill(100, 880.0, order_id="", eid="b"),
            fill(100, 870.0, order_id="6", eid="c")])            # another order of ours
        trades = t.poll_pending_orders(at(1))
        self.assertEqual([x["shares"] for x in trades], [200])
        self.assertAlmostEqual(trades[0]["price"], 885.0)

    def test_an_order_accepted_without_an_id_is_told_by_its_client_order_id(self):
        b = Broker(place={"order_id": "", "status": "Submitted", "filled_shares": 0,
                          "avg_fill_price": 0.0, "coid": COID},
                   executions=[fill(100, 890.0, order_id="9")])
        t = self.trader(b)
        self.stop(t, 0)
        order = t.pending_orders["7203.T"]
        self.assertEqual((order["order_id"], order["coid"], "unconfirmed" in order),
                         ("", COID, False))
        b.positions = {}
        trades = self.tick(t, 1)
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 100, 890.0)])
        self.assertEqual(t.pending_orders, {})


# ---------------------------------------------------------------------------- BUY

class BuyThatFilledUnseenTests(_Case):
    def working_buy(self, **kw):
        b = Broker(positions={}, place=dict(WORKING, coid="kt-2-200"), **kw)
        t = self.trader(b, held=False)
        self.assertIsNone(t.process_signal("6758.T", "Sony", "BUY", 5, 1000.0, ["r"], at(0),
                                           current_prices={"6758.T": 1000.0}))
        self.assertEqual(t.pending_orders["6758.T"]["order_id"], "5")
        return b, t

    def test_it_becomes_a_position_with_its_stop(self):
        b, t = self.working_buy()
        b.executions = [fill(100, 1004.0, side="BUY", coid="kt-2-200")]
        b.positions = {"6758.T": 100}
        trades = t.poll_pending_orders(at(1))
        self.assertEqual([(x["action"], x["ticker"], x["shares"], x["price"]) for x in trades],
                         [("BUY", "6758.T", 100, 1004.0)])
        pos = t.positions["6758.T"]
        self.assertEqual((pos.shares, pos.entry_price, pos.name), (100, 1004.0, "Sony"))
        self.assertEqual(t.pending_orders, {})
        b.place = {"order_id": "6", "status": "Filled", "filled_shares": 100,
                   "avg_fill_price": 940.0}
        sold = t.check_stop_loss_take_profit({"6758.T": 940.0}, at(5))
        self.assertEqual([(x["action"], x["reason"]) for x in sold], [("SELL", "stop_loss")])

    def test_more_than_the_order_is_never_bought(self):
        # Nothing in the ledger caps a BUY the way a position caps a SELL.
        b, t = self.working_buy(executions=[
            fill(100, 1004.0, side="BUY", coid="kt-2-200", eid="a"),
            fill(100, 1006.0, side="BUY", coid="kt-2-200", eid="b")])
        trades = t.poll_pending_orders(at(1))
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("BUY", 100, 1005.0)])
        self.assertEqual((t.positions["6758.T"].shares, t.pending_orders), (100, {}))
        self.assertEqual(self.subjects(),
                         ["[kabu-trader] Live BUY executions exceed the order: 6758.T"])

    def test_it_used_to_be_shares_without_a_stop(self):
        b = ListOnlyBroker(positions={}, place=dict(WORKING, coid="kt-2-200"))
        t = self.trader(b, held=False)
        t.process_signal("6758.T", "Sony", "BUY", 5, 1000.0, ["r"], at(0),
                         current_prices={"6758.T": 1000.0})
        b.positions = {"6758.T": 100}
        for minute in (1, 2, 60):
            self.assertEqual(t.poll_pending_orders(at(minute)), [])
        # The next day: two lists without it, half a minute apart (issue #84).
        self.assertEqual(t.poll_pending_orders(at(0, "2026-12-11")), [])
        self.assertIn("6758.T", t.pending_orders)
        self.assertEqual(t.poll_pending_orders(at(1, "2026-12-11")), [])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))
        self.assertIn("[kabu-trader] Live BUY order status unknown: 6758.T", self.subjects())


# ---------------------------------------------------------------- the next day

class GivenUpTheNextDayTests(_Case):
    """An order from an earlier day is given up when the order list does not
    show it, and the list of a later session never does. What the
    executions show of it is booked first."""

    def test_a_fill_found_then_needs_no_alert(self):
        b, t = self.working_sell()
        b.executions = RuntimeError("503")                   # nothing to be read that day
        for minute in (1, 2):
            self.assertEqual(self.tick(t, minute), [])
        b.executions = [fill(price=885.0)]
        b.positions = {}
        trades = self.tick(t, 0, "2026-12-11")
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 100, 885.0)])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))
        self.assertNotIn(GONE, self.subjects())

    def test_the_whole_order_found_at_the_last_moment_needs_no_alert_either(self):
        b, t = self.working_sell(executions=[fill(price=885.0)])
        b.positions = {}
        t._executions_at["7203.T"] = at(0, "2026-12-11")     # read a moment ago
        self.assertEqual(t.poll_pending_orders(at(0, "2026-12-11")), [])     # the first list
        t._executions_at["7203.T"] = at(1, "2026-12-11")     # and again
        trades = t.poll_pending_orders(at(1, "2026-12-11"))  # the second: given up
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 100, 885.0)])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))
        self.assertEqual(self.subjects(), [])

    def test_a_part_found_is_booked_and_the_alert_says_how_much(self):
        b, t = self.working_sell(shares=300)
        b.place = {"order_id": "6", "status": "Filled", "filled_shares": 200,
                   "avg_fill_price": 880.0}
        b.executions = [fill(100, 885.0)]
        b.positions = {"7203.T": 200}
        t._executions_at["7203.T"] = at(0, "2026-12-11")     # read a moment ago
        self.assertEqual(t.poll_pending_orders(at(0, "2026-12-11")), [])     # the first list
        self.assertEqual(self.subjects(), [])
        t._executions_at["7203.T"] = at(1, "2026-12-11")     # and again
        trades = t.poll_pending_orders(at(1, "2026-12-11"))  # the second: given up
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual(t.pending_orders, {})
        self.assertEqual(self.subjects(), [GONE])
        self.assertIn("is no longer in the broker's order list and its last status was "
                      "unavailable; 100/300 shares booked.", self.bodies()[0])

    def test_nothing_found_ends_as_before(self):
        b, t = self.working_sell()
        self.assertEqual(t.poll_pending_orders(at(0, "2026-12-11")), [])
        self.assertIn("7203.T", t.pending_orders)            # one list is not enough (#84)
        self.assertEqual(self.subjects(), [])
        self.assertEqual(t.poll_pending_orders(at(1, "2026-12-11")), [])
        self.assertEqual(t.pending_orders, {})
        self.assertEqual(self.subjects(), [GONE])
        self.assertIn("0/100 shares booked. No longer tracked; ledger left as is",
                      self.bodies()[0])

    def test_an_order_list_that_keeps_failing_gives_it_up_with_its_fill_booked(self):
        b, t = self.working_sell()
        b.orders = RuntimeError("503")
        b.executions = RuntimeError("503")
        day = "2026-12-11"
        for minute in (0, 1):
            self.assertEqual(t.poll_pending_orders(at(minute, day)), [])
        b.executions = [fill(price=885.0)]
        t._executions_at["7203.T"] = at(2, day)              # read a moment ago
        trades = t.poll_pending_orders(at(2, day))           # the third failed check
        self.assertEqual([(x["action"], x["price"]) for x in trades], [("SELL", 885.0)])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))
        self.assertEqual(self.subjects(), [])

    def test_an_order_whose_reply_was_lost_gets_the_same_last_look(self):
        b = Broker()
        b.place_order = mock.Mock(side_effect=OrderOutcomeUnknown("TimeoutError", coid=COID))
        t = self.trader(b)
        self.stop(t, 0)
        b.orders = RuntimeError("503")                       # never looked for that day
        b.executions = [fill(order_id="9")]
        b.positions = {}
        t._executions_at["7203.T"] = at(0, "2026-12-11")
        trades = t.poll_pending_orders(at(0, "2026-12-11"))
        self.assertEqual(trades, [])                         # check 1 of 3: still tracked
        t._executions_at["7203.T"] = at(1, "2026-12-11")
        t.poll_pending_orders(at(1, "2026-12-11"))
        t._executions_at["7203.T"] = at(2, "2026-12-11")
        trades = t.poll_pending_orders(at(2, "2026-12-11"))
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))


# ----------------------------------------------------------------- what is kept

class ClientOrderIdKeptTests(_Case):
    def test_a_tracked_order_keeps_the_client_order_id_of_the_reply(self):
        b, t = self.working_sell()
        self.assertEqual(t.pending_orders["7203.T"]["coid"], COID)
        again = PaperTrader(CFG, state_dir=self.dir, live_broker=b, notify=self.notify)
        self.assertEqual(again.pending_orders["7203.T"]["coid"], COID)

    def test_a_reply_without_one_leaves_the_order_as_it_was(self):
        b = Broker(place={k: v for k, v in WORKING.items() if k != "coid"})
        t = self.trader(b)
        self.stop(t, 0)
        self.assertEqual(sorted(t.pending_orders["7203.T"]), [
            "filled", "filled_value", "order_id", "reason", "shares", "side", "signal_price",
            "submitted_at"])


class _Result:
    def __init__(self, data):
        self.data = data


class AdapterReplyTests(unittest.TestCase):
    def setUp(self):
        for p in (mock.patch.dict(sys.modules, {"ibind": mock.MagicMock()}),
                  mock.patch.object(ibkr_webapi.time, "sleep"),
                  mock.patch.object(ibkr_webapi.time, "time", return_value=1700000000.9)):
            p.start()
            self.addCleanup(p.stop)
        self.b = ibkr_webapi.IBKRWebAPIBroker(account_id="U0", paper=False)
        self.client = mock.MagicMock()
        self.client.place_order.return_value = _Result(
            [{"order_id": "1", "order_status": "Submitted"}])
        self.client.order_status.return_value = _Result(
            {"order_status": "Submitted", "cum_fill": "0.0"})
        self.b._client = self.client
        self.b._ensure_brokerage_session = lambda c=None: None
        self.b._conid_cache["7203.T"] = 123

    def test_the_reply_says_under_which_client_order_id_the_order_went(self):
        self.assertEqual(self.b.place_order("7203.T", "SELL", 100)["coid"], "kt-123-1700000000")

    def test_a_replacement_says_the_id_it_was_given(self):
        self.assertEqual(self.b.place_order("7203.T", "SELL", 100, coid="kt-123-5")["coid"],
                         "kt-123-5")


if __name__ == "__main__":
    unittest.main()
