"""An order whose reply was lost is looked for among the executions as well.

The broker's order list shows an order that has ended only to the brokerage
session that placed it. Seen on the live account, 2026-12-18: a session
opened after an order had filled listed no order at all (five reads, the
documented reset included), while the executions showed the fill with the
client order id the order was sent under. The first read of the executions
in that session came back empty, the second, two seconds later, had the row.

So an order whose reply was lost and that filled at once was never found
when the session had been started again in between, which is likely when a
reply is lost:

- a SELL counted as "not placed" after two looks; the replacement was not
  sent (the uncached position read showed nothing to sell) and an alert
  asked to remove the position from the ledger by hand;
- a BUY got "probably was not placed", stayed tracked until the end of the
  day and was dropped: shares at the broker, none in the ledger, no stop
  until the next morning's reconcile.

Now, before a look counts as "not there", the executions are read and a
fill under the order's client order id is booked.

No network: the broker is a fake, and the adapter tests use a fake ibind.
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

COID = "kt-1-100"
FILLED = {"order_id": "2", "status": "Filled", "filled_shares": 100, "avg_fill_price": 900.0}
FOUND = "[kabu-trader] Live SELL order found among the executions: 7203.T"


def lost(coid=COID, exists=False):
    return OrderOutcomeUnknown("TimeoutError: Reached max retries (3) for POST orders",
                               coid=coid, exists=exists)


def at(minute, day="2026-12-10"):
    h, m = divmod(10 * 60 + minute, 60)
    return f"{day} {h:02d}:{m:02d}:00"


def fill(shares=100, price=890.0, side="SELL", coid=COID, order_id="9", eid="e1"):
    """One row of the adapter's get_executions."""
    return {"execution_id": eid, "order_id": order_id, "coid": coid, "side": side,
            "shares": shares, "price": price, "time": "20261210-01:00:30"}


class Broker:
    """place: reply dict, Exception, or a list of those consumed one per
    order (the last one repeats). orders: rows of the order list, or an
    Exception. executions: rows of get_executions, or an Exception.
    status: order id -> status reply."""

    readonly = False

    def __init__(self, positions=None, place=None, orders=None, executions=None):
        self.positions = {"7203.T": 100} if positions is None else positions
        self.place = place if place is not None else dict(FILLED)
        self.orders = [] if orders is None else orders
        self.executions = [] if executions is None else executions
        self.placed = []
        self.status = {}
        self.list_reads = 0
        self.execution_reads = []       # the arguments of each read
        self.status_reads = []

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
        self.status_reads.append(str(order_id))
        reply = self.status.get(str(order_id), {})
        if isinstance(reply, Exception):
            raise reply
        return dict(reply)

    def get_orders(self):
        self.list_reads += 1
        if isinstance(self.orders, Exception):
            raise self.orders
        return [dict(o) for o in self.orders]

    def get_executions(self, *args, **kw):
        self.execution_reads.append((args, kw))
        if isinstance(self.executions, Exception):
            raise self.executions
        if not isinstance(self.executions, list):
            return self.executions
        return [dict(r) if isinstance(r, dict) else r for r in self.executions]

    def get_account_summary(self):
        return {"AvailableFunds": 10_000_000}


class ListOnlyBroker(Broker):
    """A broker adapter without executions (the TWS adapter, older fakes)."""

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
        for old in self.dir.iterdir():           # a ledger of its own each time
            old.unlink()
        self.notify = mock.MagicMock(return_value=True)
        t = PaperTrader({**CFG, **cfg}, state_dir=self.dir, live_broker=broker,
                        notify=self.notify)
        if held:
            t.positions["7203.T"] = Position("7203.T", "Toyota", 1000.0, shares,
                                             "2026-12-08 10:00:00", 5, [])
            broker.positions = {"7203.T": shares}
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

class LostSellInTheExecutionsTests(_Case):
    def lost_sell(self, **kw):
        b = Broker(place=[lost(), FILLED], **kw)
        t = self.trader(b)
        self.assertEqual(self.stop(t, 0), [])                # sent, no answer
        return b, t

    def test_a_sell_that_filled_unseen_is_booked_from_the_executions(self):
        b, t = self.lost_sell()
        b.executions = [fill(price=890.0)]
        b.positions = {}                                     # the broker sold them
        trades = self.tick(t, 1)
        self.assertEqual([(x["action"], x["shares"], x["price"], x["reason"]) for x in trades],
                         [("SELL", 100, 890.0, "stop_loss")])
        self.assertEqual((t.positions, t.pending_orders, t._resend), ({}, {}, {}))
        self.assertEqual(len(b.placed), 1)                   # one order, ever
        self.assertEqual(b.status_reads, [])                 # its status would read "not found"
        self.assertEqual(self.subjects(), [
            "[kabu-trader] Live SELL not confirmed: 7203.T", FOUND])
        body = self.alerts()[1][1]
        self.assertIn("The SELL for 7203.T whose reply was lost has filled: the broker's "
                      "executions show 100 of 100 share(s) under its client order id "
                      "(order 9). Booked at the fill price.", body)
        self.assertNotIn("The rest", body)

    def test_it_used_to_end_in_an_alert_to_fix_the_ledger_by_hand(self):
        # The same day without the executions: the first order filled, the
        # list does not show it, and the position stays in the ledger.
        b = ListOnlyBroker(place=[lost(), FILLED])
        t = self.trader(b)
        self.stop(t, 0)
        b.positions = {}
        for minute in (1, 2, 3):
            self.assertEqual(self.tick(t, minute), [])
        self.assertIn("7203.T", t.positions)
        self.assertEqual(self.subjects()[-1],
                         "[kabu-trader] Live SELL blocked, not held at broker: 7203.T")

    def test_cash_and_the_trade_log_are_those_of_a_sale_at_the_fill_price(self):
        b, t = self.lost_sell(executions=[fill(price=890.0)])
        cash = t.cash
        self.tick(t, 1)
        self.assertAlmostEqual(t.cash - cash, 100 * 890.0 - 88)     # minimum commission
        last = t.trade_log[-1]
        self.assertEqual((last["action"], last["ticker"], last["shares"], last["price"]),
                         ("SELL", "7203.T", 100, 890.0))

    def test_the_executions_are_read_only_when_a_look_would_count(self):
        b, t = self.lost_sell()                              # sent at 10:00:00

        def look(second):
            t.poll_pending_orders(f"2026-12-10 10:{second // 60:02d}:{second % 60:02d}")
            return len(b.execution_reads)

        self.assertEqual(look(5), 0)                         # too soon after sending
        self.assertEqual(look(29), 0)
        self.assertEqual(look(30), 1)                        # a look that counts
        self.assertEqual(look(35), 1)                        # 5 s after it: not again
        self.assertEqual(look(59), 1)
        self.assertEqual(look(60), 2)
        self.assertEqual(b.execution_reads, [((), {}), ((), {})])   # the adapter's default span

    def test_an_order_the_list_shows_needs_no_look_at_the_executions(self):
        b, t = self.lost_sell(executions=[fill()])
        b.orders = [{"order_id": "9", "coid": COID, "ticker": "7203.T", "side": "SELL",
                     "status": "Submitted", "shares": 100}]
        b.status["9"] = {"status": "Submitted", "filled_shares": 0}     # and its status reads
        self.assertEqual(self.tick(t, 1), [])
        self.assertEqual(b.execution_reads, [])
        self.assertEqual(t.pending_orders["7203.T"]["order_id"], "9")
        self.assertEqual(self.subjects()[-1],
                         "[kabu-trader] Live SELL order found at the broker: 7203.T")

    def test_while_the_list_cannot_be_read_the_executions_still_show_it(self):
        b, t = self.lost_sell(executions=[fill()])
        b.orders = RuntimeError("503")
        b.positions = {}
        trades = self.tick(t, 1)
        self.assertEqual([(x["action"], x["price"]) for x in trades], [("SELL", 890.0)])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))
        self.assertEqual(len(b.placed), 1)

    def test_a_list_that_cannot_be_read_is_still_no_look_at_all(self):
        # Nothing is counted, whatever the executions say or fail to say.
        for executions in ([], [fill(coid="kt-1-99")], RuntimeError("503")):
            with self.subTest(executions=executions):
                b, t = self.lost_sell(executions=executions)
                b.orders = RuntimeError("503")
                for minute in (1, 2, 3, 20):
                    self.assertEqual(self.tick(t, minute), [])
                order = t.pending_orders["7203.T"]
                self.assertEqual(order.get("absent_checks"), 0)
                self.assertNotIn("looked_at", order)
                self.assertEqual(len(b.placed), 1)
                self.assertEqual(self.subjects()[-1],
                                 "[kabu-trader] Live SELL order cannot be looked for: 7203.T")

    def test_while_the_list_cannot_be_read_the_executions_are_read_every_30_s(self):
        b, t = self.lost_sell()                              # sent at 10:00:00
        b.orders = RuntimeError("503")

        def look(second):
            t.poll_pending_orders(f"2026-12-10 10:{second // 60:02d}:{second % 60:02d}")
            return len(b.execution_reads)

        self.assertEqual(look(2), 1)                         # at once: nothing is counted
        self.assertEqual(look(5), 1)                         # a full cycle polls twice
        self.assertEqual(look(31), 1)
        self.assertEqual(look(32), 2)
        self.assertEqual(look(61), 2)
        self.assertEqual(look(62), 3)
        self.assertNotIn("executions_at", t.pending_orders["7203.T"])    # not in the ledger file

    def test_a_part_found_while_the_list_cannot_be_read_is_booked(self):
        b = Broker(place=lost(), executions=[fill(100, 890.0)])
        t = self.trader(b, shares=300)
        self.stop(t, 0)
        b.orders = RuntimeError("503")
        trades = t.poll_pending_orders(at(1))
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        order = t.pending_orders["7203.T"]
        self.assertEqual((order["filled"], order.get("absent_checks")), (100, 0))
        # The order is still not found: the alert about the list comes all the same.
        t.poll_pending_orders(at(20))
        self.assertEqual(self.subjects()[-1],
                         "[kabu-trader] Live SELL order cannot be looked for: 7203.T")

    def test_not_in_the_executions_either_it_is_sent_again_as_before(self):
        b, t = self.lost_sell()
        self.assertEqual(self.tick(t, 1), [])
        self.assertEqual(t.pending_orders["7203.T"]["absent_checks"], 1)
        trades = self.tick(t, 2)                             # look 2: dropped, re-sent
        self.assertEqual([x["action"] for x in trades], ["SELL"])
        self.assertEqual(len(b.placed), 2)
        self.assertEqual(b.placed[1]["coid"], COID)
        self.assertEqual(len(b.execution_reads), 2)          # one per look that counted
        self.assertEqual(self.subjects()[:2], [
            "[kabu-trader] Live SELL not confirmed: 7203.T",
            "[kabu-trader] Live SELL was not placed, sending again: 7203.T"])
        self.assertNotIn(FOUND, self.subjects())
        # The alert says what the verdict rests on.
        self.assertIn("and under the same client order id. The executions do not show it "
                      "either\n", self.alerts()[1][1])

    def test_a_fill_that_shows_at_the_second_look_stops_the_second_order(self):
        b, t = self.lost_sell()
        self.assertEqual(self.tick(t, 1), [])                # look 1: nowhere yet
        b.executions = [fill()]
        b.positions = {}
        trades = self.tick(t, 2)
        self.assertEqual([(x["action"], x["price"]) for x in trades], [("SELL", 890.0)])
        self.assertEqual(len(b.placed), 1)
        self.assertEqual((t.positions, t.pending_orders, t._resend), ({}, {}, {}))

    def test_executions_that_cannot_be_read_change_nothing(self):
        b, t = self.lost_sell(executions=RuntimeError("the executions reply is not a list (dict)"))
        self.assertEqual(self.tick(t, 1), [])
        self.assertEqual(t.pending_orders["7203.T"]["absent_checks"], 1)
        self.assertIn("Live SELL 7203.T: executions unavailable (RuntimeError: the "
                      "executions reply is not a list (dict))", self.out.getvalue())
        self.tick(t, 2)
        self.assertEqual(len(b.placed), 2)                   # dropped and sent again
        self.assertEqual(self.subjects()[1],
                         "[kabu-trader] Live SELL was not placed, sending again: 7203.T")
        self.assertIn("and under the same client order id. The executions could not be read, "
                      "so this rests on the order list alone\n", self.alerts()[1][1])

    def test_a_reply_that_is_no_list_of_rows_changes_nothing(self):
        for junk in (None, {}, "", 7, ["x", 3, None], [{"coid": COID}],
                     [{"coid": COID, "shares": "many", "price": 1}], mock.Mock()):
            with self.subTest(junk=junk):
                b, t = self.lost_sell(executions=junk)
                self.assertEqual(self.tick(t, 1), [])
                self.assertEqual(t.pending_orders["7203.T"]["absent_checks"], 1)
                self.assertEqual(len(self.alerts()), 1)      # the first one only

    def test_a_broker_without_executions_is_looked_for_as_before(self):
        b = ListOnlyBroker(place=[lost(), FILLED])
        t = self.trader(b)
        self.stop(t, 0)
        self.assertEqual(self.tick(t, 1), [])
        self.assertEqual(t.pending_orders["7203.T"]["absent_checks"], 1)
        self.assertEqual([x["action"] for x in self.tick(t, 2)], ["SELL"])
        self.assertEqual(len(b.placed), 2)
        self.assertNotIn("executions", self.out.getvalue())
        self.assertIn("and under the same client order id\n", self.alerts()[1][1])  # as it was

    def test_without_a_client_order_id_the_executions_are_not_read(self):
        b = Broker(place=[lost(coid=""), FILLED], executions=[fill(coid="")])
        t = self.trader(b)
        self.stop(t, 0)
        self.assertEqual(self.tick(t, 1), [])
        self.assertEqual(b.execution_reads, [])
        self.assertEqual(t.pending_orders["7203.T"]["absent_checks"], 1)

    def test_rows_of_other_orders_are_not_taken_for_it(self):
        b, t = self.lost_sell(executions=[
            fill(coid="kt-1-99", eid="a"),                   # another order of ours
            fill(coid="", eid="b"),                          # an order placed by hand
            fill(coid=COID + "0", eid="c"),                  # an id that only starts alike
            fill(coid=COID, shares=0, eid="d"),              # no shares
            fill(coid=COID, shares=-100, eid="e"),
        ])
        self.assertEqual(self.tick(t, 1), [])
        self.assertEqual(t.pending_orders["7203.T"]["absent_checks"], 1)
        self.assertIn("7203.T", t.positions)

    def test_a_row_of_the_other_side_is_not_taken_for_it(self):
        b, t = self.lost_sell(executions=[fill(side="BUY")])
        self.assertEqual(self.tick(t, 1), [])
        self.assertEqual(t.pending_orders["7203.T"]["absent_checks"], 1)
        self.assertIn("an execution under its client order id is a BUY; not taken for it",
                      self.out.getvalue())

    def test_a_row_whose_side_is_not_given_is_taken_by_its_id(self):
        b, t = self.lost_sell(executions=[fill(side="")])
        b.positions = {}
        self.assertEqual([x["action"] for x in self.tick(t, 1)], ["SELL"])
        self.assertEqual(t.pending_orders, {})

    def test_several_fills_are_one_sale_at_their_average_price(self):
        b = Broker(place=[lost(), FILLED])
        t = self.trader(b, shares=300)
        self.stop(t, 0)
        b.executions = [fill(100, 880.0, eid="a"), fill(200, 895.0, eid="b"),
                        fill(200, 895.0, eid="b")]           # the same row given twice
        b.positions = {}
        trades = self.tick(t, 1)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 300)])
        self.assertAlmostEqual(trades[0]["price"], (100 * 880.0 + 200 * 895.0) / 300)
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))

    def test_more_than_the_order_is_never_booked(self):
        b, t = self.lost_sell(executions=[fill(100, 880.0, eid="a"), fill(100, 900.0, eid="b")])
        b.positions = {}
        trades = self.tick(t, 1)
        self.assertEqual([(x["shares"], x["price"]) for x in trades], [(100, 890.0)])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))
        # Two orders under one id, or rows given twice: a person has to look.
        subject, body = self.alerts()[1]
        self.assertEqual(subject, "[kabu-trader] Live SELL executions exceed the order: 7203.T")
        self.assertIn("show 200 share(s) under the client order id of the SELL for 7203.T "
                      "whose reply was lost; the order was for 100. Booking 100. Compare the "
                      "position at the broker with the ledger.", body)
        self.assertEqual(self.subjects()[2], FOUND)

    def test_a_row_given_twice_without_an_execution_id_counts_once(self):
        # The live row carries an execution id (2026-12-18). Should one not:
        # rows that say the same are one row, rows that differ are two.
        same = fill(100, 890.0, eid="")
        b = Broker(place=lost(), executions=[same, dict(same)])
        t = self.trader(b, shares=300)
        self.stop(t, 0)
        trades = t.poll_pending_orders(at(1))
        self.assertEqual([x["shares"] for x in trades], [100])
        other = dict(fill(100, 890.0, eid=""), time="20261210-01:00:31")
        b.executions.append(other)
        trades = t.poll_pending_orders(at(2))
        self.assertEqual([x["shares"] for x in trades], [100])
        self.assertEqual(t.pending_orders["7203.T"]["filled"], 200)
        self.assertNotIn("[kabu-trader] Live SELL executions exceed the order: 7203.T",
                         self.subjects())

    def test_a_row_without_shares_does_not_spoil_the_others(self):
        b, t = self.lost_sell(executions=[fill(100, 890.0, eid="a"), fill(0, 0, eid="b"),
                                          fill(-100, 0, eid="c")])
        b.positions = {}
        trades = self.tick(t, 1)
        self.assertEqual([(x["shares"], x["price"]) for x in trades], [(100, 890.0)])
        self.assertIn("Booked at the fill price.", self.alerts()[-1][1])

    def test_a_fill_without_a_price_is_booked_at_the_signal_price(self):
        b, t = self.lost_sell(executions=[fill(price=0)])
        b.positions = {}
        trades = self.tick(t, 1)
        self.assertEqual([(x["shares"], x["price"]) for x in trades], [(100, 900.0)])
        self.assertIn("Booked at the signal price where the executions gave no price.",
                      self.alerts()[-1][1])

    def test_only_the_rows_without_a_price_go_by_the_signal_price(self):
        b = Broker(place=lost(), executions=[fill(100, 890.0, eid="a"), fill(200, 0, eid="b")])
        t = self.trader(b, shares=300)
        self.stop(t, 0)                                      # signal price 900
        b.positions = {}
        trades = self.tick(t, 1)
        self.assertEqual([x["shares"] for x in trades], [300])
        self.assertAlmostEqual(trades[0]["price"], (100 * 890.0 + 200 * 900.0) / 300)
        self.assertIn("Booked at the signal price where the executions gave no price.",
                      self.alerts()[-1][1])

    def test_a_sell_the_broker_said_exists_is_booked_once_it_has_filled(self):
        # The replacement was refused as a twin: the first order exists, is
        # not sent again and used to wait for the end of the day.
        b = Broker(place=lost(exists=True))
        t = self.trader(b)
        self.stop(t, 0)
        for minute in (1, 2, 3):
            self.assertEqual(self.tick(t, minute), [])
        self.assertIn("7203.T", t.pending_orders)
        b.executions = [fill()]
        b.positions = {}
        self.assertEqual([x["action"] for x in self.tick(t, 4)], ["SELL"])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))
        self.assertEqual(len(b.placed), 1)

    def test_a_fill_for_a_position_the_ledger_no_longer_holds(self):
        b, t = self.lost_sell(executions=[fill()])
        del t.positions["7203.T"]                            # removed by hand meanwhile
        self.assertEqual(t.poll_pending_orders(at(1)), [])
        self.assertEqual(t.pending_orders, {})
        self.assertEqual(self.subjects()[1:], [
            "[kabu-trader] Live SELL fill for untracked position: 7203.T", FOUND])
        self.assertIn("Not booked: the ledger no longer holds the position.",
                      self.alerts()[-1][1])

    def test_the_found_order_is_on_disk(self):
        b, t = self.lost_sell(executions=[fill()])
        b.positions = {}
        self.tick(t, 1)
        again = PaperTrader(CFG, state_dir=self.dir, live_broker=b, notify=self.notify)
        self.assertEqual((again.positions, again.pending_orders), ({}, {}))
        self.assertEqual(again.trade_log[-1]["action"], "SELL")


class PartFilledInTheExecutionsTests(_Case):
    """The executions show a part of the order. The part is booked. The
    order id the rows give is not used to follow the rest: the order is not
    in this session's list, and the status of such an order reads "not
    found" (seen 2026-12-18). The looks go on."""

    def lost_sell(self, executions):
        b = Broker(place=[lost(), dict(FILLED, filled_shares=200)], executions=executions)
        t = self.trader(b, shares=300)
        self.stop(t, 0)
        return b, t

    def test_the_filled_part_is_booked_and_the_order_stays_looked_for(self):
        b, t = self.lost_sell([fill(100, 890.0)])
        b.positions = {"7203.T": 200}
        b.status["9"] = RuntimeError("503 Order 9 is not found")
        trades = t.poll_pending_orders(at(1))
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 100, 890.0)])
        self.assertEqual(t.positions["7203.T"].shares, 200)
        order = t.pending_orders["7203.T"]
        self.assertEqual((order["order_id"], order["filled"], order["absent_checks"]),
                         ("", 100, 1))
        self.assertIs(order["unconfirmed"], True)
        self.assertEqual(b.status_reads, [])                 # the id is not asked about
        self.assertIn("has filled in part: the broker's executions show 100 of 300 share(s) "
                      "under its client order id (order 9). Booked at the fill price. "
                      "The rest is still looked for in the broker's order list.",
                      self.alerts()[-1][1])
        self.assertEqual(len(b.placed), 1)                   # no second SELL yet

    def test_the_same_rows_at_the_next_look_are_not_booked_or_announced_again(self):
        b, t = self.lost_sell([fill(100, 890.0)])
        b.positions = {"7203.T": 200}
        t.poll_pending_orders(at(1))
        found = self.subjects().count(FOUND)
        self.assertEqual(t.poll_pending_orders(at(2)), [])
        self.assertEqual(self.subjects().count(FOUND), found)
        self.assertEqual(t.positions["7203.T"].shares, 200)

    def test_when_the_looks_run_out_no_second_order_is_sent_for_the_rest(self):
        # A second SELL under the same client order id would be refused as
        # a twin, or, if it were not, its fills would stand with the first
        # one's and the part booked here would be booked again.
        b, t = self.lost_sell([fill(100, 890.0)])
        b.positions = {"7203.T": 200}
        self.assertEqual([x["shares"] for x in self.tick(t, 1)], [100])     # look 1 of 2
        for minute in (2, 3, 4):
            self.assertEqual(self.tick(t, minute), [])
        self.assertEqual(len(b.placed), 1)
        self.assertEqual(t._resend, {})
        self.assertEqual(t.positions["7203.T"].shares, 200)
        order = t.pending_orders["7203.T"]
        self.assertEqual((order["filled"], order["absent_checks"] >= 2), (100, True))
        subject, body = self.alerts()[-1]
        self.assertEqual(subject,
                         "[kabu-trader] Live SELL part filled, its rest not found: 7203.T")
        self.assertEqual(self.subjects().count(subject), 1)                 # said once
        self.assertIn("The SELL for 7203.T whose reply was lost has 100 of 300 share(s) "
                      "filled, and its rest is not in the broker's order list after 2 look(s). "
                      "The rest has probably ended. It stays tracked until the end of the "
                      "trading day, so that a fill that shows up after all is booked; no other "
                      "7203.T order is sent meanwhile, its stop included. Check the position at "
                      "the broker and sell the rest there if it is still held.", body)
        self.assertNotIn("not placed", body)

    def test_the_next_day_the_rest_is_an_order_of_its_own(self):
        b, t = self.lost_sell([fill(100, 890.0)])
        b.positions = {"7203.T": 200}
        for minute in (1, 2, 3):
            self.tick(t, minute)
        b.place = dict(FILLED, filled_shares=200, avg_fill_price=880.0)
        # Two looks the next morning as well (issue #84); nothing is sent
        # between them.
        self.assertEqual(self.tick(t, 0, "2026-12-11"), [])
        self.assertEqual(len(b.placed), 1)
        trades = self.tick(t, 1, "2026-12-11")
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 200)])
        self.assertEqual((b.placed[1]["shares"], "coid" in b.placed[1]), (200, False))
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))

    def test_a_rest_the_list_shows_after_all_is_followed_like_any_order(self):
        b, t = self.lost_sell([fill(100, 890.0)])
        b.positions = {"7203.T": 200}
        t.poll_pending_orders(at(1))
        b.orders = [{"order_id": "9", "coid": COID, "ticker": "7203.T", "side": "SELL",
                     "status": "Submitted", "shares": 300}]
        b.status["9"] = {"status": "Filled", "filled_shares": 300, "avg_fill_price": 886.0}
        b.positions = {}
        trades = t.poll_pending_orders(at(2))
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 200)])
        self.assertAlmostEqual(trades[0]["price"], (300 * 886.0 - 100 * 890.0) / 200)
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))
        self.assertEqual(len(b.placed), 1)
        self.assertEqual(len(b.execution_reads), 1)          # not read again

    def test_rows_without_an_order_id_or_under_two_are_booked_all_the_same(self):
        for rows, booked in (([fill(100, 890.0, order_id="")], 100),
                             ([fill(100, 890.0, order_id="9", eid="a"),
                               fill(100, 892.0, order_id="10", eid="b")], 200)):
            with self.subTest(booked=booked):
                b, t = self.lost_sell(rows)
                b.positions = {"7203.T": 300 - booked}
                trades = t.poll_pending_orders(at(1))
                self.assertEqual([(x["action"], x["shares"]) for x in trades],
                                 [("SELL", booked)])
                order = t.pending_orders["7203.T"]
                self.assertEqual((order["order_id"], order["filled"]), ("", booked))
                self.assertIn("(order id not given)", self.alerts()[-1][1])

    def test_a_part_that_grows_is_booked_as_it_grows(self):
        b, t = self.lost_sell([fill(100, 890.0, eid="a")])
        b.positions = {"7203.T": 200}
        t.poll_pending_orders(at(1))
        b.executions.append(fill(200, 880.0, eid="b"))
        b.positions = {}
        trades = t.poll_pending_orders(at(2))
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 200, 880.0)])
        self.assertEqual((t.positions, t.pending_orders, t._resend), ({}, {}, {}))
        self.assertIn("has filled: the broker's executions show 300 of 300 share(s)",
                      self.alerts()[-1][1])


# ---------------------------------------------------------------------------- BUY

class LostBuyInTheExecutionsTests(_Case):
    def lost_buy(self, **kw):
        b = Broker(positions={}, place=lost("kt-2-200"), **kw)
        t = self.trader(b, held=False)
        self.assertIsNone(self.buy(t, 0))                    # sent, no answer
        return b, t

    @staticmethod
    def bought(shares=100, price=1004.0, **kw):
        return fill(shares, price, side="BUY", coid="kt-2-200", order_id="7", **kw)

    def test_a_buy_that_filled_unseen_becomes_a_position_with_its_stop(self):
        b, t = self.lost_buy()
        b.executions = [self.bought()]
        b.positions = {"6758.T": 100}
        cash = t.cash
        trades = t.poll_pending_orders(at(1))
        self.assertEqual([(x["action"], x["ticker"], x["shares"], x["price"]) for x in trades],
                         [("BUY", "6758.T", 100, 1004.0)])
        pos = t.positions["6758.T"]
        self.assertEqual((pos.shares, pos.entry_price, pos.name), (100, 1004.0, "Sony"))
        self.assertAlmostEqual(cash - t.cash, 100 * 1004.0 + 88.352)
        self.assertEqual(t.pending_orders, {})
        self.assertEqual(self.subjects(), [
            "[kabu-trader] Live BUY not confirmed: 6758.T",
            "[kabu-trader] Live BUY order found among the executions: 6758.T"])
        # The position is watched like any other: its stop fires.
        b.place = dict(FILLED, avg_fill_price=940.0)
        sold = t.check_stop_loss_take_profit({"6758.T": 940.0}, at(5))
        self.assertEqual([(x["action"], x["reason"]) for x in sold], [("SELL", "stop_loss")])

    def test_it_used_to_be_dropped_at_the_end_of_the_day(self):
        b = ListOnlyBroker(positions={}, place=lost("kt-2-200"))
        t = self.trader(b, held=False)
        self.buy(t, 0)
        b.positions = {"6758.T": 100}                        # filled at the broker
        for minute in (1, 2, 3):
            self.assertEqual(t.poll_pending_orders(at(minute)), [])
        # The next day it is looked for twice more (issue #84), then given up.
        self.assertEqual(t.poll_pending_orders(at(0, "2026-12-11")), [])
        self.assertIn("6758.T", t.pending_orders)
        self.assertEqual(t.poll_pending_orders(at(1, "2026-12-11")), [])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))     # shares without a stop
        self.assertEqual(self.subjects()[1:], [
            "[kabu-trader] Live BUY still not confirmed: 6758.T",
            "[kabu-trader] Live BUY order status unknown: 6758.T"])

    def test_a_fill_that_shows_after_the_looks_is_still_booked(self):
        b, t = self.lost_buy()
        for minute in (1, 2, 3):
            self.assertEqual(t.poll_pending_orders(at(minute)), [])
        self.assertIn("[kabu-trader] Live BUY still not confirmed: 6758.T", self.subjects())
        self.assertEqual(len(b.execution_reads), 3)          # every look that counts
        b.executions = [self.bought()]
        trades = t.poll_pending_orders(at(30))
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("BUY", 100)])
        self.assertEqual((list(t.positions), t.pending_orders), (["6758.T"], {}))

    def test_a_fill_of_the_day_before_is_booked_before_the_order_is_given_up(self):
        b, t = self.lost_buy()
        t.poll_pending_orders(at(1))
        t.poll_pending_orders(at(2))
        b.executions = [self.bought()]
        trades = t.poll_pending_orders(at(0, "2026-12-11"))
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("BUY", 100, 1004.0)])
        self.assertEqual((list(t.positions), t.pending_orders), (["6758.T"], {}))
        self.assertNotIn("[kabu-trader] Live BUY order status unknown: 6758.T", self.subjects())

    def test_more_than_the_order_is_never_bought(self):
        # Nothing in the ledger caps a BUY the way a SELL is capped by the
        # position: the order's own size has to.
        b, t = self.lost_buy(executions=[self.bought(100, 1004.0, eid="a"),
                                         self.bought(100, 1006.0, eid="b")])
        trades = t.poll_pending_orders(at(1))
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("BUY", 100, 1005.0)])
        self.assertEqual(t.positions["6758.T"].shares, 100)
        self.assertEqual(t.pending_orders, {})

    def test_not_in_the_executions_it_stays_tracked_for_the_day_as_before(self):
        b, t = self.lost_buy()
        for minute in (1, 2, 3):
            self.assertEqual(t.poll_pending_orders(at(minute)), [])
        self.assertIn("6758.T", t.pending_orders)
        self.assertEqual(self.subjects(), [
            "[kabu-trader] Live BUY not confirmed: 6758.T",
            "[kabu-trader] Live BUY still not confirmed: 6758.T"])
        self.assertIsNone(self.buy(t, 4))                    # and is not sent again
        self.assertEqual(len(b.placed), 1)

    def test_a_part_filled_buy_is_a_position_of_that_part(self):
        b = Broker(positions={}, place=lost("kt-2-200"))
        t = self.trader(b, held=False, position_size_pct=0.2)
        self.buy(t, 0)
        self.assertEqual(t.pending_orders["6758.T"]["shares"], 200)
        b.executions = [self.bought(100)]
        trades = t.poll_pending_orders(at(1))
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("BUY", 100)])
        self.assertEqual(t.positions["6758.T"].shares, 100)
        order = t.pending_orders["6758.T"]
        self.assertEqual((order["order_id"], order["filled"]), ("", 100))
        self.assertIs(order["unconfirmed"], True)
        self.assertEqual(b.status_reads, [])
        # The looks run out: it stays tracked for the day, and the alert
        # does not say "was not placed" of an order that has a fill.
        t.poll_pending_orders(at(2))
        subject, body = self.alerts()[-1]
        self.assertEqual(subject, "[kabu-trader] Live BUY part filled, its rest not found: 6758.T")
        self.assertIn("The BUY for 6758.T whose reply was lost has 100 of 200 share(s) filled, "
                      "and its rest is not in the broker's order list after 2 look(s). The rest "
                      "has probably ended. It stays tracked until the end of the trading day",
                      body)
        self.assertTrue(body.endswith("no other 6758.T order is sent meanwhile."))
        self.assertNotIn("was not placed", body)
        self.assertIn("6758.T", t.pending_orders)
        # A later fill of the rest is still booked.
        b.executions.append(self.bought(100, 1010.0, eid="e2"))
        trades = t.poll_pending_orders(at(3))
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("BUY", 100, 1010.0)])
        self.assertEqual((t.positions["6758.T"].shares, t.pending_orders), (200, {}))

    def test_the_alert_for_a_buy_without_a_fill_says_what_it_rests_on(self):
        tail = (" It probably was not placed. It stays tracked until the end of the trading "
                "day, so that a fill that shows up after all is booked; no other 6758.T order "
                "is sent meanwhile.")
        head = ("The BUY for 6758.T whose reply was lost is not in the broker's order list "
                "after 2 look(s).")
        for broker, between in (
                (Broker(positions={}, place=lost("kt-2-200")),
                 " The executions do not show it either."),
                (Broker(positions={}, place=lost("kt-2-200"), executions=RuntimeError("503")),
                 " The executions could not be read, so this rests on the order list alone."),
                (ListOnlyBroker(positions={}, place=lost("kt-2-200")), "")):     # as it was
            with self.subTest(between=between):
                t = self.trader(broker, held=False)
                self.buy(t, 0)
                t.poll_pending_orders(at(1))
                t.poll_pending_orders(at(2))
                first_line = self.alerts()[-1][1].split("\n")[0]
                self.assertTrue(first_line.endswith(head + between + tail), first_line)


class MonitorAnnouncesTests(_Case):
    def test_the_trade_reaches_the_caller_of_the_poll(self):
        # The monitor announces what poll_pending_orders returns; a fill
        # booked on the way must not stay a line in the ledger only.
        b = Broker(place=lost(), executions=[fill()])
        t = self.trader(b)
        self.stop(t, 0)
        trades = t.poll_pending_orders(at(1))
        self.assertEqual(len(trades), 1)
        self.assertIs(trades[0], t.trade_log[-1])

    def test_one_order_found_does_not_keep_the_others_from_being_followed(self):
        b = Broker(place=lost(), executions=[fill()])
        t = self.trader(b)
        self.stop(t, 0)
        t.pending_orders["6758.T"] = {
            "order_id": "5", "side": "BUY", "shares": 100, "filled": 0, "filled_value": 0.0,
            "signal_price": 1000.0, "submitted_at": at(0), "name": "Sony"}
        b.status["5"] = {"status": "Filled", "filled_shares": 100, "avg_fill_price": 1001.0}
        trades = t.poll_pending_orders(at(1))
        self.assertEqual(sorted(x["action"] for x in trades), ["BUY", "SELL"])
        self.assertEqual(t.pending_orders, {})


# ------------------------------------------------------------------------ adapter

class _Result:
    def __init__(self, data):
        self.data = data


# The key names of an execution row as the live account gave them (2026-12-18).
SEEN_KEYS = ("account, accountCode, account_allocation_name, clearing_id, clearing_name, "
             "commission, company_name, conid, conidEx, contract_description_1, exchange, "
             "execution_id, is_event_trading, liquidation_trade, listing_exchange, net_amount, "
             "order_description, order_id, order_ref, position, price, sec_type, side, size, "
             "supports_tax_opt, symbol, trade_time, trade_time_r").split(", ")


def seen_row(**values):
    row = {k: "" for k in SEEN_KEYS}
    row.update({"execution_id": "0000e0d5.1", "order_id": 1234567890, "order_ref": "kt-123-1",
                "side": "S", "size": 100.0, "price": "3000.5", "trade_time": "20261218-01:02:03",
                "symbol": "7203", "sec_type": "STK", "conid": 123})
    row.update(values)
    return row


class AdapterExecutionsTests(unittest.TestCase):
    def setUp(self):
        self.fake_ibind = mock.MagicMock()
        self.now = 1000.0                                    # the adapter's clock
        self.slept = []
        mock.patch.object(ibkr_webapi.time, "monotonic", side_effect=lambda: self.now).start()
        mock.patch.object(ibkr_webapi.time, "sleep", side_effect=self.wait).start()
        self.addCleanup(mock.patch.stopall)
        mock.patch.dict(sys.modules, {"ibind": self.fake_ibind}).start()
        self.b = ibkr_webapi.IBKRWebAPIBroker(account_id="U0", paper=False)
        self.client = mock.MagicMock()
        self.b._client = self.client
        self.ensured = []
        self.b._ensure_brokerage_session = lambda c=None: self.ensured.append(c)

    def wait(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def answers(self, *replies):
        """The next replies of the endpoint, asked a minute after the last."""
        self.now += 60
        self.client.trades.reset_mock()
        self.client.trades.side_effect = [
            r if isinstance(r, Exception) else _Result(r) for r in replies]

    def test_a_row_as_the_broker_gives_it(self):
        self.answers([seen_row()])
        self.assertEqual(self.b.get_executions(), [{
            "execution_id": "0000e0d5.1", "order_id": "1234567890", "coid": "kt-123-1",
            "side": "SELL", "shares": 100, "price": 3000.5, "time": "20261218-01:02:03"}])
        self.client.trades.assert_called_once_with(days="7", account_id="U0")
        self.assertEqual(self.slept, [])
        self.assertEqual(self.ensured, [self.client])        # the brokerage session first

    def test_the_first_answer_of_a_session_is_asked_for_once_more_if_empty(self):
        # Seen on the account: no row, and the fill on the next call.
        self.answers([], [seen_row()])
        self.assertEqual([r["coid"] for r in self.b.get_executions()], ["kt-123-1"])
        self.assertEqual(self.client.trades.call_count, 2)
        self.assertEqual(self.slept, [5.5])                  # IBKR: one request per 5 s

    def test_empty_twice_is_no_executions(self):
        self.answers([], [])
        self.assertEqual(self.b.get_executions(), [])
        self.assertEqual(self.client.trades.call_count, 2)

    def test_a_session_that_has_answered_is_believed_when_it_says_empty(self):
        self.answers([], [])
        self.b.get_executions()
        self.answers([])                                     # a minute later
        self.assertEqual(self.b.get_executions(), [])
        self.assertEqual(self.client.trades.call_count, 1)
        self.assertEqual(self.slept, [5.5])                  # only the first time
        self.answers([seen_row()])
        self.b.get_executions()
        self.answers([])                                     # rows before, none now
        self.assertEqual(self.b.get_executions(), [])
        self.assertEqual(self.client.trades.call_count, 1)

    def test_a_new_client_is_a_new_session(self):
        self.answers([], [])
        self.b.get_executions()
        self.b._client = self.client = mock.MagicMock()      # reconnected
        self.answers([], [seen_row()])
        self.assertEqual(len(self.b.get_executions()), 1)
        self.assertEqual(self.client.trades.call_count, 2)
        self.assertEqual(self.slept, [5.5, 5.5])

    def test_a_session_started_again_is_a_new_session(self):
        self.answers([], [])
        self.b.get_executions()
        # The real session check finds the session gone and starts it again.
        self.client.authentication_status.side_effect = [
            _Result({"established": False}), _Result({"established": True})]
        ibkr_webapi.IBKRWebAPIBroker._ensure_brokerage_session(self.b, self.client)
        self.client.initialize_brokerage_session.assert_called_once_with()
        self.answers([], [seen_row()])
        self.assertEqual(len(self.b.get_executions()), 1)
        self.assertEqual(self.client.trades.call_count, 2)

    def test_a_session_that_is_still_there_stays_believed(self):
        self.answers([], [])
        self.b.get_executions()
        self.client.authentication_status.return_value = _Result({"established": True})
        ibkr_webapi.IBKRWebAPIBroker._ensure_brokerage_session(self.b, self.client)
        self.client.initialize_brokerage_session.assert_not_called()
        self.answers([])
        self.assertEqual(self.b.get_executions(), [])
        self.assertEqual(self.client.trades.call_count, 1)

    def test_asked_again_within_the_gap_the_last_rows_are_given_without_a_request(self):
        # Several orders are looked for in one poll, and IBKR shuts out a
        # client that asks faster than once in 5 s, from every endpoint.
        self.answers([seen_row()], [seen_row(order_ref="kt-9")])
        first = self.b.get_executions()
        for later in (0.0, 1.0, 5.4):
            self.now = 1060.0 + later
            self.assertEqual(self.b.get_executions(), first)
        self.assertEqual(self.client.trades.call_count, 1)
        self.now = 1060.0 + 5.5
        self.assertEqual(self.b.get_executions()[0]["coid"], "kt-9")
        self.assertEqual(self.client.trades.call_count, 2)
        self.assertEqual(self.slept, [])                     # nobody waits for the gap

    def test_the_rows_given_again_are_not_the_ones_a_caller_changed(self):
        self.answers([seen_row()])
        first = self.b.get_executions()
        first[0]["shares"] = 1
        first.append("x")
        again = self.b.get_executions()                      # the kept rows
        self.assertEqual([r["shares"] for r in again], [100])
        again[0]["shares"] = 2
        again.append("y")
        self.assertEqual([r["shares"] for r in self.b.get_executions()], [100])
        self.assertEqual(self.client.trades.call_count, 1)

    def test_requests_are_never_closer_than_the_gap(self):
        asked = []
        self.answers(*([[]] * 2 + [[seen_row()]] * 50))
        self.client.trades.side_effect = lambda **kw: asked.append(self.now) or _Result(
            [] if len(asked) <= 2 else [seen_row()])
        for step in range(400):                              # a caller every 0.7 s
            self.now += 0.7
            self.b.get_executions()
        gaps = [b - a for a, b in zip(asked, asked[1:])]
        self.assertGreater(len(asked), 40)
        self.assertGreaterEqual(min(gaps), 5.5)

    def test_after_a_request_that_failed_it_is_not_asked_again_within_the_gap(self):
        self.answers(TimeoutError("read timed out"), [seen_row()])
        with self.assertRaises(TimeoutError):
            self.b.get_executions()
        self.now += 3
        with self.assertRaisesRegex(RuntimeError, "were asked for 3 s ago without a usable "
                                                  "answer; not asked again within 5.5 s"):
            self.b.get_executions()
        self.assertEqual(self.client.trades.call_count, 1)
        self.now += 2.5
        self.assertEqual(len(self.b.get_executions()), 1)
        self.assertEqual(self.client.trades.call_count, 2)

    def test_another_span_within_the_gap_is_not_answered_from_the_last_rows(self):
        self.answers([seen_row()], [seen_row()])
        self.b.get_executions(7)
        with self.assertRaisesRegex(RuntimeError, "not asked again within"):
            self.b.get_executions(1)
        self.assertEqual(self.client.trades.call_count, 1)

    def test_a_clock_that_went_backwards_asks(self):
        self.answers([seen_row()], [seen_row()])
        self.b.get_executions()
        self.now -= 500
        self.b.get_executions()
        self.assertEqual(self.client.trades.call_count, 2)

    def test_the_span_is_one_to_seven_days(self):
        for asked, sent in ((7, "7"), (1, "1"), (3, "3"), (0, "1"), (-2, "1"), (30, "7")):
            with self.subTest(asked=asked):
                self.answers([seen_row()])
                self.b.get_executions(asked)
                self.client.trades.assert_called_once_with(days=sent, account_id="U0")

    def test_a_reply_that_is_not_a_list_raises(self):
        for reply in ({"error": "no bridge"}, None, "nope", 3):
            with self.subTest(reply=reply):
                self.answers(reply)
                with self.assertRaisesRegex(RuntimeError, "the executions reply is not a list"):
                    self.b.get_executions()

    def test_a_transport_error_raises(self):
        self.answers(TimeoutError("read timed out"))
        with self.assertRaises(TimeoutError):
            self.b.get_executions()
        self.b._executions_primed = None
        self.answers([], ConnectionError("reset"))           # on the second call as well
        with self.assertRaises(ConnectionError):
            self.b.get_executions()
        self.assertIsNone(self.b._executions_primed)         # that session has not answered

    def test_a_result_without_data_attribute_is_read_as_it_is(self):
        self.answers()
        self.client.trades.side_effect = [[seen_row()]]
        self.assertEqual(len(self.b.get_executions()), 1)

    def test_sides(self):
        for given, read in (("S", "SELL"), ("B", "BUY"), ("s", "SELL"), (" b ", "BUY"),
                            ("SLD", "SELL"), ("BOT", "BUY"), ("SELL", "SELL"), ("BUY", "BUY"),
                            ("", ""), (None, ""), ("X", ""), (1, "")):
            with self.subTest(given=given):
                self.answers([seen_row(side=given)])
                self.assertEqual(self.b.get_executions()[0]["side"], read)

    def test_numbers_come_as_numbers_or_text(self):
        for size, price, shares, read in ((100.0, "3000.5", 100, 3000.5), ("200.0", 2990, 200, 2990.0),
                                          ("1,000", "12,345.5", 1000, 12345.5), (None, None, 0, 0.0),
                                          ("", "", 0, 0.0), ("many", "n/a", 0, 0.0),
                                          ("nan", "inf", 0, 0.0), (float("nan"), float("inf"), 0, 0.0),
                                          (-100.0, "3000.5", 100, 3000.5), ("-200", -5, 200, -5.0)):
            with self.subTest(size=size, price=price):
                self.answers([seen_row(size=size, price=price)])
                got = self.b.get_executions()[0]
                self.assertEqual((got["shares"], got["price"]), (shares, read))

    def test_missing_keys_and_rows_that_are_no_rows(self):
        self.answers([{}, "x", None, 5, {"order_ref": "kt-9"}])
        self.assertEqual(self.b.get_executions(), [
            {"execution_id": "", "order_id": "", "coid": "", "side": "", "shares": 0,
             "price": 0.0, "time": ""},
            {"execution_id": "", "order_id": "", "coid": "kt-9", "side": "", "shares": 0,
             "price": 0.0, "time": ""}])

    def test_the_ledger_books_what_the_adapter_reads(self):
        # End to end: the adapter's rows are what _book_from_executions takes.
        self.answers([], [seen_row(order_ref="kt-123-1700000000")])
        out = redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        with tempfile.TemporaryDirectory() as d:
            t = PaperTrader(CFG, state_dir=Path(d), live_broker=self.b,
                            notify=mock.MagicMock(return_value=True))
            t.positions["7203.T"] = Position("7203.T", "Toyota", 3100.0, 100,
                                             "2026-12-08 10:00:00", 5, [])
            t.pending_orders["7203.T"] = {
                "order_id": "", "side": "SELL", "shares": 100, "filled": 0, "filled_value": 0.0,
                "signal_price": 2950.0, "submitted_at": at(0), "unconfirmed": True,
                "coid": "kt-123-1700000000", "absent_checks": 0, "reason": "stop_loss"}
            self.client.live_orders.return_value = _Result({"orders": [], "snapshot": True})
            trades = t.poll_pending_orders(at(1))
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 100, 3000.5)])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))


if __name__ == "__main__":
    unittest.main()
