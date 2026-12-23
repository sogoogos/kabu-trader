"""A SELL sent again under the id of a lost one, against a broker that behaves
the way IBKR was seen to on the live account (2026-12-21 and 2026-12-22, a
deliberate test with an order held outside trading hours):

- a second order under a client order id is refused while the first one
  works, from the session that placed it and from a later one;
- it is refused still after the first order has ended: the id stays taken;
- every such refusal leaves a row in the order list of the session that was
  refused: status Inactive, the same client order id, an order id of its own
  that answers "not found" to a status read. It is not an order;
- a working order is on the list of every session and can be read by its id
  from any of them;
- an order that has ended is read by its id only from the session it ended
  in (2026-12-18); a later session was seen to list a cancelled one, and not
  to list a filled one.

Before, a refused twin was taken as proof that the first order was working:
nothing more was sent that day, the first order's fills were not booked, and
the row the refusal left could be taken for the order (issues #82 and #77).

No network: the broker is the fake below.
"""

import json
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))

from kabu_trader.brokers import OrderOutcomeUnknown, ibkr_webapi  # noqa: E402
from kabu_trader.paper_trader import PaperTrader  # noqa: E402
from test_executions_lookup import CFG, _Case, at  # noqa: E402

T = "7203.T"
ENDED = ("Filled", "Cancelled", "Inactive", "Rejected")


class Seen:
    """IBKR as seen. `plan` says what becomes of each order request that is
    not refused as a twin, in turn (the last entry repeats):

        "fill"     taken and filled at once
        "work"     taken, working
        "arrives"  taken, working, and the reply is lost
        "lost"     never arrives, and no reply comes

    The tests then move the orders along (fill, end, restart)."""

    readonly = False

    def __init__(self, plan=("fill",), shares=100):
        self.positions = {T: shares}
        self.plan = list(plan)
        self.orders = []            # what was taken
        self.left = []              # the rows refusals left: {id, coid, session}
        self.taken = set()          # client order ids, for good
        self.requests = []          # every order request
        self.session = 1
        self.executions_error = None
        self.list_error = None
        self.rows_have_price = True     # whether a row of the order list gives a fill price
        self.rows_have_size = True      # ... its size
        self.rows_show_fills = True     # ... what has filled
        self.more_executions = []       # rows the tests add to the executions as they are
        self.list_reads = 0
        self._n = 0

    # ------------------------------------------------------------ the tests' hands

    def restart(self):
        """A new brokerage session: it ends the one before it."""
        self.session += 1

    def fill(self, order, shares=None, price=890.0):
        left = order["shares"] - order["filled"]
        shares = left if shares is None else min(shares, left)
        order["fills"].append((shares, price))
        order["filled"] += shares
        self.positions[T] = self.positions.get(T, 0) + (shares if order["side"] == "BUY" else -shares)
        if order["filled"] >= order["shares"]:
            order["status"], order["ended_in"] = "Filled", self.session

    def end(self, order, status="Cancelled"):
        order["status"], order["ended_in"] = status, self.session

    # ------------------------------------------------------------ the adapter's calls

    def get_positions(self, fresh=False):
        return [{"ticker": t, "shares": s} for t, s in self.positions.items() if s]

    def get_position_shares(self, ticker, fresh=True):
        return self.positions.get(ticker, 0)

    def get_account_summary(self):
        return {"AvailableFunds": 10_000_000}

    def place_order(self, ticker, side, shares, order_type="MKT", coid=None, **kw):
        self._n += 1
        coid = coid or f"kt-1-{100 * self._n}"
        request = {"side": side, "shares": shares, "coid": coid, "taken": False,
                   "working_beside": len(self.working(side))}
        self.requests.append(request)
        if coid in self.taken:
            # The id is taken, whatever became of its order.
            self.left.append({"id": f"L{len(self.left) + 1}", "coid": coid, "side": side,
                              "shares": shares, "session": self.session})
            raise OrderOutcomeUnknown(
                "ExternalBrokerError: Order couldn't be submitted. Orders are already "
                f"registered: [{{'cOID': '{coid}'}}]", coid=coid, exists=True)
        how = self.plan.pop(0) if len(self.plan) > 1 else self.plan[0]
        if how == "lost":
            raise OrderOutcomeUnknown("TimeoutError: no answer", coid=coid)
        order = {"id": f"A{len(self.orders) + 1}", "coid": coid, "side": side, "shares": shares,
                 "filled": 0, "fills": [], "status": "Submitted", "session": self.session,
                 "ended_in": None, "listed_to_all": False, "hidden": False}
        self.orders.append(order)
        self.taken.add(coid)
        request["taken"] = True
        if how == "arrives":
            raise OrderOutcomeUnknown("TimeoutError: no answer", coid=coid)
        if how == "fill":
            self.fill(order)
        return {"order_id": order["id"], "status": order["status"], "coid": coid,
                "filled_shares": order["filled"],
                "avg_fill_price": 890.0 if order["filled"] else 0.0}

    def working(self, side=None):
        return [o for o in self.orders if o["status"] not in ENDED
                and (side is None or o["side"] == side)]

    def _avg(self, order):
        done = sum(s for s, _ in order["fills"])
        return sum(s * p for s, p in order["fills"]) / done if done else 0.0

    def get_orders(self):
        self.list_reads += 1
        if self.list_error is not None:
            raise self.list_error
        rows = []
        for o in self.orders:
            if o["hidden"]:
                continue
            if o["status"] in ENDED and not (o["ended_in"] == self.session or o["listed_to_all"]):
                continue
            rows.append({"order_id": o["id"], "coid": o["coid"], "ticker": T, "side": o["side"],
                         "shares": o["shares"] if self.rows_have_size else 0,
                         "status": o["status"],
                         "filled": o["filled"] if self.rows_show_fills else 0,
                         "remaining": o["shares"] - o["filled"],
                         "avg_fill_price": self._avg(o) if self.rows_have_price else 0.0})
        for row in self.left:
            if row["session"] == self.session:
                rows.append({"order_id": row["id"], "coid": row["coid"], "ticker": T,
                             "side": row["side"], "shares": row["shares"], "status": "Inactive",
                             "filled": 0, "remaining": row["shares"], "avg_fill_price": 0.0})
        return rows

    def get_order_status(self, order_id):
        o = next((o for o in self.orders if o["id"] == str(order_id)), None)
        if o is None or (o["status"] in ENDED and o["ended_in"] != self.session):
            raise RuntimeError(f'... :: 503 :: Service Unavailable :: {{"error":"Order {order_id} is not found"}}')
        return {"order_id": o["id"], "status": o["status"], "filled_shares": o["filled"],
                "avg_fill_price": self._avg(o)}

    def get_executions(self, *args, **kw):
        if self.executions_error is not None:
            raise self.executions_error
        return [{"execution_id": f"{o['id']}-{i}", "order_id": o["id"], "coid": o["coid"],
                 "side": o["side"], "shares": s, "price": p, "time": "20261210-01:00:30"}
                for o in self.orders for i, (s, p) in enumerate(o["fills"])] + [
                    dict(r) for r in self.more_executions]


class _Twin(_Case):
    def start(self, plan, shares=100, **cfg):
        b = Seen(plan, shares)
        t = self.trader(b, shares=shares, **cfg)
        b.positions = {T: shares}
        return b, t

    def run_to(self, t, first, last, day="2026-12-10"):
        trades = []
        for minute in range(first, last + 1):
            trades += self.tick(t, minute, day)
        return trades

    def never_two_at_once(self, b):
        """No order was taken by the broker while another of its side worked."""
        for r in b.requests:
            if r["taken"]:
                self.assertEqual(r["working_beside"], 0, f"a SELL was taken beside a working one: {r}")

    def titles(self):
        return [s.replace("[kabu-trader] ", "") for s in self.subjects()]


class TheFirstOrderEndedUnfilledTests(_Twin):
    """Issue #82: the first SELL reached the broker and ended there without a
    fill, and its row is not on the list."""

    def lost_and_ended(self):
        b, t = self.start(["arrives", "fill"])
        self.stop(t, 0)                      # the stop fires; the reply is lost
        b.end(b.orders[0], "Cancelled")
        b.orders[0]["hidden"] = True         # not on the list, whoever asks
        return b, t

    def test_a_new_sell_goes_out_the_same_day_under_a_new_id(self):
        b, t = self.lost_and_ended()
        trades = self.run_to(t, 1, 8)
        self.assertEqual([(r["shares"], r["coid"]) for r in b.requests],
                         [(100, "kt-1-100"), (100, "kt-1-100"), (100, "kt-1-300")])
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 100, 890.0)])
        self.assertEqual((t.positions, t.pending_orders, b.positions[T]), ({}, {}, 0))
        self.assertEqual(self.titles(), [
            "Live SELL not confirmed: 7203.T",
            "Live SELL was not placed, sending again: 7203.T",
            "Live SELL reached the broker, looking for it: 7203.T",
            "Live SELL ended unfilled at the broker, sending a new one: 7203.T",
        ])
        body = self.alerts()[3][1]
        self.assertIn("reached the broker (it refused a second order under its client order id)", body)
        self.assertIn("2 look(s) at the order list since then show only Inactive rows under "
                      "that id and no other SELL for 7203.T that has not ended, and the "
                      "executions show no fill under the id", body)
        self.assertIn("under a new client order id", body)
        self.never_two_at_once(b)

    def test_it_takes_the_looks_first(self):
        # The stop at 10:00; the looks for the lost order at 10:01 and
        # 10:02, where the replacement is refused; the looks for the order
        # that reached the broker at 10:03 and 10:04, where the new SELL
        # goes out.
        b, t = self.lost_and_ended()
        counts = []
        for minute in range(1, 6):
            self.tick(t, minute)
            counts.append(len(b.requests))
        self.assertEqual(counts, [1, 2, 2, 3, 3])

    def test_the_row_the_refusal_left_is_not_taken_for_the_order(self):
        b, t = self.lost_and_ended()
        self.run_to(t, 1, 3)
        self.assertEqual([r["status"] for r in b.get_orders()], ["Inactive"])
        self.assertEqual(t.pending_orders[T]["order_id"], "")
        self.assertNotIn("Live SELL order found at the broker: 7203.T", self.titles())

    def test_not_while_the_executions_cannot_be_read(self):
        # They are what shows a fill under the id. Without them the list
        # alone is not enough for a SELL under a new id.
        b, t = self.lost_and_ended()
        b.executions_error = RuntimeError("503")
        self.assertEqual(self.run_to(t, 1, 20), [])
        self.assertEqual(len(b.requests), 2)
        self.assertIn(T, t.pending_orders)
        self.assertIn("Live SELL order cannot be looked for: 7203.T", self.titles())
        self.assertIn("the broker's executions cannot be read, and a new SELL is not sent on "
                      "the order list alone", self.alerts()[-1][1])
        b.executions_error = None
        trades = self.run_to(t, 21, 24)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual(len(b.requests), 3)

    def test_without_a_row_under_the_id_nothing_is_concluded(self):
        # The session is started again after the refusal: its list has no
        # row under the id, so it does not show that it would list the
        # order either. As before: tracked to the end of the day.
        b, t = self.lost_and_ended()
        self.run_to(t, 1, 2)
        self.assertEqual(len(b.requests), 2)
        b.restart()
        self.assertEqual(self.run_to(t, 3, 300), [])
        self.assertEqual(len(b.requests), 2)
        self.assertIn(T, t.pending_orders)
        self.assertIn("Live SELL order cannot be looked for: 7203.T", self.titles())
        # The next morning (issue #84): looked for twice, then sent again
        # under its id. The id is still taken, so that is refused, and the
        # row the refusal leaves makes the two looks after it count: the
        # order has ended, and the new SELL goes out under a new id.
        self.assertEqual(self.run_to(t, -60, -58, day="2026-12-11"), [])
        trades = self.run_to(t, -57, -56, day="2026-12-11")
        self.assertEqual([x["action"] for x in trades], ["SELL"])
        self.assertEqual([(r["coid"], r["taken"]) for r in b.requests],
                         [("kt-1-100", True), ("kt-1-100", False), ("kt-1-100", False),
                          ("kt-1-400", True)])
        self.never_two_at_once(b)

    def test_rows_under_the_id_that_cannot_be_told_apart_are_no_ground(self):
        # Not seen and not expected: two rows under the id that both say
        # working. Nothing is taken for the order, and nothing is concluded.
        b, t = self.lost_and_ended()
        self.run_to(t, 1, 2)
        twins = [{"order_id": i, "coid": "kt-1-100", "ticker": T, "side": "SELL", "shares": 100,
                  "status": "Submitted", "filled": 0, "remaining": 100, "avg_fill_price": 0.0}
                 for i in ("Q1", "Q2")]
        rows = b.get_orders
        b.get_orders = lambda: rows() + twins
        self.assertEqual(self.run_to(t, 3, 30), [])
        self.assertEqual(len(b.requests), 2)
        self.assertEqual(t.pending_orders[T]["order_id"], "")

    def test_a_working_sell_for_the_ticker_under_another_id_is_no_ground_either(self):
        # Placed by hand, say, or ours on a row that does not carry the id.
        # No SELL is sent beside an order the list shows working.
        b, t = self.lost_and_ended()
        self.run_to(t, 1, 2)
        rows = b.get_orders
        for other in ("", "someone-else"):
            with self.subTest(coid=other):
                b.get_orders = lambda: rows() + [
                    {"order_id": "H1", "coid": other, "ticker": T, "side": "SELL", "shares": 300,
                     "status": "Submitted", "filled": 0, "remaining": 300, "avg_fill_price": 0.0}]
                self.assertEqual(self.run_to(t, 3, 12), [])
                self.assertEqual(len(b.requests), 2)
        b.get_orders = lambda: rows() + [                   # a BUY, or another ticker, is none of its business
            {"order_id": "H2", "coid": "", "ticker": T, "side": "BUY", "shares": 100,
             "status": "Submitted", "filled": 0, "remaining": 100, "avg_fill_price": 0.0},
            {"order_id": "H3", "coid": "", "ticker": "6758.T", "side": "SELL", "shares": 100,
             "status": "Submitted", "filled": 0, "remaining": 100, "avg_fill_price": 0.0}]
        self.run_to(t, 13, 16)
        self.assertEqual(len(b.requests), 3)

    def test_whatever_has_not_ended_counts_as_alive_beside_it(self):
        # PendingCancel, no status, a status nobody knows: each may still
        # fill. Only an order that has ended is out of the way.
        for status, sent in (("PendingCancel", 2), ("", 2), ("Held", 2), ("PendingSubmit", 2),
                             ("Cancelled", 3), ("Filled", 3), ("Inactive", 3), ("Rejected", 3)):
            with self.subTest(status=status):
                b, t = self.lost_and_ended()
                self.run_to(t, 1, 2)
                rows = b.get_orders
                b.get_orders = lambda rows=rows, status=status: rows() + [
                    {"order_id": "H1", "coid": "", "ticker": T, "side": "SELL", "shares": 100,
                     "status": status, "filled": 0, "remaining": 100, "avg_fill_price": 0.0}]
                self.run_to(t, 3, 12)
                self.assertEqual(len(b.requests), sent)

    def test_one_look_is_never_enough_for_a_new_id(self):
        # unconfirmed_order_checks = 1: the lost order is given up after
        # one look, as configured. The order whose id is taken is not: the
        # first list a new session gives may not hold everything yet.
        b, t = self.start(["arrives", "fill"], unconfirmed_order_checks=1)
        self.stop(t, 0)
        b.end(b.orders[0], "Cancelled")
        b.orders[0]["hidden"] = True
        counts = []
        for minute in range(1, 5):
            self.tick(t, minute)
            counts.append(len(b.requests))
        self.assertEqual(counts, [2, 2, 3, 3])
        self.assertIn("if 2 look(s) show it neither working nor filled", self.alerts()[2][1])

    def test_a_row_under_the_id_that_cannot_be_booked_holds_it_back_too(self):
        # A size the adapter could not read comes as 0, a side may be
        # missing or wrong: nothing to book, and still a row under the id.
        base = {"execution_id": "x1", "order_id": "A1", "coid": "kt-1-100", "side": "SELL",
                "shares": 100, "price": 890.0, "time": "20261210-01:00:30"}
        for name, row, sent in (("no size", dict(base, shares=0), 2),
                                ("size not given", dict(base, shares=None), 2),
                                ("the other side", dict(base, side="BUY"), 2),
                                ("no side and no size", dict(base, side="", shares=0), 2),
                                ("another id", dict(base, coid="kt-9-900"), 3)):
            with self.subTest(row=name):
                b, t = self.lost_and_ended()
                b.more_executions = [row]
                self.run_to(t, 1, 12)
                self.assertEqual(len(b.requests), sent)
                self.assertEqual("Live SELL has fills that cannot be booked: 7203.T" in self.titles(),
                                 sent == 2)

    def test_an_adapter_without_executions_never_gets_a_new_id(self):
        b, t = self.lost_and_ended()
        b.get_executions = None
        self.assertEqual(self.run_to(t, 1, 30), [])
        self.assertEqual(len(b.requests), 2)
        self.assertIn(T, t.pending_orders)

    def test_the_looks_go_on_after_a_restart_of_the_monitor(self):
        # What is tracked is on disk, with what the broker said about its id.
        b, t = self.lost_and_ended()
        self.run_to(t, 1, 3)                 # refused at 10:02, one look at 10:03
        self.assertEqual(len(b.requests), 2)
        again = PaperTrader(t.config if hasattr(t, "config") else dict(CFG), state_dir=self.dir,
                            live_broker=b, notify=self.notify)
        order = again.pending_orders[T]
        self.assertEqual((order["exists"], order["unconfirmed"], order["absent_checks"]), (True, True, 1))
        trades = self.run_to(again, 4, 6)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual([r["coid"] for r in b.requests], ["kt-1-100", "kt-1-100", "kt-1-300"])

    def test_a_list_that_cannot_be_read_counts_for_nothing(self):
        b, t = self.lost_and_ended()
        self.run_to(t, 1, 2)
        b.list_error = RuntimeError("503")
        self.run_to(t, 3, 12)
        self.assertEqual(len(b.requests), 2)
        b.list_error = None
        self.run_to(t, 13, 16)
        self.assertEqual(len(b.requests), 3)

    def test_the_first_order_had_filled_and_the_executions_could_not_be_read(self):
        # Nothing to sell: the uncached read sizes the new SELL, and says so.
        b, t = self.start(["arrives", "fill"])
        self.stop(t, 0)
        b.fill(b.orders[0])
        b.orders[0]["hidden"] = True
        b.executions_error = RuntimeError("503")
        self.run_to(t, 1, 8)
        self.assertEqual(len(b.requests), 1)             # not even the replacement goes out
        self.assertIn("Live SELL blocked, not held at broker: 7203.T", self.titles())
        self.assertEqual(b.positions[T], 0)

    def test_a_first_send_the_broker_calls_a_known_id_is_looked_for_the_same_way(self):
        # Not a replacement: our own request was taken twice on the way,
        # and the second copy was refused. The order is there and listed.
        b, t = self.start(["work"])
        b.taken.add("kt-1-100")              # the first copy took the id ...
        b.orders.append({"id": "A1", "coid": "kt-1-100", "side": "SELL", "shares": 100,
                         "filled": 0, "fills": [], "status": "Submitted", "session": 1,
                         "ended_in": None, "listed_to_all": False, "hidden": False})
        self.stop(t, 0)                      # ... and ours is refused as its twin
        self.assertIs(t.pending_orders[T]["exists"], True)
        self.tick(t, 1)
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        b.fill(b.orders[0])
        trades = self.tick(t, 2)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual(len(b.requests), 1)


class TheFirstOrderIsWorkingTests(_Twin):
    def test_it_is_followed_once_it_shows_beside_the_row_the_refusal_left(self):
        b, t = self.start(["arrives"])
        self.stop(t, 0)
        first = b.orders[0]
        first["hidden"] = True               # the list lags
        self.run_to(t, 1, 2)                 # given up; the replacement is refused
        self.assertEqual(len(b.requests), 2)
        first["hidden"] = False
        self.tick(t, 3)
        self.assertEqual(sorted(r["status"] for r in b.get_orders()), ["Inactive", "Submitted"])
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        self.assertEqual(self.run_to(t, 4, 30), [])
        b.fill(first)
        trades = self.tick(t, 31)
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 100, 890.0)])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))
        self.assertEqual(len(b.requests), 2)
        self.never_two_at_once(b)

    def test_its_fill_is_booked_from_the_executions_while_the_list_does_not_show_it(self):
        # Before: a refused twin was not told by the shared id, and the
        # first order's fill was never booked.
        b, t = self.start(["arrives"])
        self.stop(t, 0)
        b.orders[0]["hidden"] = True
        b.restart()                          # no row under the id either
        self.run_to(t, 1, 2)
        b.restart()
        self.assertEqual(self.run_to(t, 3, 9), [])
        b.fill(b.orders[0])
        trades = self.run_to(t, 10, 11)
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 100, 890.0)])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))
        self.assertEqual(len(b.requests), 2)

    def test_RESIDUAL_a_working_order_missing_from_a_list_that_shows_the_id(self):
        # What the rule rests on, written down: the list of the session
        # that was refused shows the row the refusal left, and with it any
        # working order under the id. If it did not (not seen, and against
        # what was seen), the first order would be taken as ended and a
        # second SELL would go out beside it.
        b, t = self.start(["arrives", "work"])
        self.stop(t, 0)
        b.orders[0]["hidden"] = True
        self.run_to(t, 1, 6)
        self.assertEqual(len(b.requests), 3)
        self.assertEqual((b.requests[2]["taken"], b.requests[2]["working_beside"]), (True, 1))


class RowsThatAreNotOursTests(_Twin):
    """An order sent under a client order id is only ever a row under that
    id. With the tickers of the order list read right (#81), the match by
    ticker, side and size could take somebody else's order for ours."""

    HAND = {"order_id": "H1", "coid": "", "ticker": T, "side": "SELL", "shares": 100,
            "status": "Submitted", "filled": 0, "remaining": 100, "avg_fill_price": 0.0}

    def test_a_sell_placed_by_hand_is_not_taken_for_the_lost_one(self):
        for coid in ("", "someone-else"):
            with self.subTest(coid=coid):
                b, t = self.start(["lost", "fill"])
                rows = b.get_orders
                b.get_orders = lambda rows=rows, coid=coid: rows() + [dict(self.HAND, coid=coid)]
                self.stop(t, 0)
                self.tick(t, 1)
                self.assertEqual(t.pending_orders[T]["order_id"], "")
                self.assertNotIn("Live SELL order found at the broker: 7203.T", self.titles())

    def test_a_sell_placed_by_hand_does_not_hold_the_replacement_back(self):
        # As before this change, and as the first SELL, which reads no list
        # at all: an order somebody placed by hand is not the bot's
        # business. The lost SELL never arrived; after its looks it is sent
        # again under its id, and the broker takes it.
        b, t = self.start(["lost", "fill"])
        rows = b.get_orders
        b.get_orders = lambda: rows() + [dict(self.HAND)]
        self.stop(t, 0)
        trades = self.run_to(t, 1, 4)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual([r["coid"] for r in b.requests], ["kt-1-100", "kt-1-100"])

    def test_our_own_order_on_a_row_without_the_id(self):
        # Not seen, and against what was seen: a list whose rows do not
        # carry the ids. The first order works and is not found. It is
        # given up after its looks, but the replacement under its id is
        # refused (the id is taken), and from there nothing is sent beside
        # a SELL the list shows alive. Its fill is booked from the
        # executions.
        b, t = self.start(["arrives", "fill"], shares=300)
        self.stop(t, 0)
        first = b.orders[0]
        rows = b.get_orders
        b.get_orders = lambda: [dict(r, coid="") if r["order_id"] == "A1" else r for r in rows()]
        self.assertEqual(self.run_to(t, 1, 30), [])
        self.assertEqual([(r["coid"], r["taken"]) for r in b.requests],
                         [("kt-1-100", True), ("kt-1-100", False)])
        self.assertIs(t.pending_orders[T]["exists"], True)
        self.never_two_at_once(b)
        b.fill(first)
        trades = self.run_to(t, 31, 33)
        self.assertEqual(sum(x["shares"] for x in trades), 300)
        self.assertEqual((t.positions, t.pending_orders, b.positions[T]), ({}, {}, 0))
        self.assertEqual(len(b.requests), 2)

    def test_nor_a_buy(self):
        b, t = self.start(["lost"])
        rows = b.get_orders
        b.get_orders = lambda: rows() + [dict(self.HAND, side="BUY", ticker="6758.T")]
        self.buy(t, 0)
        t.poll_pending_orders(at(1))
        self.assertEqual(t.pending_orders["6758.T"]["order_id"], "")

    def test_an_order_without_a_client_order_id_is_still_looked_for_by_ticker_and_size(self):
        b, t = self.start(["fill"])
        b.place_order = mock.MagicMock(side_effect=OrderOutcomeUnknown("TimeoutError: no answer"))
        rows = b.get_orders
        b.get_orders = lambda: rows() + [dict(self.HAND)]
        self.stop(t, 0)
        self.assertEqual(t.pending_orders[T]["coid"], "")
        t.poll_pending_orders(at(1))
        self.assertEqual(t.pending_orders[T]["order_id"], "H1")


class TwoRequestsUnderTheIdTests(_Twin):
    """The first order, then a replacement that got no answer at all, then a
    third request the broker refuses as a twin: which of the first two is
    at the broker is not known, and nor is its size."""

    def chain(self, plan=("arrives", "lost", "fill"), shares=200):
        b = Seen(list(plan), shares)
        t = self.trader(b, shares=shares)
        b.positions = {T: shares}
        self.stop(t, 0)
        first = b.orders[0]
        return b, t, first

    def refused(self, b, t):
        b.taken.discard("kt-1-100")          # the second request gets no answer at all
        self.run_to(t, 1, 2)
        b.taken.add("kt-1-100")
        self.run_to(t, 3, 4)                 # given up again; the third is refused
        order = t.pending_orders[T]
        self.assertEqual((order.get("coid_shared"), order["exists"]), (True, True))

    def test_fills_under_the_id_keep_it_for_the_day(self):
        # The first order sold 100 and its rest works where no list shows
        # it. The executions show the 100 under the id: they cannot be
        # booked (for an order of which size?), but they say that an order
        # under the id filled, in part at least. No SELL under a new id.
        b, t, first = self.chain()
        b.fill(first, 100)
        first["hidden"] = True
        b.executions_error = RuntimeError("503")
        self.refused(b, t)
        b.executions_error = None
        self.assertEqual(self.run_to(t, 5, 40), [])
        self.assertEqual(len(b.requests), 3)
        self.assertIn(T, t.pending_orders)
        self.assertEqual(t.positions[T].shares, 200)
        self.assertEqual(self.titles().count("Live SELL has fills that cannot be booked: 7203.T"), 1)
        self.never_two_at_once(b)

    def test_with_nothing_under_the_id_it_has_ended(self):
        b, t, first = self.chain()
        b.end(first, "Cancelled")
        first["hidden"] = True
        self.refused(b, t)
        trades = self.run_to(t, 5, 8)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 200)])
        self.assertEqual([r["coid"] for r in b.requests],
                         ["kt-1-100", "kt-1-100", "kt-1-100", "kt-1-400"])
        self.never_two_at_once(b)


class ARowThatChangesItsStatusTests(_Twin):
    """Not seen: the row a refusal leaves showing a working status when it
    is first listed (its order_ccp_status read "Pending Submit"), and
    Inactive from then on."""

    def flickering(self, b):
        real, seen = b.get_orders, set()

        def rows():
            out = []
            for r in real():
                if r["order_id"].startswith("L") and r["order_id"] not in seen:
                    seen.add(r["order_id"])
                    r = dict(r, status="PendingSubmit")
                out.append(r)
            return out
        return rows

    def lost_and_ended(self):
        b, t = self.start(["arrives", "fill"])
        self.stop(t, 0)
        b.end(b.orders[0], "Cancelled")
        b.orders[0]["hidden"] = True
        return b, t

    def test_it_is_taken_for_the_order_and_given_back(self):
        b, t = self.lost_and_ended()
        b.get_orders = self.flickering(b)
        self.run_to(t, 1, 2)
        self.assertEqual(t.pending_orders[T]["order_id"], "")     # refused at 10:02
        self.tick(t, 3)                      # the row shows PendingSubmit: taken for the order
        self.assertEqual(t.pending_orders[T]["order_id"], "L1")
        self.tick(t, 4)                      # Inactive, and its id cannot be read
        order = t.pending_orders[T]
        self.assertEqual((order["order_id"], order["unconfirmed"], order["exists"]), ("", True, True))
        self.assertIn("it may be the row a refused request left", self.out.getvalue())
        self.assertEqual(len(b.requests), 2)
        trades = self.run_to(t, 5, 8)        # the looks, all of them, and then the new SELL
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual(len(b.requests), 3)

    def test_the_size_of_such_a_row_is_not_taken_for_the_orders(self):
        # The first order is for 200, has sold 100 unseen, and its rest
        # works where no list shows it. The row the refusal left is for the
        # 100 the replacement asked for. Taken for the order, it would make
        # the 100 the executions show the whole order: tracking would end
        # and a SELL go out beside the rest. An order whose size is known
        # is not a row of another size.
        b, t = self.start(["arrives", "work"], shares=200)
        self.stop(t, 0)
        first = b.orders[0]
        b.fill(first, 100)
        first["hidden"] = True
        b.executions_error = RuntimeError("503")
        b.get_orders = self.flickering(b)
        self.run_to(t, 1, 4)
        order = t.pending_orders[T]
        self.assertEqual((order["order_id"], order["shares"], order["filled"]), ("", 200, 0))
        b.executions_error = None
        trades = self.run_to(t, 5, 12)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual((t.pending_orders[T]["shares"], t.pending_orders[T]["filled"]), (200, 100))
        self.assertEqual(len(b.requests), 2)
        self.never_two_at_once(b)

    def test_found_is_said_once_however_often_the_row_changes(self):
        b, t = self.lost_and_ended()
        real, n = b.get_orders, [0]

        def rows():
            n[0] += 1
            return [dict(r, status="PendingSubmit" if n[0] % 2 else "Inactive")
                    if r["order_id"].startswith("L") else r for r in real()]
        b.get_orders = rows
        self.run_to(t, 1, 60)
        self.assertEqual(self.titles().count("Live SELL order found at the broker: 7203.T"), 1)
        self.assertEqual(len(b.requests), 2)             # and no new SELL while it keeps changing

    def test_and_the_looks_ask_for_everything_again(self):
        b, t = self.lost_and_ended()
        rows = self.flickering(b)
        b.get_orders = lambda: rows() + [dict(RowsThatAreNotOursTests.HAND)]
        self.assertEqual(self.run_to(t, 1, 30), [])
        self.assertEqual(len(b.requests), 2)             # no SELL beside the one placed by hand

    def test_an_order_with_an_id_from_its_reply_ends_as_it_did(self):
        # Its id is the broker's word, not a row's: Inactive is its end.
        b, t = self.start(["arrives", "work", "fill"])
        self.stop(t, 0)
        b.orders[0]["hidden"] = True
        b.taken.discard("kt-1-100")          # the replacement is taken (the first never arrived, say)
        self.run_to(t, 1, 2)
        order = t.pending_orders[T]
        self.assertEqual((order["order_id"], order["coid_shared"]), ("A2", True))
        self.assertNotIn("adopted", order)
        b.end(b.orders[1], "Inactive")
        b.orders[1]["listed_to_all"] = True
        b.restart()
        trades = self.run_to(t, 3, 5)
        self.assertEqual([x["action"] for x in trades], ["SELL"])


class TheFirstOrderTurnedDownAfterAPartTests(_Twin):
    """The first order is found working beside the row the refusal left and
    followed by the id of its row. It sells a part, and is then turned down
    where its status cannot be read any more. A fill says the row is the
    order, so Inactive is its end, and the rest is sold the same day."""

    def found_working(self):
        b, t = self.start(["arrives", "fill"], shares=200)
        self.stop(t, 0)
        first = b.orders[0]
        first["hidden"] = True
        self.run_to(t, 1, 2)                 # given up; the replacement is refused
        first["hidden"] = False
        self.tick(t, 3)
        order = t.pending_orders[T]
        self.assertEqual((order["order_id"], order["adopted"], order["exists"]), ("A1", True, True))
        return b, t, first

    def turned_down(self, b, first):
        b.end(first, "Inactive")
        first["listed_to_all"] = True
        b.restart()

    def test_the_part_booked_before(self):
        b, t, first = self.found_working()
        b.fill(first, 100)
        trades = self.tick(t, 4)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.turned_down(b, first)
        trades = self.run_to(t, 5, 7)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual((t.positions, t.pending_orders, b.positions[T]), ({}, {}, 0))
        self.assertEqual([r["coid"] for r in b.requests], ["kt-1-100", "kt-1-100", "kt-1-300"])
        self.never_two_at_once(b)

    def test_the_part_seen_only_on_the_row(self):
        b, t, first = self.found_working()
        b.fill(first, 100)
        b.executions_error = RuntimeError("503")
        self.turned_down(b, first)
        trades = self.run_to(t, 4, 7)
        self.assertEqual(sum(x["shares"] for x in trades), 200)
        self.assertEqual((t.positions, t.pending_orders, b.positions[T]), ({}, {}, 0))
        self.never_two_at_once(b)

    def test_without_a_fill_it_goes_back_to_the_looks(self):
        b, t, first = self.found_working()
        self.turned_down(b, first)
        self.tick(t, 4)
        order = t.pending_orders[T]
        self.assertEqual((order["order_id"], order["unconfirmed"]), ("", True))

    def test_the_part_booked_before_and_a_row_that_does_not_show_it(self):
        # What is booked through the row's id is a fill of the order too,
        # whatever the row itself says.
        b, t, first = self.found_working()
        b.fill(first, 100)
        self.assertEqual(sum(x["shares"] for x in self.tick(t, 4)), 100)
        b.rows_show_fills = False
        b.executions_error = RuntimeError("503")
        self.turned_down(b, first)
        trades = self.tick(t, 5)             # ended, not given back; the rest is sold at once
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual((t.positions, t.pending_orders, b.positions[T]), ({}, {}, 0))
        self.assertEqual([r["coid"] for r in b.requests], ["kt-1-100", "kt-1-100", "kt-1-300"])
        self.never_two_at_once(b)

    def test_a_row_without_a_size_is_still_the_order(self):
        # Size 0 is "not given", not another size.
        b, t = self.start(["arrives", "fill"], shares=200)
        self.stop(t, 0)
        first = b.orders[0]
        first["hidden"] = True
        self.run_to(t, 1, 2)
        first["hidden"] = False
        b.rows_have_size = False
        self.tick(t, 3)
        order = t.pending_orders[T]
        self.assertEqual((order["order_id"], order["shares"]), ("A1", 200))

    def test_a_fill_count_that_cannot_be_read_counts_as_a_fill(self):
        for row, filled in (({"filled": 100}, True), ({"filled": "100.0"}, True),
                            ({"filled": "n/a"}, True), ({"filled": object()}, True),
                            ({"filled": 0}, False), ({"filled": "0"}, False),
                            ({"filled": None}, False), ({}, False)):
            with self.subTest(row=str(row)):
                self.assertIs(PaperTrader._row_filled(row), filled)
        b, t, first = self.found_working()
        rows = b.get_orders
        b.get_orders = lambda: [dict(r, filled="n/a") if r["order_id"] == "A1" else r for r in rows()]
        self.turned_down(b, first)
        self.tick(t, 4)
        self.assertNotIn(T, t.pending_orders)            # its end, not a row to give back


class TrackedByTheCodeBeforeTests(_Twin):
    """An order the code before this one tracked, continued by this one
    after a deploy. That code could take the row a refusal left for the
    order: its id on an order that is `exists` and `coid_shared`, and no
    `adopted` mark."""

    def test_a_refusal_row_it_took_for_the_order_is_given_back(self):
        b, t = self.start(["arrives", "work"])
        self.stop(t, 0)
        first = b.orders[0]
        first["hidden"] = True               # working, and no list shows it
        self.run_to(t, 1, 2)                 # given up; the replacement is refused
        order = t.pending_orders[T]
        # As the code before left it: the row's id, the replacement's marks.
        for key in ("unconfirmed", "absent_checks", "looked_at"):
            order.pop(key, None)
        order.update(order_id="L1", coid_shared=True, exists=True)
        self.assertNotIn("adopted", order)
        self.tick(t, 3)
        order = t.pending_orders[T]
        self.assertEqual((order["order_id"], order["unconfirmed"]), ("", True))
        self.assertIn("it may be the row a refused request left", self.out.getvalue())


class WhyNothingIsConcludedTests(_Twin):
    """The alert after 15 minutes names what the list did not give."""

    def waiting(self, rows_more=(), restart=False, flicker=False):
        b, t = self.start(["arrives", "fill"], shares=200)
        self.stop(t, 0)
        first = b.orders[0]
        b.end(first, "Cancelled")
        first["hidden"] = True
        self.run_to(t, 1, 2)
        if restart:
            b.restart()
        rows = b.get_orders
        b.get_orders = lambda: rows() + [dict(r) for r in rows_more]
        self.run_to(t, 3, 20)
        self.assertEqual(len(b.requests), 2)
        (body,) = [body for subject, body in self.alerts()
                   if subject.endswith("Live SELL order cannot be looked for: 7203.T")]
        self.assertIn("the broker said its client order id is taken, and ", body)
        return body

    def test_nothing_under_the_id(self):
        self.assertIn("shows nothing under its client order id, not even the row a refusal leaves",
                      self.waiting(restart=True))

    def test_a_sell_placed_by_hand(self):
        body = self.waiting([dict(RowsThatAreNotOursTests.HAND)])
        self.assertIn("shows another SELL for 7203.T that has not ended, under another client "
                      "order id or none (placed by hand, say): no SELL is sent beside it", body)

    def test_a_row_of_another_size(self):
        body = self.waiting([{"order_id": "Z1", "coid": "kt-1-100", "ticker": T, "side": "SELL",
                              "shares": 300, "status": "Submitted", "filled": 0,
                              "remaining": 300, "avg_fill_price": 0.0}])
        self.assertIn("shows row(s) under its client order id that cannot be taken for the "
                      "order: another size, or more than one that has not ended", body)


class HeldOverNightTests(_Twin):
    """A SELL that reaches the broker after the close is held and works the
    next morning (an order sent seconds before the end, say; the test order
    of 2026-12-21 was taken and held outside trading hours). Its reply was
    lost, and nothing could be looked up that evening."""

    def evening(self):
        b, t = self.start(["arrives", "work"])
        self.stop(t, 329)                    # 15:29; the reply is lost
        b.list_error = RuntimeError("503")   # no list that evening: no look counts
        self.assertEqual(self.run_to(t, 330, 340), [])
        self.assertIs(t.pending_orders[T]["unconfirmed"], True)
        b.list_error = None
        return b, t, b.orders[0]

    def test_found_under_its_id_the_next_morning_it_is_followed(self):
        b, t, first = self.evening()
        self.assertEqual(self.run_to(t, -60, -50, day="2026-12-11"), [])
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        self.assertEqual(len(b.requests), 1)
        b.fill(first)
        trades = self.tick(t, -49, day="2026-12-11")
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))
        self.never_two_at_once(b)

    def test_missing_from_the_first_morning_list_it_is_looked_for_again(self):
        # Issue #84. One list that did not show it used to be enough to
        # give it up the morning after, and the next SELL was an ordinary
        # one under a new id: taken beside the first order (see
        # test_held_overnight for the rest).
        b, t, first = self.evening()
        first["hidden"] = True               # the morning's first list does not have it yet
        self.assertEqual(self.tick(t, -60, day="2026-12-11"), [])
        first["hidden"] = False
        self.assertIs(t.pending_orders[T]["unconfirmed"], True)
        self.assertEqual(len(b.requests), 1)
        self.assertEqual(self.tick(t, -59, day="2026-12-11"), [])
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        self.assertEqual(len(b.requests), 1)
        self.never_two_at_once(b)


class Issue77Tests(_Twin):
    """The first order is for 200, sells 100 unseen, and its rest works.
    The replacement is sized for the 100 the broker still holds."""

    def chain(self):
        b, t = self.start(["arrives"], shares=200)
        self.stop(t, 0)
        first = b.orders[0]
        b.fill(first, 100)
        first["hidden"] = True
        b.executions_error = RuntimeError("503")     # nothing shows at the looks
        self.run_to(t, 1, 2)
        self.assertEqual([(r["shares"], r["coid"]) for r in b.requests],
                         [(200, "kt-1-100"), (100, "kt-1-100")])
        return b, t, first

    def test_the_tracked_order_is_the_first_one_with_its_own_size(self):
        b, t, first = self.chain()
        order = t.pending_orders[T]
        self.assertEqual((order["shares"], order["coid"], order["exists"]), (200, "kt-1-100", True))
        self.assertNotIn("coid_shared", order)

    def test_its_part_is_a_part_and_its_rest_is_followed(self):
        b, t, first = self.chain()
        first["hidden"] = False              # the list shows it now: 200, 100 filled, working
        trades = self.tick(t, 3)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual(t.positions[T].shares, 100)
        self.assertEqual((t.pending_orders[T]["order_id"], t.pending_orders[T]["filled"]), ("A1", 100))
        self.assertEqual(self.run_to(t, 4, 20), [])          # no SELL beside its rest
        b.fill(first)
        trades = self.tick(t, 21)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual((t.positions, t.pending_orders, b.positions[T]), ({}, {}, 0))
        self.assertEqual(len(b.requests), 2)
        self.never_two_at_once(b)

    def test_filled_in_full_by_the_time_it_shows(self):
        b, t, first = self.chain()
        b.fill(first)
        b.executions_error = None
        trades = self.tick(t, 3)
        self.assertEqual(sum(x["shares"] for x in trades), 200)
        self.assertEqual((t.positions, t.pending_orders, b.positions[T]), ({}, {}, 0))
        self.assertEqual(len(b.requests), 2)

    def test_an_order_tracked_for_another_size_takes_the_size_of_the_row(self):
        # Two requests went out under the id before the refusal, so the
        # tracked order keeps the size it was sent for until a row shows.
        b = Seen(["arrives", "lost"], 200)
        t = self.trader(b, shares=200)
        b.positions = {T: 200}
        self.stop(t, 0)
        first = b.orders[0]
        b.fill(first, 100)
        first["hidden"] = True
        b.executions_error = RuntimeError("503")
        b.taken.discard("kt-1-100")          # the second request gets no answer at all
        self.run_to(t, 1, 2)
        b.taken.add("kt-1-100")
        self.run_to(t, 3, 4)                 # given up again; the third is refused
        order = t.pending_orders[T]
        self.assertEqual((order["shares"], order.get("coid_shared"), order["exists"]), (100, True, True))
        first["hidden"] = False
        trades = self.tick(t, 5)
        self.assertIn("is for 200 share(s), not the 100 it was tracked with", self.out.getvalue())
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual((t.pending_orders[T]["shares"], t.pending_orders[T]["filled"]), (200, 100))


class APartOfItFilledTests(_Twin):
    def test_the_rest_is_not_sold_again_by_itself(self):
        # Unchanged: an order of which a part filled is not replaced, even
        # when the list shows that its rest is not working. It stays
        # tracked to the end of the day, and the alert says what to do.
        b, t = self.start(["arrives", "fill"], shares=200)
        self.stop(t, 0)
        first = b.orders[0]
        b.fill(first, 100)
        b.end(first, "Cancelled")
        first["hidden"] = True
        b.executions_error = RuntimeError("503")
        self.run_to(t, 1, 2)                 # given up; the replacement is refused
        b.executions_error = None
        trades = self.run_to(t, 3, 40)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual(len(b.requests), 2)
        self.assertEqual(t.positions[T].shares, 100)
        self.assertIn("Live SELL part filled, its rest not found: 7203.T", self.titles())


class ListedAsEndedTests(_Twin):
    """An order the list shows as ended, whose status cannot be read by its
    id because it ended in another session."""

    def test_a_lost_order_listed_as_cancelled_ends_and_a_new_sell_goes_out(self):
        b, t = self.start(["arrives", "fill"])
        self.stop(t, 0)
        first = b.orders[0]
        b.end(first, "Cancelled")
        first["listed_to_all"] = True
        b.restart()                          # its status now reads "not found"
        reads = b.list_reads
        trades = self.tick(t, 1)             # found, seen ended and sold again in one check ...
        self.assertEqual(b.list_reads, reads + 1)            # ... with one request for the list
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual([r["coid"] for r in b.requests], ["kt-1-100", "kt-1-200"])
        self.assertIn("the broker's order list shows it Cancelled", self.out.getvalue())
        self.assertIn("ended Cancelled with 0/100 shares filled", " ".join(b for _, b in self.alerts()))
        self.assertEqual((t.positions, t.pending_orders, b.positions[T]), ({}, {}, 0))

    def test_an_order_taken_and_turned_down_ends_the_same_way(self):
        for readable in (True, False):
            with self.subTest(status_readable=readable):
                b, t = self.start(["arrives", "fill"])
                self.stop(t, 0)
                first = b.orders[0]
                b.end(first, "Inactive")
                if not readable:
                    first["listed_to_all"] = True
                    b.restart()
                trades = self.run_to(t, 1, 3)
                self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
                self.assertEqual([r["coid"] for r in b.requests], ["kt-1-100", "kt-1-200"])

    def test_a_working_order_with_an_id_that_ends_in_another_session(self):
        # Tracked by its id from the start. It is cancelled at the broker
        # after the session was started again: the status reads "not
        # found" from then on, and the list says what became of it.
        b, t = self.start(["work", "fill"])
        self.stop(t, 0)
        first = b.orders[0]
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        self.assertEqual(self.run_to(t, 1, 5), [])
        b.end(first, "Cancelled")
        first["listed_to_all"] = True
        b.restart()
        trades = self.run_to(t, 6, 8)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual(len(b.requests), 2)
        self.never_two_at_once(b)

    def test_its_part_is_booked_at_the_price_of_the_executions(self):
        b, t = self.start(["work", "fill"], shares=200)
        self.stop(t, 0)
        first = b.orders[0]
        b.fill(first, 100, price=880.0)
        b.end(first, "Cancelled")
        first["listed_to_all"] = True
        b.rows_have_price = False            # the row says 100 filled, and not at what price
        b.restart()
        trades = self.run_to(t, 1, 3)
        self.assertEqual([(x["shares"], x["price"]) for x in trades], [(100, 880.0), (100, 890.0)])
        self.assertNotIn("fill price missing", self.out.getvalue())
        self.assertEqual((t.positions, t.pending_orders, b.positions[T]), ({}, {}, 0))

    def test_a_listed_filled_order_is_left_to_the_executions(self):
        # The row has no price to book at. The executions have.
        b, t = self.start(["work"])
        self.stop(t, 0)
        first = b.orders[0]
        b.fill(first, price=885.0)
        first["listed_to_all"] = True
        b.restart()
        b.executions_error = RuntimeError("503")
        self.assertEqual(self.tick(t, 1), [])
        self.assertIn(T, t.pending_orders)
        b.executions_error = None
        trades = self.run_to(t, 2, 3)
        self.assertEqual([(x["shares"], x["price"]) for x in trades], [(100, 885.0)])

    def test_an_order_found_without_an_id_costs_one_list_request(self):
        # Accepted without an order id, found in the list, status not
        # readable: the row it was found by is the answer, not a second read.
        b, t = self.start(["work", "fill"])
        real = b.place_order
        b.place_order = lambda **kw: dict(real(**kw), order_id="")
        self.stop(t, 0)
        first = b.orders[0]
        b.end(first, "Cancelled")
        first["listed_to_all"] = True
        b.restart()
        reads = b.list_reads
        t.poll_pending_orders(at(1))
        self.assertEqual(b.list_reads, reads + 1)
        self.assertNotIn(T, t.pending_orders)

    def test_the_row_an_order_was_found_by_is_not_saved_with_it(self):
        # An exit on a position whose BUY still works finds the BUY's id in
        # the list in order to cancel it. If the cancel fails, the row must
        # not stay on the order: it is for the poll that found it only.
        b, t = self.start(["fill"])
        order = {"order_id": "", "side": "BUY", "shares": 200, "filled": 100,
                 "filled_value": 100000.0, "signal_price": 1000.0, "submitted_at": at(0),
                 "coid": "kt-1-900"}
        t.pending_orders[T] = order
        b.get_orders = lambda: [{"order_id": "B7", "coid": "kt-1-900", "ticker": T, "side": "BUY",
                                 "shares": 200, "status": "Submitted", "filled": 100,
                                 "remaining": 100, "avg_fill_price": 1000.0}]
        b.cancel_order = mock.MagicMock(side_effect=RuntimeError("cancel: 503"))
        self.assertFalse(t._cancel_working_buy(T, order, "stop_loss", at(1)))
        self.assertEqual(order["order_id"], "B7")
        self.assertNotIn("listed", order)
        saved = json.loads((self.dir / "state.json").read_text())
        self.assertNotIn("listed", saved["pending_orders"][T])

    def test_a_working_row_changes_nothing(self):
        b, t = self.start(["work"])
        self.stop(t, 0)
        with mock.patch.object(b, "get_order_status", side_effect=RuntimeError("timeout")):
            self.assertEqual(self.run_to(t, 1, 5), [])
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        self.assertEqual(len(b.requests), 1)

    def test_the_list_is_asked_at_most_every_half_minute(self):
        b, t = self.start(["work"])
        self.stop(t, 0)
        calls = []
        real = b.get_orders
        b.get_orders = lambda: calls.append(1) or real()
        with mock.patch.object(b, "get_order_status", side_effect=RuntimeError("timeout")):
            for second in (0, 10, 20, 29):
                t.poll_pending_orders(f"2026-12-10 10:01:{second:02d}")
            self.assertEqual(len(calls), 1)
            t.poll_pending_orders("2026-12-10 10:01:31")
            self.assertEqual(len(calls), 2)


class RandomDaysTests(_Twin):
    """Made-up days: the stop is due all day, and the broker takes, loses,
    fills, cancels and turns down orders at random while sessions are
    started again and the order list and the executions fail now and then.
    A working order is always on the list, as it was seen to be. Whatever
    happens, no SELL may be taken beside a working one, nothing may be sold
    that is not held, and the ledger may not book more than the broker sold.
    """

    def day(self, seed):
        rng = random.Random(seed)
        shares = rng.choice([100, 200, 300])
        plan = [rng.choices(["fill", "work", "arrives", "lost"], [3, 2, 4, 2])[0] for _ in range(8)]
        b, t = self.start(plan, shares)
        for minute in range(0, rng.choice([30, 60, 120]) + 1):
            for o in b.working():
                r = rng.random()
                if r < 0.05:
                    b.fill(o, rng.choice([100, o["shares"]]))
                elif r < 0.25:
                    b.end(o, rng.choice(["Cancelled", "Inactive"]))
                    o["listed_to_all"] = rng.random() < 0.5
            if rng.random() < 0.15:
                b.restart()
            b.list_error = RuntimeError("503") if rng.random() < 0.05 else None
            b.executions_error = RuntimeError("503") if rng.random() < 0.10 else None
            self.stop(t, 0) if minute == 0 else self.tick(t, minute)
            self.never_two_at_once(b)
            self.assertGreaterEqual(b.positions[T], 0, "sold more than was held")
        booked = sum(x["shares"] for x in t.trade_log if x.get("action") == "SELL")
        self.assertLessEqual(booked, shares - b.positions[T], "booked more than the broker sold")
        return b.positions[T] == 0 or bool(b.working())

    def test_no_sell_beside_a_working_one_and_nothing_booked_twice(self):
        done = 0
        for seed in range(200):
            with self.subTest(seed=seed):
                done += self.day(seed)
        # Not a promise, a tripwire: with this mix the position is sold, or
        # an order for it is working, at the end of 182 of these 200 days.
        # With the code before it was 159.
        self.assertGreaterEqual(done, 175)


class RowUnderTheIdTests(unittest.TestCase):
    @staticmethod
    def rows(*statuses):
        return [{"order_id": str(i), "status": s} for i, s in enumerate(statuses, 1)]

    def pick(self, statuses, **order):
        row = PaperTrader._row_under_coid(self.rows(*statuses), order)
        return row and row["order_id"]

    def test_which_row_is_the_order(self):
        for statuses, order, want in (
                (["Submitted"], {}, "1"),
                (["Inactive", "PreSubmitted"], {}, "2"),
                (["Inactive", "Submitted", "Inactive"], {"exists": True}, "2"),
                (["Submitted", "PreSubmitted"], {}, None),          # two working: no answer
                (["Cancelled"], {"exists": True}, "1"),
                (["Inactive", "Filled"], {"exists": True}, "2"),
                (["Cancelled", "Filled"], {}, None),
                (["PendingCancel", "Inactive"], {"coid_shared": True}, "1"),
                (["Inactive"], {}, "1"),                            # taken, then turned down
                (["Inactive"], {"exists": True}, None),             # what a refusal left
                (["Inactive"], {"coid_shared": True}, None),
                (["Inactive", "Inactive"], {}, None),
                (["inactive", "SUBMITTED"], {"exists": True}, "2")):
            with self.subTest(statuses=statuses, order=order):
                self.assertEqual(self.pick(statuses, **order), want)


class OrderRowTickerTests(unittest.TestCase):
    """Issue #81: the rows of the order list give their currency as cashCcy."""

    ROW = {"acct": "X", "cashCcy": "JPY", "conid": 15126, "conidex": "15126",
           "description1": "7203", "filledQuantity": 0.0, "listingExchange": "TSEJ",
           "orderDesc": "Buy 100 Limit 1000.00, Day", "orderId": 21, "orderType": "Limit",
           "order_ccp_status": "Submitted", "order_ref": "kt-15126-100", "origOrderType": "LIMIT",
           "price": "1000.00", "remainingQuantity": 100.0, "secType": "STK", "side": "BUY",
           "sizeAndFills": "0/100", "status": "PreSubmitted", "ticker": "7203",
           "timeInForce": "CLOSE", "totalSize": 100.0}

    def setUp(self):
        p = mock.patch.dict(sys.modules, {"ibind": mock.MagicMock()})
        p.start()
        self.addCleanup(p.stop)

    def adapter(self, *rows):
        b = ibkr_webapi.IBKRWebAPIBroker(account_id="U0", paper=False)
        client = mock.MagicMock()
        client.live_orders.return_value = SimpleNamespace(data={"orders": list(rows)})
        b._client = client
        return b

    def test_a_row_as_the_broker_gives_it(self):
        (r,) = self.adapter(self.ROW).get_orders()
        self.assertEqual((r["ticker"], r["coid"], r["side"], r["shares"], r["status"], r["remaining"]),
                         ("7203.T", "kt-15126-100", "BUY", 100, "PreSubmitted", 100))

    def test_by_the_contract_id_when_this_adapter_resolved_it(self):
        b = self.adapter(dict(self.ROW, ticker="TOYOTA MOTOR", cashCcy=""))
        b._conid_cache["7203.T"] = 15126
        self.assertEqual(b.get_orders()[0]["ticker"], "7203.T")

    def test_other_currencies_and_position_rows_are_read_as_before(self):
        b = self.adapter(dict(self.ROW, ticker="AAPL", cashCcy="USD"))
        self.assertEqual(b.get_orders()[0]["ticker"], "AAPL")
        f = ibkr_webapi.IBKRWebAPIBroker._ticker_from_position
        self.assertEqual(f({"contractDesc": "7203", "currency": "JPY"}), "7203.T")
        self.assertEqual(f({"contractDesc": "AAPL", "currency": "USD", "cashCcy": "JPY"}), "AAPL")
        self.assertEqual(f({"description": "7203", "baseCurrency": "JPY"}), "7203.T")

    def test_the_budget_reserves_a_buy_working_at_the_broker(self):
        # Through the adapter's rows: before, the reserve was always zero.
        import tempfile
        b = self.adapter(dict(self.ROW, order_ref="kt-15126-100"))
        b.place_order = lambda **kw: {"order_id": "21", "status": "PreSubmitted", "filled_shares": 0,
                                      "avg_fill_price": 0.0, "coid": "kt-15126-100"}
        b.get_account_summary = lambda: {"AvailableFunds": 400000.0}
        b.get_positions = lambda fresh=False: []
        with tempfile.TemporaryDirectory() as tmp:
            t = PaperTrader({"initial_capital": 1000000, "commission_rate": 0.00088,
                             "commission_min": 88, "position_size_pct": 0.1, "max_positions": 3,
                             "shares_per_lot": 100, "reentry_cooldown_days": 0},
                            state_dir=Path(tmp), live_broker=b, notify=mock.MagicMock())
            t.process_signal("7203.T", "Toyota", "BUY", 4, 1000.0, [], at(0),
                             current_prices={"7203.T": 1000.0})
            self.assertEqual(t.pending_orders["7203.T"]["side"], "BUY")
            reserve = 100 * 1000.0 * (1 + t.live_buy_price_buffer_pct)
            self.assertAlmostEqual(t._live_buy_budget(), 400000.0 - reserve)


if __name__ == "__main__":
    unittest.main()
