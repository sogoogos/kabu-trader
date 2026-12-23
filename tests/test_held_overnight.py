"""An order whose reply was lost is not given up on one list the morning after.

Regression for issue #84. A SELL that reaches the broker after the close is
held there and works in the next session. If its reply was lost and it could
not be looked up that evening, one order list that did not show it the next
morning was enough to give it up, and the SELL that followed was an ordinary
one under a new client order id: the broker could not refuse that one as a
twin, and took it beside the first order. The same end by two more ways: the
order given up in the evening (what the next SELL replaces was dropped when
the day changed), and a restart of the monitor in between (it was kept in
memory only).

Now: while the market is closed nothing is given up (the monitor goes on
polling at night, and the date changes at midnight). In the session of a day
after its own, such an order is looked for as on its own day, from the first
look, and never with fewer than two looks half a minute apart. The SELL
after it is its replacement, sized by an uncached read and sent under the
same client order id, whichever way the order was given up. What the next
SELL replaces is saved with the ledger and holds through the first trading
day after its own.

No network: the brokers are the fakes of test_twin_refusal and
test_executions_lookup.
"""

import json
import sys
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))

from kabu_trader.paper_trader import PaperTrader, _RESEND_KEEP_DAYS  # noqa: E402
from test_executions_lookup import (  # noqa: E402
    CFG, Broker, ListOnlyBroker, _Case, at, fill, lost)
from test_twin_refusal import T, _Twin  # noqa: E402

DAY = "2026-12-10"           # a Thursday
NEXT = "2026-12-11"
CLOSED = "market closed (outside trading hours)"


def sec(clock, day=NEXT):
    return f"{day} {clock}"


class _Night(_Twin):
    """The stop fires at 15:29, the reply is lost, and the order reaches the
    broker (`plan` "arrives") or does not ("lost"). Nothing goes out after
    the close: the order gate of the monitor holds every order back."""

    def lost_at_the_close(self, plan=("arrives", "work")):
        b, t = self.start(list(plan))
        self.gate = None
        t._order_gate = lambda side: self.gate
        self.stop(t, 329)                    # 15:29; the reply is lost
        self.gate = CLOSED
        self.assertIs(t.pending_orders[T]["unconfirmed"], True)
        return b, t, (b.orders[0] if b.orders else None)

    def morning(self):
        self.gate = None

    def restarted(self, t, b):
        again = PaperTrader(dict(CFG), state_dir=self.dir, live_broker=b, notify=self.notify)
        again._order_gate = lambda side: self.gate
        return again

    def saved(self):
        return json.loads((self.dir / "state.json").read_text())

    def coids(self, b):
        return [(r["coid"], r["taken"]) for r in b.requests]


class NotLookedUpThatEveningTests(_Night):
    """No list could be read that evening, so no look counted."""

    def evening(self, plan=("arrives", "work")):
        b, t, first = self.lost_at_the_close(plan)
        b.list_error = RuntimeError("503")
        self.assertEqual(self.run_to(t, 330, 340), [])
        b.list_error = None
        self.morning()
        return b, t, first

    def test_missing_from_the_first_list_only_it_is_found_by_the_second_look(self):
        b, t, first = self.evening()
        first["hidden"] = True
        self.assertEqual(self.tick(t, -60, day=NEXT), [])
        order = t.pending_orders[T]
        self.assertEqual((order["unconfirmed"], order["absent_checks"], order["late"]),
                         (True, 1, NEXT))
        self.assertIn("is not in the broker's order list (look 1/2)", self.out.getvalue())
        first["hidden"] = False
        self.assertEqual(self.tick(t, -59, day=NEXT), [])
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        self.assertEqual(self.coids(b), [("kt-1-100", True)])
        b.fill(first)
        trades = self.tick(t, -58, day=NEXT)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual((t.positions, t.pending_orders, t._resend), ({}, {}, {}))
        self.never_two_at_once(b)
        self.assertNotIn("Live SELL order status unknown: 7203.T", self.titles())

    def test_missing_from_both_looks_its_replacement_is_refused_and_it_is_followed(self):
        # The second line of defence: the SELL after it carries its id.
        b, t, first = self.evening()
        first["hidden"] = True
        self.assertEqual(self.run_to(t, -60, -59, day=NEXT), [])
        self.assertEqual(self.coids(b), [("kt-1-100", True), ("kt-1-100", False)])
        order = t.pending_orders[T]
        self.assertEqual((order["unconfirmed"], order["exists"], order["shares"]), (True, True, 100))
        self.assertEqual(self.titles()[-2:], [
            "Live SELL was not placed, sending again: 7203.T",
            "Live SELL reached the broker, looking for it: 7203.T"])
        self.assertIn("the SELL sent 2026-12-10 15:29:00 whose reply was lost is not in the "
                      "broker's order list (2 look(s))", self.alerts()[-2][1])
        first["hidden"] = False
        self.assertEqual(self.tick(t, -58, day=NEXT), [])
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        b.fill(first)
        trades = self.tick(t, -57, day=NEXT)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual(len(b.requests), 2)
        self.never_two_at_once(b)

    def test_two_looks_in_the_same_half_minute_are_one(self):
        # A full cycle polls twice within seconds.
        b, t, first = self.evening()
        first["hidden"] = True
        for clock in ("09:00:00", "09:00:05", "09:00:29"):
            t.poll_pending_orders(sec(clock))
            t.check_stop_loss_take_profit({T: 900.0}, sec(clock))
        self.assertEqual(t.pending_orders[T]["absent_checks"], 1)
        self.assertEqual(len(b.requests), 1)
        t.poll_pending_orders(sec("09:00:30"))
        self.assertNotIn(T, t.pending_orders)            # the second look: given up
        self.assertEqual(t._resend[T]["coid"], "kt-1-100")

    def test_never_fewer_than_two_looks_whatever_the_setting(self):
        b, t, first = self.lost_at_the_close()
        t.unconfirmed_order_checks = 1
        b.list_error = RuntimeError("503")
        self.run_to(t, 330, 332)
        b.list_error = None
        self.morning()
        first["hidden"] = True
        self.assertEqual(self.tick(t, -60, day=NEXT), [])
        self.assertIn(T, t.pending_orders)
        self.assertEqual(len(b.requests), 1)

    def test_three_looks_if_the_setting_says_so(self):
        b, t, first = self.lost_at_the_close()
        t.unconfirmed_order_checks = 3
        self.morning()
        first["hidden"] = True
        self.run_to(t, -60, -59, day=NEXT)
        self.assertEqual((t.pending_orders[T]["absent_checks"], len(b.requests)), (2, 1))
        self.tick(t, -58, day=NEXT)
        self.assertEqual(len(b.requests), 2)

    def test_an_order_that_never_arrived_is_sent_again_under_its_id(self):
        b, t, _ = self.evening(plan=("lost", "fill"))
        self.assertEqual(self.tick(t, -60, day=NEXT), [])
        trades = self.tick(t, -59, day=NEXT)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual(self.coids(b), [("kt-1-100", False), ("kt-1-100", True)])
        self.assertEqual((t.positions, t.pending_orders, t._resend), ({}, {}, {}))

    def test_filled_overnight_it_is_booked_from_the_executions(self):
        b, t, first = self.evening()
        b.fill(first, price=880.0)
        b.restart()                          # the morning's session does not list it
        trades = self.tick(t, -60, day=NEXT)
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 100, 880.0)])
        self.assertEqual(len(b.requests), 1)
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))

    def test_the_list_cannot_be_read_the_next_morning_either(self):
        # Three polls without a list give it up, as before. The SELL after
        # that is its replacement all the same.
        b, t, first = self.evening()
        b.list_error = RuntimeError("503")
        self.assertEqual(self.run_to(t, -60, -59, day=NEXT), [])
        self.assertEqual((t.pending_orders[T]["check_failures"], len(b.requests)), (2, 1))
        self.tick(t, -58, day=NEXT)
        subject, body = next(a for a in reversed(self.alerts())
                             if "status unknown" in a[0])
        self.assertEqual(subject, "[kabu-trader] Live SELL order status unknown: 7203.T")
        self.assertIn("The next SELL for 7203.T is sent as its replacement: for what an "
                      "uncached read shows the broker holds and under the same client order "
                      "id, so the broker refuses it if this order is there after all.", body)
        self.assertEqual(self.coids(b), [("kt-1-100", True), ("kt-1-100", False)])
        self.assertIs(t.pending_orders[T]["exists"], True)
        b.list_error = None
        self.assertEqual(self.tick(t, -57, day=NEXT), [])
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        self.never_two_at_once(b)

    def test_a_list_that_fails_once_does_not_cut_the_looks_short(self):
        # The look fails to read the list, and the read right after it in
        # the same poll (_resolve_past_day) works and does not show the
        # order: that is no look.
        b, t, first = self.evening()
        first["hidden"] = True
        reads = {"n": 0}
        inner = b.get_orders

        def flaky():
            reads["n"] += 1
            if reads["n"] == 1:
                raise RuntimeError("503")
            return inner()
        b.get_orders = flaky
        t.poll_pending_orders(sec("09:00:00"))
        self.assertIn(T, t.pending_orders)
        self.assertEqual(t.pending_orders[T]["absent_checks"], 0)
        self.assertEqual(t._resend, {})

    def test_found_the_next_morning_and_ended_in_another_session_it_is_let_go(self):
        # Once it has its id it is an order of an earlier day like any
        # other: a list that does not show it ends the tracking.
        b, t, first = self.evening()
        first["hidden"] = True
        self.tick(t, -60, day=NEXT)
        first["hidden"] = False
        self.tick(t, -59, day=NEXT)
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        b.end(first)
        b.restart()                          # the new session does not list it
        trades = self.run_to(t, -58, -57, day=NEXT)
        self.assertNotIn(T, [k for k, o in t.pending_orders.items() if o.get("order_id") == "A1"])
        self.assertIn("Live SELL order status unknown: 7203.T", self.titles())
        self.assertNotIn("is sent as its replacement", self.alerts()[
            self.titles().index("Live SELL order status unknown: 7203.T")][1])
        self.assertEqual(self.coids(b), [("kt-1-100", True), ("kt-1-200", True)])
        self.never_two_at_once(b)
        del trades

    def test_looked_for_again_two_days_later(self):
        # Never polled on the day in between (the monitor was down).
        b, t, first = self.evening()
        first["hidden"] = True
        self.tick(t, -60, day=NEXT)
        self.assertEqual(t.pending_orders[T]["late"], NEXT)
        self.tick(t, -60, day="2026-12-14")
        order = t.pending_orders[T]
        self.assertEqual((order["late"], order["absent_checks"]), ("2026-12-14", 1))
        self.assertEqual(len(b.requests), 1)


class WhileTheMarketIsClosedTests(_Night):
    """The monitor goes on polling the tracked orders after the close, and
    the date changes at midnight. Nothing can be sent then, so nothing is
    given up: the looks are for the session."""

    def night(self, t, days=(DAY, NEXT)):
        """Polls and exit checks through the evening and past midnight."""
        trades = self.run_to(t, 330, 360, day=days[0])               # 15:30 to 16:00
        for clock in ("00:00:00", "00:00:40", "00:01:20", "00:06:00", "08:59:00"):
            for day in days[1:]:
                trades += t.poll_pending_orders(sec(clock, day))
                trades += t.check_stop_loss_take_profit({T: 900.0}, sec(clock, day))
        return trades

    def test_a_list_that_does_not_show_it_at_night_gives_nothing_up(self):
        # The looks of "the day after" used to be spent at 00:00 and 00:01.
        b, t, first = self.lost_at_the_close()
        first["hidden"] = True
        self.assertEqual(self.night(t), [])
        order = t.pending_orders[T]
        self.assertEqual((order["unconfirmed"], order["absent_checks"], order["late"]),
                         (True, 0, NEXT))
        self.assertEqual((len(b.requests), t._resend), (1, {}))
        self.assertEqual(self.titles(), ["Live SELL not confirmed: 7203.T"])
        # One list read per poll at night, not two (the list allows one
        # request in five seconds).
        reads = b.list_reads
        t.poll_pending_orders(sec("08:59:30"))
        self.assertEqual(b.list_reads, reads + 1)
        # The session: the first list still does not have it, the second does.
        self.morning()
        self.assertEqual(self.tick(t, -60, day=NEXT), [])
        self.assertEqual(t.pending_orders[T]["absent_checks"], 1)
        first["hidden"] = False
        self.assertEqual(self.tick(t, -59, day=NEXT), [])
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        self.assertEqual(len(b.requests), 1)
        self.never_two_at_once(b)

    def test_a_list_that_cannot_be_read_at_night_gives_nothing_up(self):
        # Three checks without a list used to give up an order of an
        # earlier day, whatever the hour.
        b, t, first = self.lost_at_the_close()
        b.list_error = RuntimeError("503")
        self.assertEqual(self.night(t), [])
        order = t.pending_orders[T]
        self.assertEqual((order["unconfirmed"], order.get("check_failures", 0)), (True, 0))
        self.assertEqual((len(b.requests), t._resend), (1, {}))
        self.assertEqual(self.titles(), ["Live SELL not confirmed: 7203.T"])   # no alert at night
        b.list_error = None
        self.morning()
        self.assertEqual(self.tick(t, -60, day=NEXT), [])
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")

    def test_over_a_weekend_the_looks_are_those_of_monday(self):
        b, t = self.start(["arrives", "work"])
        self.gate = None
        t._order_gate = lambda side: self.gate
        self.stop(t, 329, day="2026-12-11")                  # Friday 15:29
        self.gate = CLOSED
        first = b.orders[0]
        first["hidden"] = True
        self.assertEqual(self.night(t, days=("2026-12-11", "2026-12-12", "2026-12-13",
                                             "2026-12-14")), [])
        order = t.pending_orders[T]
        self.assertEqual((order["absent_checks"], order["late"]), (0, "2026-12-14"))
        self.assertEqual(len(b.requests), 1)
        self.morning()                                       # Monday 09:00
        self.tick(t, -60, day="2026-12-14")
        first["hidden"] = False
        self.tick(t, -59, day="2026-12-14")
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        self.assertEqual(len(b.requests), 1)
        self.never_two_at_once(b)

    def test_found_at_night_it_is_followed(self):
        b, t, first = self.lost_at_the_close()
        self.assertEqual(self.night(t), [])
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        self.assertIn("Live SELL order found at the broker: 7203.T", self.titles())
        self.morning()
        b.fill(first)
        trades = self.tick(t, -60, day=NEXT)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual(len(b.requests), 1)

    def test_a_fill_the_executions_show_at_night_is_booked(self):
        b, t, first = self.lost_at_the_close()
        b.fill(first, price=880.0)           # in the closing auction, say
        b.restart()
        trades = self.night(t)
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("SELL", 100, 880.0)])
        self.assertEqual((t.positions, t.pending_orders), ({}, {}))

    def test_on_its_own_day_nothing_is_given_up_after_the_close_either(self):
        b, t, first = self.lost_at_the_close()
        first["hidden"] = True
        self.assertEqual(self.run_to(t, 330, 400), [])
        self.assertEqual((t.pending_orders[T]["absent_checks"], t._resend), (0, {}))
        self.assertEqual(len(b.requests), 1)

    def test_an_order_the_broker_called_taken_waits_for_the_session_as_well(self):
        # Refused as a twin in the session, tracked for the day, and not
        # given up at night although the list then shows the row.
        b, t = self.start(["arrives", "fill"])
        self.gate = None
        t._order_gate = lambda side: self.gate
        self.stop(t, 300)
        first = b.orders[0]
        b.end(first)
        first["hidden"] = True
        self.run_to(t, 301, 302)             # given up, sent again, refused
        self.assertIs(t.pending_orders[T]["exists"], True)
        self.gate = CLOSED
        self.assertEqual(self.night(t), [])
        self.assertIn(T, t.pending_orders)
        self.assertEqual((len(b.requests), t._resend), (2, {}))

    def test_a_gate_that_cannot_say_counts_as_open(self):
        # As for sending: a session check that fails does not hold orders.
        b, t, first = self.lost_at_the_close()
        first["hidden"] = True

        def broken(side):
            raise RuntimeError("calendar")
        t._order_gate = broken
        self.run_to(t, 330, 331)
        self.assertEqual(len(b.requests), 2)                 # given up after two looks, sent again
        self.assertEqual(b.requests[1]["coid"], "kt-1-100")
        self.never_two_at_once(b)

    def test_the_lunch_break_is_not_closed(self):
        # BUYs are held then, exits are not: the looks count.
        b, t, first = self.lost_at_the_close()
        first["hidden"] = True
        t._order_gate = lambda side: "lunch break" if side.upper() == "BUY" else None
        self.run_to(t, 330, 331)
        self.assertEqual([r["coid"] for r in b.requests], ["kt-1-100", "kt-1-100"])

    def test_without_a_gate_the_looks_count_at_any_hour(self):
        b, t = self.start(["arrives", "work"])
        self.stop(t, 329)
        b.orders[0]["hidden"] = True
        self.run_to(t, 330, 331)
        self.assertEqual([r["coid"] for r in b.requests], ["kt-1-100", "kt-1-100"])


class GivenUpInItsSessionTests(_Night):
    """Given up while the market was open, and its replacement did not go
    out that day (here: the close came between the last look and the exit
    check). The entry is what stands between the next SELL and a twin."""

    ENTRY = {T: {"coid": "kt-1-100", "day": DAY,
                 "first": {"shares": 100, "signal_price": 900.0}}}

    def given_up(self, plan=("arrives", "work")):
        b, t = self.start(list(plan))
        self.gate = None
        t._order_gate = lambda side: self.gate
        self.stop(t, 327)                    # 15:27; the reply is lost
        first = b.orders[0]
        first["hidden"] = True
        self.assertEqual(self.tick(t, 328), [])
        self.assertEqual(t.poll_pending_orders(at(329)), [])         # the second look
        self.assertEqual(t.pending_orders, {})
        self.gate = CLOSED
        self.assertEqual(self.stop(t, 330), [])                      # held back by the gate
        first["hidden"] = False
        self.assertEqual(len(b.requests), 1)
        self.assertEqual(t._resend, self.ENTRY)
        return b, t, first

    def test_the_next_morning_the_sell_is_still_its_replacement(self):
        # It used to be an ordinary SELL the next day, taken beside an
        # order that was held overnight.
        b, t, first = self.given_up()
        self.morning()
        self.assertEqual(self.tick(t, -60, day=NEXT), [])
        self.assertEqual(self.coids(b), [("kt-1-100", True), ("kt-1-100", False)])
        self.assertEqual(self.tick(t, -59, day=NEXT), [])
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")      # the first order, followed
        b.fill(first)
        trades = self.tick(t, -58, day=NEXT)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.never_two_at_once(b)

    def test_it_is_on_disk_and_a_restart_keeps_it(self):
        b, t, first = self.given_up()
        self.assertEqual(self.saved()["resend"], self.ENTRY)
        t = self.restarted(t, b)
        self.assertEqual(t._resend, self.ENTRY)
        self.morning()
        self.tick(t, -60, day=NEXT)
        self.assertEqual(self.coids(b), [("kt-1-100", True), ("kt-1-100", False)])
        self.never_two_at_once(b)
        # Used up: the ledger is written as it always was.
        self.assertNotIn("resend", self.saved())

    def test_a_restart_the_same_day_keeps_it_too(self):
        # It lived in memory only: after a restart the next SELL was an
        # ordinary one.
        b, t, first = self.given_up()
        t = self.restarted(t, b)
        self.morning()                       # say the gate was wrong about the close
        self.tick(t, 334)
        self.assertEqual(self.coids(b), [("kt-1-100", True), ("kt-1-100", False)])

    def test_the_order_had_ended_a_new_sell_follows_the_refusal(self):
        # The id is still taken, so the replacement is refused; the row
        # that leaves makes the looks after it count (as since #83), and
        # the new SELL goes out under a new id.
        b, t, first = self.given_up(plan=("arrives", "fill"))
        self.morning()
        b.end(first)
        first["hidden"] = True
        trades = self.run_to(t, -60, -55, day=NEXT)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual(self.coids(b), [("kt-1-100", True), ("kt-1-100", False),
                                         ("kt-1-300", True)])
        self.assertEqual((t.positions, t._resend), ({}, {}))
        self.assertNotIn("resend", self.saved())
        self.never_two_at_once(b)

    def test_once_a_session_has_passed_the_sell_is_an_order_of_its_own(self):
        # The order could only be held for the session after its own.
        # After that its id protects nothing, and if it is still taken a
        # stop would be refused first: minutes later, or not that day.
        b, t, first = self.given_up(plan=("arrives", "fill"))
        b.end(first)                         # it ended; its id stays taken
        self.morning()
        trades = self.tick(t, -60, day="2026-12-14")         # Monday; Friday's session has passed
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual(self.coids(b), [("kt-1-100", True), ("kt-1-200", True)])
        self.assertEqual(t._resend, {})

    def test_reset_forgets_it(self):
        b, t, first = self.given_up()
        t.reset()
        self.assertEqual(t._resend, {})
        self.assertNotIn("resend", self.saved())


class AnAdapterWithoutClientOrderIdsTests(_Case):
    """Nothing to refuse a twin by; the replacement is still sized by the
    uncached read, on the day the order is given up."""

    def test_the_entry_is_of_the_day_it_was_given_up(self):
        b = ListOnlyBroker(place=lost(""))
        t = self.trader(b)
        self.stop(t, 329)
        t.poll_pending_orders(at(-60, NEXT))
        self.assertIn("7203.T", t.pending_orders)
        t.poll_pending_orders(at(-59, NEXT))
        self.assertEqual(t.pending_orders, {})
        self.assertEqual(t._resend, {"7203.T": {"coid": "", "day": NEXT, "first": None}})
        self.assertIs(t._resend_holds(t._resend["7203.T"], at(-58, NEXT)), True)


class ALedgerWithoutSuchAnEntryTests(_Case):
    def test_it_is_written_without_the_key(self):
        b = Broker()
        t = self.trader(b)
        t._save()
        self.assertNotIn("resend", json.loads((self.dir / "state.json").read_text()))
        self.assertEqual(len(self.stop(t, 0)), 1)
        self.assertNotIn("resend", json.loads((self.dir / "state.json").read_text()))

    def test_an_entry_for_a_ticker_that_is_not_held_is_not_written(self):
        b = Broker()
        t = self.trader(b)
        t._resend["6758.T"] = {"coid": "kt-9-900", "day": "2026-12-10", "first": None}
        t._save()
        self.assertNotIn("resend", json.loads((self.dir / "state.json").read_text()))
        t._resend["7203.T"] = {"coid": "kt-1-100", "day": "2026-12-10", "first": None}
        t._save()
        self.assertEqual(list(json.loads((self.dir / "state.json").read_text())["resend"]),
                         ["7203.T"])

    def test_a_ledger_of_the_code_before_loads(self):
        b = Broker()
        t = self.trader(b)
        t._save()
        again = PaperTrader(dict(CFG), state_dir=self.dir, live_broker=b)
        self.assertEqual(again._resend, {})
        self.assertIn("7203.T", again.positions)


class WhatIsReadBackTests(_Case):
    GOOD = {"coid": "kt-1-100", "day": "2026-12-10",
            "first": {"shares": 100, "signal_price": 900.0}}

    def load(self, resend):
        b = Broker()
        t = self.trader(b)
        t._save()
        path = self.dir / "state.json"
        state = json.loads(path.read_text())
        state["resend"] = resend
        path.write_text(json.dumps(state))
        return PaperTrader(dict(CFG), state_dir=self.dir, live_broker=b)

    def test_an_entry_as_it_was_written(self):
        for entry in (self.GOOD, {"coid": "", "day": "2026-12-10", "first": None},
                      {"coid": "kt-1-100", "day": "2026-12-10", "first": None}):
            with self.subTest(entry=entry):
                self.assertEqual(self.load({"7203.T": entry})._resend, {"7203.T": entry})

    def test_a_ticker_that_is_not_held_has_none(self):
        t = self.load({"7203.T": self.GOOD, "6758.T": self.GOOD})
        self.assertEqual(list(t._resend), ["7203.T"])

    def test_anything_else_is_left_out_and_the_ledger_still_loads(self):
        for bad in ([], "x", 5, None, {"7203.T": None}, {"7203.T": []},
                    {"7203.T": {"coid": None, "day": "2026-12-10", "first": None}},
                    {"7203.T": {"coid": "kt-1-100", "first": None}},
                    {"7203.T": {"coid": "kt-1-100", "day": 20261210, "first": None}},
                    {"7203.T": dict(self.GOOD, first={"shares": 100})},
                    {"7203.T": dict(self.GOOD, first={"shares": "x", "signal_price": 900.0})},
                    {"7203.T": dict(self.GOOD, first={"shares": 0, "signal_price": 900.0})},
                    {"7203.T": dict(self.GOOD, first=[100, 900.0])}):
            with self.subTest(bad=bad):
                t = self.load(bad)
                self.assertEqual(t._resend, {})
                self.assertIn("7203.T", t.positions)
                self.assertIsNone(t.ledger_recovery)

    def test_numbers_are_read_as_numbers_and_what_else_is_there_is_dropped(self):
        t = self.load({"7203.T": {"coid": "kt-1-100", "day": "2026-12-10", "more": 1,
                                  "first": {"shares": "100", "signal_price": "900", "x": 2}}})
        self.assertEqual(t._resend, {"7203.T": self.GOOD})

    def holds(self, entry_day, calendar=None, coid="kt-1-100"):
        """The days, from the entry's own on, on which it still holds."""
        t = self.trader(Broker())
        t._trading_day = calendar
        entry = {"coid": coid, "day": entry_day, "first": None}
        first = date.fromisoformat(entry_day)
        days = [date.fromordinal(first.toordinal() + n) for n in range(-1, 15)]
        return [d.isoformat()[5:] for d in days if t._resend_holds(entry, f"{d} 09:00:00")]

    def test_it_holds_through_the_first_trading_day_after_its_own(self):
        # Without a calendar every weekday is a trading day.
        self.assertEqual(self.holds("2026-12-10"), ["12-10", "12-11"])           # Thursday
        self.assertEqual(self.holds("2026-12-11"),                               # Friday
                         ["12-11", "12-12", "12-13", "12-14"])
        self.assertEqual(self.holds("2026-12-12"), ["12-12", "12-13", "12-14"])  # a Saturday

    def test_the_exchange_calendar_decides_what_a_trading_day_is(self):
        from kabu_trader.market_calendar import is_trading_day

        def jp(day):
            return is_trading_day("JP", day)
        # The year-end break: 12-31 to 01-03 are closed, 01-04 is a Monday.
        self.assertEqual(self.holds("2026-12-30", jp),
                         ["12-30", "12-31", "01-01", "01-02", "01-03", "01-04"])
        self.assertEqual(self.holds("2026-12-10", jp), ["12-10", "12-11"])

    def test_never_longer_than_the_cap(self):
        self.assertEqual(_RESEND_KEEP_DAYS, 10)
        never = self.holds("2026-12-10", lambda day: False)
        self.assertEqual((never[0], never[-1], len(never)), ("12-10", "12-20", 11))

    def test_a_calendar_that_fails_is_read_as_weekdays(self):
        def broken(day):
            raise RuntimeError("no calendar")
        self.assertEqual(self.holds("2026-12-11", broken),
                         ["12-11", "12-12", "12-13", "12-14"])

    def test_an_entry_without_an_id_holds_for_its_own_day(self):
        self.assertEqual(self.holds("2026-12-11", coid=""), ["12-11"])

    def test_dates_that_cannot_be_read_hold_nothing(self):
        t = self.trader(Broker())
        self.assertIs(t._resend_holds({"coid": "kt-1-100", "day": None}, "2026-12-11 09:00:00"),
                      False)
        self.assertIs(t._resend_holds({"coid": "kt-1-100", "day": "2026-12-10"},
                                      "garbage"), False)
        self.assertIs(t._resend_holds({"coid": "kt-1-100", "day": "soon"},
                                      "2026-12-11 09:00:00"), False)


class ABuyHeldOverNightTests(_Case):
    """A BUY is never sent again, but one that is given up while it works
    fills into shares without a stop."""

    ROW = {"order_id": "4", "coid": "kt-2-200", "ticker": "6758.T", "side": "BUY",
           "shares": 100, "status": "Submitted", "filled": 0, "remaining": 100,
           "avg_fill_price": 0.0}

    def lost_buy(self, broker=Broker):
        b = broker(positions={}, place=lost("kt-2-200"))
        t = self.trader(b, held=False)
        self.buy(t, 0)
        return b, t

    def test_missing_from_the_first_morning_list_it_is_found_by_the_second_look(self):
        b, t = self.lost_buy()
        self.assertEqual(t.poll_pending_orders(at(-60, NEXT)), [])
        self.assertIs(t.pending_orders["6758.T"]["unconfirmed"], True)
        b.orders = [dict(self.ROW)]
        b.status["4"] = {"status": "Filled", "filled_shares": 100, "avg_fill_price": 1004.0}
        b.positions = {"6758.T": 100}
        trades = t.poll_pending_orders(at(-59, NEXT))
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("BUY", 100, 1004.0)])
        self.assertEqual((t.positions["6758.T"].shares, t.pending_orders), (100, {}))
        self.assertNotIn("[kabu-trader] Live BUY order status unknown: 6758.T", self.subjects())

    def test_not_given_up_at_midnight_it_is_booked_when_it_fills_in_the_session(self):
        # It used to be given up at 00:00, and its fill the next morning
        # was shares at the broker that no ledger held.
        b, t = self.lost_buy()
        gate = {"why": CLOSED}
        t._order_gate = lambda side: gate["why"]
        for clock in ("00:00:00", "00:00:40", "00:01:20", "00:06:00"):
            self.assertEqual(t.poll_pending_orders(sec(clock)), [])
        b.orders = RuntimeError("503")
        for clock in ("05:50:00", "05:51:00", "05:52:00", "05:53:00"):
            self.assertEqual(t.poll_pending_orders(sec(clock)), [])
        self.assertIs(t.pending_orders["6758.T"]["unconfirmed"], True)
        self.assertEqual(self.subjects(), ["[kabu-trader] Live BUY not confirmed: 6758.T"])
        gate["why"] = None
        b.orders = [dict(self.ROW)]
        b.status["4"] = {"status": "Filled", "filled_shares": 100, "avg_fill_price": 1004.0}
        b.positions = {"6758.T": 100}
        trades = t.poll_pending_orders(at(-60, NEXT))
        self.assertEqual([(x["action"], x["shares"], x["price"]) for x in trades],
                         [("BUY", 100, 1004.0)])
        self.assertEqual(t.positions["6758.T"].shares, 100)

    def test_given_up_after_the_second_look_without_the_alert_of_its_own_day(self):
        for broker in (Broker, ListOnlyBroker):
            with self.subTest(broker=broker.__name__):
                b, t = self.lost_buy(broker)
                t.poll_pending_orders(at(-60, NEXT))
                t.poll_pending_orders(at(-59, NEXT))
                self.assertEqual(t.pending_orders, {})
                self.assertEqual(self.subjects(), [
                    "[kabu-trader] Live BUY not confirmed: 6758.T",
                    "[kabu-trader] Live BUY order status unknown: 6758.T"])
                self.assertNotIn("is sent as its replacement", self.alerts()[-1][1])
                self.assertEqual(t._resend, {})

    def test_the_alert_of_the_day_before_is_not_said_again(self):
        b, t = self.lost_buy()
        for minute in (1, 2, 3):
            t.poll_pending_orders(at(minute))
        self.assertEqual(self.subjects()[-1], "[kabu-trader] Live BUY still not confirmed: 6758.T")
        t.poll_pending_orders(at(-60, NEXT))
        t.poll_pending_orders(at(-59, NEXT))
        self.assertEqual(self.subjects().count(
            "[kabu-trader] Live BUY still not confirmed: 6758.T"), 1)
        self.assertEqual(self.subjects()[-1], "[kabu-trader] Live BUY order status unknown: 6758.T")


class OrdersWithAnIdTests(_Night):
    """An order that has its id is held overnight like any other: one that
    was found in the evening, or one whose reply did come. It used to be
    given up at midnight on the first list that did not show it, or after
    three lists that could not be read, and the SELL after it was an
    ordinary one."""

    def found_in_the_evening(self):
        b, t, first = self.lost_at_the_close()
        self.assertEqual(self.run_to(t, 330, 331), [])
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        return b, t, first

    def answered(self):
        b, t = self.start(["work"])
        self.gate = None
        t._order_gate = lambda side: self.gate
        self.stop(t, 329)
        self.gate = CLOSED
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        return b, t, b.orders[0]

    def night(self, t):
        trades = []
        for clock in ("00:00:00", "00:00:40", "00:01:20", "00:06:00", "05:50:00", "08:59:00"):
            trades += t.poll_pending_orders(sec(clock))
            trades += t.check_stop_loss_take_profit({T: 900.0}, sec(clock))
        return trades

    def test_a_list_that_misses_it_at_night_gives_nothing_up(self):
        for how in ("found_in_the_evening", "answered"):
            with self.subTest(how=how):
                b, t, first = getattr(self, how)()
                first["hidden"] = True
                said = self.out.getvalue().count("kept while the market is closed")
                self.assertEqual(self.night(t), [])
                self.assertEqual(t.pending_orders[T]["order_id"], "A1")
                self.assertNotIn("Live SELL order status unknown: 7203.T", self.titles())
                # Said once that night, not on each of its six polls.
                self.assertEqual(
                    self.out.getvalue().count("kept while the market is closed"), said + 1)
                # The session: missing from its first list too, then there.
                self.morning()
                self.assertEqual(self.tick(t, -60, day=NEXT), [])
                self.assertEqual(t.pending_orders[T]["absent_checks"], 1)
                first["hidden"] = False
                self.assertEqual(self.tick(t, -59, day=NEXT), [])
                self.assertEqual(t.pending_orders[T]["absent_checks"], 0)
                b.fill(first)
                trades = self.tick(t, -58, day=NEXT)
                self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
                self.assertEqual(len(b.requests), 1)
                self.never_two_at_once(b)

    def test_a_list_that_cannot_be_read_at_night_gives_nothing_up(self):
        b, t, first = self.answered()
        b.list_error = RuntimeError("503")
        self.assertEqual(self.night(t), [])
        order = t.pending_orders[T]
        self.assertEqual((order["order_id"], order.get("check_failures", 0)), ("A1", 0))
        self.assertNotIn("Live SELL order status unknown: 7203.T", self.titles())
        b.list_error = None
        self.morning()
        self.assertEqual(self.tick(t, -60, day=NEXT), [])
        self.assertIn("still listed as Submitted at the broker; tracking continues",
                      self.out.getvalue())
        self.assertEqual(len(b.requests), 1)

    def test_a_row_that_says_it_has_ended_ends_it_at_night_as_before(self):
        b, t, first = self.answered()
        b.end(first)
        first["listed_to_all"] = True
        b.restart()                          # its status cannot be read any more
        self.gate = CLOSED
        t.poll_pending_orders(sec("00:00:00"))
        self.assertEqual(t.pending_orders, {})

    def test_two_lists_without_it_in_the_session_give_it_up(self):
        # It has ended in another session: no status, no row.
        b, t, first = self.answered()
        b.end(first)
        b.restart()
        self.assertEqual(self.night(t), [])
        self.assertIn(T, t.pending_orders)
        self.morning()
        self.assertEqual(t.poll_pending_orders(sec("09:00:00")), [])
        self.assertEqual(t.poll_pending_orders(sec("09:00:29")), [])
        self.assertEqual(t.pending_orders[T]["absent_checks"], 1)
        self.assertIn("not in the broker's order list (look 1/2)", self.out.getvalue())
        self.assertEqual(t.poll_pending_orders(sec("09:00:30")), [])
        self.assertEqual(t.pending_orders, {})
        body = self.alerts()[self.titles().index("Live SELL order status unknown: 7203.T")][1]
        self.assertNotIn("is sent as its replacement", body)
        self.assertEqual(t._resend, {})

    def test_a_restart_between_the_two_lists_does_not_make_them_one(self):
        # When the list was last read is kept in memory; when a list last
        # counted is on the order.
        b, t, first = self.answered()
        b.end(first)
        b.restart()
        self.morning()
        self.assertEqual(t.poll_pending_orders(sec("09:00:00")), [])
        t = self.restarted(t, b)
        self.assertEqual(t.poll_pending_orders(sec("09:00:05")), [])     # read again, not counted
        self.assertEqual(t.pending_orders[T]["absent_checks"], 1)
        self.assertEqual(t.poll_pending_orders(sec("09:00:35")), [])
        self.assertEqual(t.pending_orders, {})

    def test_a_clock_that_went_back_does_not_stop_the_reads(self):
        b, t, first = self.answered()
        self.morning()
        t._past_read_at[T] = sec("23:00:00")                 # later than now
        reads = b.list_reads
        t.poll_pending_orders(sec("09:00:00"))
        self.assertEqual(b.list_reads, reads + 1)

    def test_the_two_lists_are_those_of_one_day(self):
        # One list without it just before the close, and nothing more that
        # day: the next session starts from the first list again.
        b, t, first = self.answered()
        b.end(first)
        b.restart()
        self.morning()
        self.assertEqual(t.poll_pending_orders(at(329, NEXT)), [])       # 15:29: one look
        self.assertEqual(t.pending_orders[T]["absent_checks"], 1)
        self.gate = CLOSED
        for clock in ("15:31:00", "23:59:00"):
            t.poll_pending_orders(sec(clock))
        t.poll_pending_orders("2026-12-14 00:00:00")
        self.assertIn(T, t.pending_orders)
        self.morning()                                                   # Monday
        self.assertEqual(t.poll_pending_orders("2026-12-14 09:00:00"), [])
        self.assertIn(T, t.pending_orders)                               # the first list of the day
        self.assertEqual(t.pending_orders[T]["absent_checks"], 1)
        self.assertEqual(t.poll_pending_orders("2026-12-14 09:00:30"), [])
        self.assertEqual(t.pending_orders, {})

    def test_without_a_gate_it_is_two_lists_at_any_hour(self):
        b, t = self.start(["work"])
        self.stop(t, 329)
        b.end(b.orders[0])
        b.restart()
        t.poll_pending_orders(sec("00:00:00"))
        self.assertIn(T, t.pending_orders)
        t.poll_pending_orders(sec("00:00:30"))
        self.assertEqual(t.pending_orders, {})

    def test_an_answered_order_without_an_id_waits_for_the_session_too(self):
        b = Broker(place={"order_id": "", "status": "Submitted", "filled_shares": 0})
        t = self.trader(b)
        self.stop(t, 0)
        order = t.pending_orders["7203.T"]
        self.assertEqual((order["order_id"], order.get("unconfirmed")), ("", None))
        gate = {"why": CLOSED}
        t._order_gate = lambda side: gate["why"]
        for clock in ("00:00:00", "00:00:40", "00:06:00"):
            t.poll_pending_orders(sec(clock))
        self.assertIn("7203.T", t.pending_orders)
        gate["why"] = None
        t.poll_pending_orders(sec("09:00:00"))
        self.assertIn("7203.T", t.pending_orders)            # two lists for it as well
        t.poll_pending_orders(sec("09:00:30"))
        self.assertEqual(t.pending_orders, {})
        self.assertEqual(t._resend, {})

    def test_answered_without_an_id_and_held_it_is_found_by_its_client_order_id(self):
        # The reply gave no order id, but it gave the client order id, and
        # the order is looked for by that on every poll. Missing from the
        # first list of the morning, it used to be given up there, and the
        # SELL after it was taken beside it.
        b, t = self.start(["work"])
        self.gate = None
        t._order_gate = lambda side: self.gate
        inner = b.place_order

        def no_id(**kw):
            return dict(inner(**kw), order_id="")
        b.place_order = no_id
        self.stop(t, 329)
        b.place_order = inner
        order = t.pending_orders[T]
        self.assertEqual((order["order_id"], order.get("unconfirmed"), order["coid"]),
                         ("", None, "kt-1-100"))
        first = b.orders[0]
        first["hidden"] = True
        self.gate = CLOSED
        self.assertEqual(self.night(t), [])
        self.assertIn(T, t.pending_orders)
        self.morning()
        self.assertEqual(self.tick(t, -60, day=NEXT), [])    # not on the first list
        self.assertEqual((t.pending_orders[T]["order_id"], len(b.requests)), ("", 1))
        first["hidden"] = False
        self.assertEqual(self.tick(t, -59, day=NEXT), [])
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        b.fill(first)
        trades = self.tick(t, -58, day=NEXT)
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual(len(b.requests), 1)
        self.never_two_at_once(b)

    def test_three_failed_lists_in_the_session_and_the_sell_after_is_its_replacement(self):
        # Its id is known and its status reads Submitted, but the list
        # cannot be read at the open. Given up as before, so that a status
        # that never changes cannot hold the stop for ever; but the SELL
        # after it carries its client order id, and the broker refuses it.
        b, t, first = self.answered()
        self.morning()
        b.list_error = RuntimeError("503")
        self.assertEqual(self.run_to(t, -60, -59, day=NEXT), [])
        self.assertEqual((t.pending_orders[T]["check_failures"], len(b.requests)), (2, 1))
        self.assertEqual(self.tick(t, -58, day=NEXT), [])
        body = self.alerts()[self.titles().index("Live SELL order status unknown: 7203.T")][1]
        self.assertIn("is sent as its replacement", body)
        self.assertEqual(self.coids(b), [("kt-1-100", True), ("kt-1-100", False)])
        b.list_error = None
        self.assertEqual(self.tick(t, -57, day=NEXT), [])
        self.assertEqual(t.pending_orders[T]["order_id"], "A1")
        self.never_two_at_once(b)

    def test_failed_lists_within_the_half_minute_are_one(self):
        b, t, first = self.answered()
        self.morning()
        b.list_error = RuntimeError("503")
        for clock in ("09:00:00", "09:00:05", "09:00:10", "09:00:29"):
            t.poll_pending_orders(sec(clock))
            t.check_stop_loss_take_profit({T: 900.0}, sec(clock))
        self.assertEqual((t.pending_orders[T]["check_failures"], len(b.requests)), (1, 1))


class _Limited(Broker):
    """An order list that answers once per moment (`clock`, set by the test
    before each call into the ledger) and fails when asked again within it:
    IBKR allows the list one request in five seconds."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.clock, self.read_at, self.cancelled, self.limited = "", None, [], True

    def get_orders(self):
        again = self.read_at == self.clock
        self.read_at = self.clock
        self.list_reads += 1
        if again and self.limited:
            raise RuntimeError("429 Too Many Requests")
        return [dict(o) for o in self.orders]

    def cancel_order(self, order_id):
        self.cancelled.append(str(order_id))
        return True


class TheExitThatCancelsABuyOfTheDayBeforeTests(_Case):
    """An exit on a position whose BUY is partly filled cancels the rest and
    polls the BUY six times within three seconds. For a BUY of an earlier
    day each of those polls read the order list."""

    def part_filled_buy(self):
        b = _Limited(positions={}, place={"order_id": "31", "status": "Submitted",
                                          "filled_shares": 100, "avg_fill_price": 1000.0,
                                          "coid": "kt-2-200"})
        t = self.trader(b, held=False, position_size_pct=0.3)
        self.buy(t, 0)
        self.assertEqual((b.placed[0]["shares"], t.positions["6758.T"].shares), (300, 100))
        b.status["31"] = {"status": "Submitted", "filled_shares": 100, "avg_fill_price": 1000.0}
        b.positions = {"6758.T": 100}
        b.list_reads = 0                     # (the BUY budget read the list once)
        return b, t

    def check(self, b, t, clock):
        b.clock = sec(clock)
        trades = t.poll_pending_orders(b.clock)
        with mock.patch("kabu_trader.paper_trader.time.sleep"):
            return trades + t.check_stop_loss_take_profit({"6758.T": 900.0}, b.clock)

    def test_one_list_read_in_the_check_and_the_buy_stays_tracked(self):
        # It used to be up to seven, the repeats failed, and three failed
        # reads gave the BUY up although its status read Submitted: the
        # SELL then went out beside a BUY that might be working.
        b, t = self.part_filled_buy()
        self.assertEqual(self.check(b, t, "09:00:00"), [])
        self.assertEqual(b.list_reads, 1)
        self.assertEqual(b.cancelled, ["31"])
        order = t.pending_orders["6758.T"]
        self.assertEqual((order["order_id"], order.get("check_failures", 0),
                          order["absent_checks"]), ("31", 0, 1))
        self.assertEqual([o["side"] for o in b.placed], ["BUY"])
        # The second list, half a minute later, ends it; the stop goes out.
        trades = self.check(b, t, "09:00:30")
        self.assertEqual([(x["action"], x["shares"]) for x in trades], [("SELL", 100)])
        self.assertEqual(b.list_reads, 2)

    def test_the_same_without_a_limit_on_the_list(self):
        b, t = self.part_filled_buy()
        b.limited = False
        self.assertEqual(self.check(b, t, "09:00:00"), [])
        self.assertEqual(b.list_reads, 1)
        self.assertIn("6758.T", t.pending_orders)


class TheListFailsTheNextDayTests(_Case):
    """Three checks in a row without an order list give up an order of an
    earlier day, as before. Only a SELL whose reply was lost and of which
    nothing is booked is followed by a replacement."""

    def give_up(self, b, t, ticker="7203.T"):
        b.orders = RuntimeError("503")
        for minute in (-60, -59, -58):
            self.assertIn(ticker, t.pending_orders)
            t.poll_pending_orders(at(minute, NEXT))
        self.assertEqual(t.pending_orders, {})
        return next(body for subject, body in reversed(self.alerts())
                    if "order status unknown" in subject)

    def test_a_lost_sell_is_replaced(self):
        b = Broker(place=lost("kt-1-100"))
        t = self.trader(b)
        self.stop(t, 329)
        body = self.give_up(b, t)
        self.assertIn("is sent as its replacement", body)
        self.assertEqual(t._resend, {"7203.T": {
            "coid": "kt-1-100", "day": NEXT,
            "first": {"shares": 100, "signal_price": 900.0}}})

    def test_a_lost_buy_is_not(self):
        b = Broker(positions={}, place=lost("kt-2-200"))
        t = self.trader(b, held=False)
        self.buy(t, 0)
        body = self.give_up(b, t, "6758.T")
        self.assertNotIn("is sent as its replacement", body)
        self.assertEqual(t._resend, {})

    def test_a_sell_that_was_answered_is_replaced_if_it_has_a_client_order_id(self):
        # Given up without a list, it may be working all the same.
        b = Broker(place={"order_id": "7", "status": "Submitted", "filled_shares": 0,
                          "coid": "kt-1-100"})
        t = self.trader(b)
        self.stop(t, 329)
        b.status["7"] = RuntimeError("503")
        body = self.give_up(b, t)
        self.assertIn("is sent as its replacement", body)
        self.assertEqual(t._resend, {"7203.T": {
            "coid": "kt-1-100", "day": NEXT,
            "first": {"shares": 100, "signal_price": 900.0}}})

    def test_a_sell_that_was_answered_without_one_is_not(self):
        # An adapter that sends no client order id: nothing to send the
        # replacement under.
        b = Broker(place={"order_id": "7", "status": "Submitted", "filled_shares": 0})
        t = self.trader(b)
        self.stop(t, 329)
        b.status["7"] = RuntimeError("503")
        body = self.give_up(b, t)
        self.assertNotIn("is sent as its replacement", body)
        self.assertEqual(t._resend, {})

    def test_an_answered_sell_of_which_a_part_is_booked_is_not(self):
        b = Broker(positions={"7203.T": 300},
                   place={"order_id": "7", "status": "Submitted", "filled_shares": 100,
                          "avg_fill_price": 890.0, "coid": "kt-1-100"})
        t = self.trader(b, shares=300)
        self.stop(t, 329)
        self.assertEqual(t.pending_orders["7203.T"]["filled"], 100)
        b.status["7"] = RuntimeError("503")
        b.executions = RuntimeError("503")
        body = self.give_up(b, t)
        self.assertNotIn("is sent as its replacement", body)
        self.assertEqual(t._resend, {})

    def test_a_lost_sell_of_which_a_part_is_booked_is_not(self):
        b = Broker(positions={"7203.T": 300}, place=lost("kt-1-100"))
        t = self.trader(b, shares=300)
        self.stop(t, 329)
        b.executions = [fill(100, 890.0, coid="kt-1-100")]
        b.positions = {"7203.T": 200}
        t.poll_pending_orders(at(330))
        self.assertEqual(t.pending_orders["7203.T"]["filled"], 100)
        b.executions = RuntimeError("503")
        body = self.give_up(b, t)
        self.assertNotIn("is sent as its replacement", body)
        self.assertEqual(t._resend, {})


if __name__ == "__main__":
    unittest.main()
