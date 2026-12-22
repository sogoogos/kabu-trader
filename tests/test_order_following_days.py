"""Whole trading days against a simulated broker: does the ledger end the
day with the shares the broker holds?

The unit tests of the order follow-up (test_order_resend,
test_executions_lookup) fix one situation each. Here seeded days mix them:
signals, stops, working orders that fill later or end, replies that are
lost, requests that never arrive, reads that fail, and sessions started
again in between, after which the order list no longer shows orders that
have ended (seen on the live account, 2026-12-18).

What must hold whatever happens: no fill is booked twice, no second order
goes out beside one that is open, nothing is sold that the broker does not
hold.

And with a broker that answers every read and shows its executions, the
ledger ends the day with the broker's shares (but for one case that is
left to a person: see the test). That broker is IBKR as it was seen on
2026-12-18: the order list does not show an order that ended
in an earlier session, and the status of such an order reads "not found".
Without the executions the ledger does not end right on a good part of the
same days: an order whose reply was lost and that filled is never found
(issue #73), and a working order that filled unseen across a restart of
the session is never booked.

No network. Seeded: the same days on every run.
"""

import contextlib
import functools
import io
import random
import tempfile
import unittest
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from kabu_trader import paper_trader as ledger_module
from kabu_trader.brokers import OrderOutcomeUnknown
from kabu_trader.paper_trader import PaperTrader, Position

SEED = 20261218
DAY = datetime(2026, 12, 18, 10, 0, 0)
FMT = "%Y-%m-%d %H:%M:%S"
TICKERS = ["1001.T", "1002.T", "1003.T", "1004.T", "1005.T"]
CFG = {"initial_capital": 3000000, "commission_rate": 0.00088, "commission_min": 88,
       "position_size_pct": 0.1, "max_positions": 4, "shares_per_lot": 100,
       "stop_loss_pct": 0.05, "take_profit_pct": 0.5, "atr_stop_enabled": False,
       "trailing_stop_enabled": False, "max_hold_days": 0, "reentry_cooldown_days": 0}
OPEN = ("Submitted", "PreSubmitted")


class Sim:
    readonly = False

    """A broker with a state of its own: positions, orders, executions.

    A request may not arrive and its reply may be lost; an order fills at
    once, in part, later or never; `restart` starts a new session, after
    which the order list no longer shows orders that have ended (open ones
    stay listed). mode: "shown" (executions are given), "empty" (the call
    answers with no rows) or "absent" (the adapter has no such call).
    """

    def __init__(self, rng, held, mode, behaved=False):
        self.rng, self.mode = rng, mode
        self.pos = dict(held)
        self.orders = {}
        self.execs = []
        self.placed = []
        self.session = 0
        self.n = 0
        self.left = []            # the rows refused twins left in the order list
        self.twins = 0            # a second order arrived while one of the ticker was open
        self.unanswered_again = 0 # a SELL sent again under a used client order id got no answer either
        self.oversold = 0         # a SELL for more than the broker held arrived
        self.list_has_coid = rng.random() < 0.7
        self.status_any_session = rng.random() < 0.6
        self.p_lost_reply = rng.choice([0.0, 0.3, 0.6])
        self.p_not_arrived = rng.choice([0.0, 0.2])
        self.p_list_fails = rng.choice([0.0, 0.0, 0.15])
        self.p_status_fails = rng.choice([0.0, 0.0, 0.15])
        # The executions as given: with or without their ids, each row once
        # or twice. (The live rows carry both ids, once: 2026-12-18.)
        self.rows_have_ids = rng.random() < 0.6
        self.rows_repeat = rng.random() < 0.25
        # A row appears at once or two steps after its fill; a read of the
        # executions may fail; a client order id may be used again once the
        # order it belonged to has ended (IBKR: not known).
        self.lag = rng.choice([0, 0, 2])
        self.p_executions_fail = rng.choice([0.0, 0.0, 0.3])
        self.reuse_ok = rng.random() < 0.5
        self.own = random.Random(rng.random())    # for what only some versions ask
        self.clock = 0
        if behaved:
            # Every read answers, and a fill is in the executions at once.
            # As at IBKR, the status of an order that ended in an earlier
            # session reads "not found", the rows of the order list carry
            # the client order id, and an id stays taken once its order has
            # ended (seen 2026-12-18, 12-21 and 12-22).
            self.status_any_session, self.p_list_fails, self.p_status_fails = False, 0.0, 0.0
            self.lag, self.p_executions_fail = 0, 0.0
            self.list_has_coid, self.reuse_ok = True, False
        if mode == "absent":
            self.get_executions = None

    # ---- the broker itself
    def _fill(self, o, shares, price):
        if o["side"] == "SELL":
            shares = min(shares, self.pos.get(o["ticker"], 0))
        if shares <= 0:
            return
        o["filled"] += shares
        o["value"] += shares * price
        sign = 1 if o["side"] == "BUY" else -1
        self.pos[o["ticker"]] = self.pos.get(o["ticker"], 0) + sign * shares
        self.execs.append({"execution_id": "e%d" % (len(self.execs) + 1), "order_id": o["id"],
                           "coid": o["coid"], "side": o["side"], "shares": shares, "price": price,
                           "time": "t%d" % (len(self.execs) + 1), "at": self.clock})
        if o["filled"] >= o["shares"]:
            o["status"] = "Filled"

    def advance(self):
        self.clock += 1
        for o in self.orders.values():
            if o["status"] not in OPEN:
                continue
            r = self.rng.random()
            if r < 0.35:
                self._fill(o, o["shares"] - o["filled"], self.rng.choice([940.0, 1000.0, 1010.0]))
                if o["status"] in OPEN:           # a SELL with nothing left to sell
                    o["status"] = "Cancelled"
            elif r < 0.5 and o["shares"] - o["filled"] >= 200:
                self._fill(o, 100, 990.0)
            elif r < 0.6:
                o["status"] = "Cancelled"

    def restart(self):
        self.session += 1

    def settle(self):
        for o in self.orders.values():
            if o["status"] in OPEN:
                o["status"] = "Cancelled"

    # ---- what the adapter offers
    def place_order(self, ticker, side, shares, order_type="MKT", coid=None, **kw):
        self.n += 1
        self.placed.append([ticker, side, int(shares), str(coid)])
        rng = self.rng
        used = coid or "kt-%d" % self.n
        if coid and any(o["coid"] == coid and (o["status"] in OPEN or not self.reuse_ok)
                        for o in self.orders.values()):
            # The refusal leaves a row in this session's order list: Inactive,
            # the same client order id, an id of its own that cannot be read
            # (seen on the live account, 2026-12-22).
            self.left.append({"id": "L%d" % (len(self.left) + 1), "coid": coid, "ticker": ticker,
                              "side": side, "shares": int(shares), "session": self.session})
            raise OrderOutcomeUnknown("order id %s is already known" % coid, coid=coid, exists=True)
        r = rng.random()
        if r < 0.07:
            raise RuntimeError("no trading permission")
        lost = rng.random() < self.p_lost_reply
        if lost and coid:
            self.unanswered_again += 1
        if lost and rng.random() < self.p_not_arrived:
            raise OrderOutcomeUnknown("TimeoutError: no reply", coid=used)
        if any(o["ticker"] == ticker and o["status"] in OPEN for o in self.orders.values()):
            self.twins += 1
        if side == "SELL" and int(shares) > self.pos.get(ticker, 0):
            self.oversold += 1
        o = {"id": str(self.n), "coid": used, "ticker": ticker, "side": side, "shares": int(shares),
             "filled": 0, "value": 0.0, "status": "Submitted", "session": self.session}
        self.orders[o["id"]] = o
        r = rng.random()
        if r < 0.08:
            o["status"] = "Rejected"
        elif r < 0.68:
            self._fill(o, o["shares"], rng.choice([940.0, 990.0, 1000.0, 1010.0]))
            if o["status"] in OPEN:
                o["status"] = "Cancelled"
        elif r < 0.80 and o["shares"] >= 200:
            self._fill(o, 100, 995.0)
        if lost:
            raise OrderOutcomeUnknown("TimeoutError: no reply", coid=used)
        reply = {"order_id": o["id"], "status": o["status"], "filled_shares": o["filled"],
                 "avg_fill_price": o["value"] / o["filled"] if o["filled"] else 0.0}
        if self.mode != "absent":
            reply["coid"] = used            # the Web API adapter says it; the TWS one does not
        return reply

    def get_orders(self):
        if self.rng.random() < self.p_list_fails:
            raise RuntimeError("order list: 503")
        rows = []
        for o in self.orders.values():
            if o["status"] in OPEN or o["session"] == self.session:
                rows.append({"order_id": o["id"], "coid": o["coid"] if self.list_has_coid else "",
                             "ticker": o["ticker"], "side": o["side"], "shares": o["shares"],
                             "status": o["status"], "filled": o["filled"],
                             "remaining": o["shares"] - o["filled"],
                             "avg_fill_price": o["value"] / o["filled"] if o["filled"] else 0.0})
        for row in self.left:
            if row["session"] == self.session:
                rows.append({"order_id": row["id"], "coid": row["coid"] if self.list_has_coid else "",
                             "ticker": row["ticker"], "side": row["side"], "shares": row["shares"],
                             "status": "Inactive", "filled": 0, "remaining": row["shares"],
                             "avg_fill_price": 0.0})
        return rows

    def get_order_status(self, order_id):
        if self.rng.random() < self.p_status_fails:
            raise RuntimeError("order status: 503")
        o = self.orders.get(str(order_id))
        if o is None or (o["session"] != self.session and not self.status_any_session
                         and o["status"] not in OPEN):
            raise RuntimeError("order status: 404")
        return {"order_id": o["id"], "status": o["status"], "filled_shares": o["filled"],
                "avg_fill_price": o["value"] / o["filled"] if o["filled"] else 0.0}

    def cancel_order(self, order_id):
        o = self.orders.get(str(order_id))
        if o and o["status"] in OPEN:
            o["status"] = "Cancelled"
        return True

    def get_positions(self, fresh=False):
        return [{"ticker": t, "shares": s} for t, s in self.pos.items() if s]

    def get_position_shares(self, ticker, fresh=True):
        return self.pos.get(ticker, 0)

    def get_account_summary(self):
        return {"AvailableFunds": 10_000_000}

    def get_executions(self, *a, **k):
        if self.mode != "shown":
            return []
        if self.own.random() < self.p_executions_fail:
            raise RuntimeError("executions: 503")
        rows = [{k: v for k, v in r.items() if k != "at"} for r in self.execs
                if r["at"] <= self.clock - self.lag]
        if not self.rows_have_ids:
            for r in rows:
                r["execution_id"] = r["order_id"] = ""
        return rows + [dict(r) for r in rows] if self.rows_repeat else rows


def run_day(i, mode, behaved=False):
    """One seeded day, sometimes two. Returns (everything the ledger did,
    facts about the end)."""
    rng = random.Random(SEED * 1000 + i)
    out, record = io.StringIO(), []
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out):
        held = {t: rng.choice([100, 300]) for t in rng.sample(TICKERS, rng.choice([1, 2, 3]))}
        sim = Sim(rng, held, mode, behaved)
        notify = mock.MagicMock(return_value=True)
        t = PaperTrader(dict(CFG, unconfirmed_order_checks=rng.choice([1, 2, 2, 3])),
                        state_dir=Path(tmp), live_broker=sim, notify=notify)
        for ticker, shares in held.items():
            t.positions[ticker] = Position(ticker, ticker, 1000.0, shares,
                                           "2026-12-15 10:00:00", 5, [])
            t.cash -= 1000.0 * shares
        days = 2 if rng.random() < 0.3 else 1
        for day in range(days):
            start = DAY + timedelta(days=day)
            if day:
                # Every order is sent with TIF DAY: what the exchange had
                # during the day has ended by the morning, and here that
                # goes for an order sent after the made-up close below as
                # well. An order that reaches the broker after the real
                # close is another matter: it is held and works the next
                # morning. Those are left out of these days on purpose and
                # stand in tests/test_twin_refusal.py by name, with the gap
                # they still have.
                sim.settle()
                sim.restart()                    # the next morning: a new session
            steps = rng.choice([6, 12, 20])
            for step in range(steps + 10):
                closing = step >= steps
                if step == steps:
                    sim.settle()                 # the close: what is still open ends
                ts = (start + timedelta(minutes=step)).strftime(FMT)
                if not closing:
                    sim.advance()
                    if rng.random() < 0.3:
                        sim.restart()
                record.append(["poll", [str(x) for x in t.poll_pending_orders(ts)]])
                prices = {x: rng.choice([900.0, 1000.0, 1000.0, 1020.0]) for x in TICKERS}
                if step >= steps + 3:
                    continue                     # nothing new is sent at the very end
                record.append(["exits", [str(x) for x in
                                         t.check_stop_loss_take_profit(prices, ts)]])
                if not closing and rng.random() < 0.5:
                    ticker = rng.choice(TICKERS)
                    kind = rng.choice(["BUY", "BUY", "STRONG_BUY", "SELL"])
                    action = t.process_signal(ticker, ticker, kind, 5, prices[ticker], ["r"],
                                              ts, current_prices=prices)
                    record.append(["signal", kind, ticker, str(action)])
        subjects = [str(c[0][0]) for c in notify.call_args_list]
        record += [["placed", sim.placed], ["alerts", subjects],
                   ["end", t.cash, sorted((k, p.shares) for k, p in t.positions.items()),
                    sorted(t.pending_orders)],
                   ["printed", out.getvalue()]]
    booked, done = Counter(), Counter()
    for tr in t.trade_log:
        booked[(tr["ticker"], tr["action"])] += tr["shares"]
    for r in sim.execs:
        order = sim.orders[r["order_id"]]
        done[(order["ticker"], order["side"])] += r["shares"]
    return record, {
        "ledger": {k: p.shares for k, p in t.positions.items()},
        "broker": {k: v for k, v in sim.pos.items() if v},
        "booked more than executed": sorted(k for k in booked if booked[k] > done[k]),
        "twins": sim.twins, "oversold": sim.oversold,
        "unanswered again": sim.unanswered_again,
        "lost": sum("not confirmed" in s for s in subjects),
        "found": sum("found among the executions" in s for s in subjects),
        "by hand": sum("not held at broker" in s for s in subjects),
        "kind": {"status of an ended order readable later": sim.status_any_session,
                 "reads fail": bool(sim.p_list_fails or sim.p_status_fails),
                 "rows have ids": sim.rows_have_ids, "rows repeat": sim.rows_repeat,
                 "rows late or unreadable": bool(sim.lag or sim.p_executions_fail),
                 "reused id accepted": sim.reuse_ok, "days": days},
    }


DAYS = 120


@functools.lru_cache(maxsize=None)
def days(mode, behaved=False):
    # Cancelling a working BUY waits for the cancel in real time.
    with mock.patch.object(ledger_module.time, "sleep"):
        return [run_day(i, mode, behaved) for i in range(DAYS)]


class SimulatedDaysTests(unittest.TestCase):
    def days(self, mode, behaved=False):
        return days(mode, behaved)

    def test_with_the_executions_the_ledger_ends_with_the_brokers_shares(self):
        runs = self.days("shown", behaved=True)
        apart = [i for i, (_, f) in enumerate(runs) if f["ledger"] != f["broker"]]
        # One kind of day is left out on purpose: a SELL sent again under
        # the client order id of the first one that got no answer either.
        # Whose the executions under that id are cannot be told, so they
        # are not booked; the ledger then keeps shares the broker has sold
        # (the next stop finds nothing to sell and says so), never the
        # other way round.
        for i in apart:
            facts = runs[i][1]
            self.assertTrue(facts["unanswered again"], i)
            for ticker in set(facts["ledger"]) | set(facts["broker"]):
                self.assertGreaterEqual(facts["ledger"].get(ticker, 0),
                                        facts["broker"].get(ticker, 0), (i, ticker))
        self.assertLess(len(apart), DAYS // 20)
        # The days did contain what the lookup is for.
        self.assertGreater(sum(f["lost"] for _, f in runs), DAYS)
        self.assertGreater(sum(f["found"] for _, f in runs), DAYS // 5)

    def test_without_them_it_often_does_not(self):
        # The same days and the same broker, executions not given: the gap.
        runs = self.days("empty", behaved=True)
        apart = sum(f["ledger"] != f["broker"] for _, f in runs)
        self.assertGreater(apart, DAYS // 4)
        self.assertEqual(sum(f["found"] for _, f in runs), 0)

    def test_nothing_is_booked_twice_sent_twice_or_sold_twice(self):
        # Every kind of broker: failing reads, orders of an earlier session
        # that cannot be followed, lists without client order ids.
        for mode in ("shown", "empty", "absent"):
            with self.subTest(mode=mode):
                facts = [f for _, f in self.days(mode)]
                self.assertEqual([f["booked more than executed"] for f in facts
                                  if f["booked more than executed"]], [])
                self.assertEqual(sum(f["twins"] for f in facts), 0)
                self.assertEqual(sum(f["oversold"] for f in facts), 0)

    def test_executions_that_show_nothing_change_one_thing(self):
        # An adapter without the call and one that answers with no rows:
        # the same orders, trades, alert subjects, ledger and printed lines,
        # but for one sentence in the alert that gives an order up. And
        # for one decision: a SELL whose client order id the broker said is
        # taken is given up for a new one only when the executions were
        # read and show nothing under the id. Without the call it is kept.
        said = "The executions do not show it either"
        new_sell = "ended unfilled at the broker, sending a new one"

        def without_the_sentence(record):
            return [[x[0], x[1].replace(f" {said}.", "").replace(f". {said}", "")]
                    if x[0] == "printed" else x for x in record]

        with_call = [r for r, _ in self.days("empty")]
        without = [r for r, _ in self.days("absent")]
        same = 0
        for day, (a, b) in enumerate(zip(with_call, without)):
            self.assertNotIn(new_sell, str(b))
            a = without_the_sentence(a)
            if a == b:
                self.assertNotIn(new_sell, str(a))
                same += 1
                continue
            # The day parts at that decision and nowhere before it: the
            # printed lines are the same up to a look that counts with the
            # call and cannot without it. (From there on the made-up broker
            # is asked a different number of times, which moves its random
            # numbers: the rest of such a day is another day.)
            self.assertIn(new_sell, str(a), day)
            said_a, said_b = (next(x[1] for x in r if x[0] == "printed").splitlines()
                              for r in (a, b))
            first = next(i for i, (x, y) in enumerate(zip(said_a, said_b)) if x != y)
            self.assertIn("is not in the broker's order list (look 1/2)", said_a[first], day)
            self.assertNotIn("(look ", said_b[first], day)
        self.assertNotEqual(with_call, without)              # the sentence is there
        self.assertNotIn(said, str(without))
        self.assertEqual((len(with_call), len(without)), (DAYS, DAYS))
        self.assertGreater(same, DAYS * 9 // 10)
        # Whether these days contain the decision at all is not asserted
        # (one of them does today): tests/test_twin_refusal.py has it by name.

    def test_the_days_repeat(self):
        with mock.patch.object(ledger_module.time, "sleep"):
            again = [run_day(i, "shown")[0] for i in range(15)]
        self.assertEqual(again, [r for r, _ in self.days("shown")][:15])


if __name__ == "__main__":
    unittest.main()
