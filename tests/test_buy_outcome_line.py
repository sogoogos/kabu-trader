"""What became of the BUY signals of a cycle: a code on the ledger, one line in the log.

A BUY signal that was left after the veto and the regime gate could reach the
ledger, not be bought and leave no trace: the ledger returns without a log
line when the name is already held, no slot is free, the re-entry cooldown
runs or the order costs more than the cash. A day whose BUY signals all ended
there read the same as a day without one. PaperTrader.buy_outcome now names
the path the last BUY signal took, and the monitor prints the count once per
cycle:

    BUY signals: 2 (over the position cap 1, not enough cash 1)

For the log only: no decision reads the outcome. No network; the broker is a
fake.
"""

import ast
import inspect
import io
import tempfile
import textwrap
import unittest
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

from kabu_trader import monitor as monitor_module
from kabu_trader import paper_trader as ledger_module
from kabu_trader.brokers import OrderOutcomeUnknown
from kabu_trader.monitor import Monitor
from kabu_trader.paper_trader import BUY_OUTCOMES, PaperTrader, Position

TS = "2026-12-10 10:00:00"
# Example-config numbers: capital 1,000,000, budget 100,000 a position.
CFG = {"initial_capital": 1000000, "commission_rate": 0.00088, "commission_min": 88,
       "position_size_pct": 0.1, "max_positions": 3, "shares_per_lot": 100,
       "stop_loss_pct": 0.05, "take_profit_pct": 0.5, "atr_stop_enabled": False,
       "trailing_stop_enabled": False, "max_hold_days": 0, "reentry_cooldown_days": 0}
CODES = [code for code, _ in BUY_OUTCOMES]
# Set by the monitor (the signal never reaches the ledger), or its fallback.
MONITOR_ONLY = {"lunch_break", "no_price", "other"}

FILLED = {"order_id": "2", "status": "Filled", "filled_shares": 100, "avg_fill_price": 1000.0}
WORKING = {"order_id": "3", "status": "Submitted", "filled_shares": 0, "avg_fill_price": 0.0}
REJECTED = {"order_id": "4", "status": "Rejected", "filled_shares": 0, "avg_fill_price": 0.0}


def held(ticker, price=1000.0, score=5):
    return Position(ticker, ticker, price, 100, "2026-12-08 10:00:00", score, [])


class Broker:
    """place: the reply to place_order, or an Exception to raise."""

    readonly = False

    def __init__(self, place=None, funds=10_000_000, positions=None):
        self.place = dict(FILLED) if place is None else place
        self.funds = funds
        self.positions = dict(positions or {})
        self.placed = []

    def place_order(self, **kw):
        self.placed.append(kw)
        if isinstance(self.place, Exception):
            raise self.place
        return dict(self.place)

    def get_positions(self, fresh=False):
        return [{"ticker": t, "shares": s} for t, s in self.positions.items()]

    def get_position_shares(self, ticker, fresh=True):
        return self.positions.get(ticker, 0)

    def get_orders(self):
        return []

    def get_order_status(self, order_id):
        return {}

    def get_account_summary(self):
        return {"AvailableFunds": self.funds}


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        out = redirect_stdout(io.StringIO())
        self.out = out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)

    def trader(self, broker=None, order_gate=None, **cfg):
        for old in self.dir.iterdir():           # a ledger of its own each time
            old.unlink()
        return PaperTrader({**CFG, **cfg}, state_dir=self.dir, live_broker=broker,
                           notify=mock.MagicMock(return_value=True), order_gate=order_gate)

    @staticmethod
    def signal(t, ticker="6758.T", kind="BUY", price=1000.0, score=5, ts=TS, prices="same"):
        prices = {ticker: price} if prices == "same" else prices
        return t.process_signal(ticker, "Name", kind, score, price, ["r"], ts,
                                current_prices=prices)

    def not_bought(self, t, code, **kw):
        """The signal is turned down with this code and the ledger is as before."""
        before = (t.cash, dict(t.positions), len(t.trade_log))
        self.assertIsNone(self.signal(t, **kw))
        self.assertEqual(t.buy_outcome, code)
        self.assertEqual((t.cash, dict(t.positions), len(t.trade_log)), before)


class PaperOutcomeTests(_Case):
    def test_bought(self):
        t = self.trader()
        self.assertIsNone(t.buy_outcome)
        trade = self.signal(t)
        self.assertEqual((trade["action"], trade["shares"]), ("BUY", 100))
        self.assertEqual(t.buy_outcome, "bought")

    def test_already_held(self):
        t = self.trader()
        t.positions["6758.T"] = held("6758.T")
        self.not_bought(t, "held")
        self.not_bought(t, "held", kind="STRONG_BUY", score=8)

    def test_order_already_tracked(self):
        t = self.trader()
        t.pending_orders["6758.T"] = {
            "order_id": "9", "side": "BUY", "shares": 100, "filled": 0, "filled_value": 0.0,
            "signal_price": 1000.0, "submitted_at": TS}
        self.not_bought(t, "order_tracked")

    def test_no_free_slot(self):
        t = self.trader(max_positions=1, rotation_enabled=False)
        t.positions["7203.T"] = held("7203.T")
        self.not_bought(t, "no_slot")
        # Rotation is for STRONG_BUY only, and switched off here.
        self.not_bought(t, "no_slot", kind="STRONG_BUY", score=8)

    def test_no_free_slot_when_rotation_finds_nothing_to_sell(self):
        t = self.trader(max_positions=1, rotation_enabled=True)
        t.positions["7203.T"] = held("7203.T")
        # The held name is up: not a loser to rotate out.
        self.not_bought(t, "no_slot", kind="STRONG_BUY", score=8,
                        prices={"6758.T": 1000.0, "7203.T": 1100.0})
        # Down, but the newcomer's score does not beat it by the margin.
        self.not_bought(t, "no_slot", kind="STRONG_BUY", score=6,
                        prices={"6758.T": 1000.0, "7203.T": 900.0})
        # No prices to judge the held names by: no rotation.
        self.not_bought(t, "no_slot", kind="STRONG_BUY", score=8, prices=None)

    def test_rotation_that_goes_through_is_bought(self):
        t = self.trader(max_positions=1, rotation_enabled=True)
        t.positions["7203.T"] = held("7203.T")
        trade = self.signal(t, kind="STRONG_BUY", score=8,
                            prices={"6758.T": 1000.0, "7203.T": 900.0})
        self.assertEqual(trade["action"], "BUY")
        self.assertEqual(list(t.positions), ["6758.T"])
        self.assertEqual(t.buy_outcome, "bought")

    def test_rotation_whose_buy_would_be_refused_keeps_the_loser_and_the_code(self):
        # The newcomer's lot costs more than the cash would be after the
        # sale. The loser used to be sold first and the BUY refused then;
        # now nothing is sold. The outcome is the reason, not "no free slot".
        t = self.trader(max_positions=1, rotation_enabled=True)
        t.positions["7203.T"] = held("7203.T")
        t.cash = 0.0
        self.not_bought(t, "cash", kind="STRONG_BUY", score=8,
                        prices={"6758.T": 1000.0, "7203.T": 900.0})

    def test_rotation_refused_for_the_position_cap_keeps_the_loser(self):
        t = self.trader(max_positions=1, rotation_enabled=True, max_position_pct=0.25)
        t.positions["7203.T"] = held("7203.T")
        self.not_bought(t, "position_cap", kind="STRONG_BUY", score=8, price=2501.0,
                        prices={"6758.T": 2501.0, "7203.T": 900.0})

    def test_rotation_refused_while_the_ledger_cannot_be_saved(self):
        t = self.trader(max_positions=1, rotation_enabled=True)
        t.positions["7203.T"] = held("7203.T")
        t.save_failing = True
        with mock.patch.object(t, "_save", side_effect=OSError("disk")):
            self.not_bought(t, "ledger_not_ready", kind="STRONG_BUY", score=8,
                            prices={"6758.T": 1000.0, "7203.T": 900.0})

    def test_cooldown_and_its_edge(self):
        t = self.trader(reentry_cooldown_days=1)
        t.last_exit["6758.T"] = "2026-12-09 10:00:01"      # a second short of one day
        self.not_bought(t, "cooldown")
        t.last_exit["6758.T"] = "2026-12-09 10:00:00"      # one day to the second
        self.assertIsNotNone(self.signal(t))
        self.assertEqual(t.buy_outcome, "bought")

    def test_refused_earlier_today(self):
        t = self.trader()
        t._buy_rejected_on["6758.T"] = "2026-12-10"
        self.not_bought(t, "refused_today")
        t._buy_rejected_on["6758.T"] = "2026-12-09"
        self.assertIsNotNone(self.signal(t))
        self.assertEqual(t.buy_outcome, "bought")

    def test_position_cap_and_its_edge(self):
        # Cap 250,000: a lot at exactly 2,500 fits, one yen above does not.
        t = self.trader(max_position_pct=0.25)
        self.not_bought(t, "position_cap", price=2501.0)
        self.assertIsNotNone(self.signal(t, price=2500.0))
        self.assertEqual(t.buy_outcome, "bought")

    def test_cash_and_its_edge(self):
        # 100 shares at 1,000 cost 100,000 and 88 commission.
        t = self.trader()
        t.cash = 100087.99
        self.not_bought(t, "cash")
        t.cash = 100088.0
        self.assertIsNotNone(self.signal(t))
        self.assertEqual(t.buy_outcome, "bought")
        self.assertEqual(t.cash, 0.0)

    def test_any_other_signal_clears_it(self):
        t = self.trader()
        t.positions["7203.T"] = held("7203.T")
        for kind, ticker in (("SELL", "7203.T"), ("HOLD", "6758.T"), ("STRONG_SELL", "9999.T")):
            self.signal(t, ticker="6758.T" if kind != "HOLD" else "4444.T")   # a BUY first
            self.assertEqual(t.buy_outcome, "bought", kind)
            self.signal(t, ticker=ticker, kind=kind)
            self.assertIsNone(t.buy_outcome, kind)
            t.positions.pop("6758.T", None)
            t.positions.pop("4444.T", None)
            t.positions.setdefault("7203.T", held("7203.T"))
            t.cash = 1000000.0


class LiveOutcomeTests(_Case):
    def test_filled_is_bought(self):
        b = Broker()
        t = self.trader(b)
        self.assertEqual(self.signal(t)["action"], "BUY")
        self.assertEqual(t.buy_outcome, "bought")
        self.assertEqual(len(b.placed), 1)

    def test_accepted_without_a_fill_is_an_order_working(self):
        b = Broker(place=WORKING)
        t = self.trader(b)
        self.not_bought(t, "order_working")
        self.assertIn("6758.T", t.pending_orders)
        # The next signal for it finds the order tracked.
        self.not_bought(t, "order_tracked")
        self.assertEqual(len(b.placed), 1)

    def test_partly_filled_is_bought(self):
        b = Broker(place={"order_id": "5", "status": "Submitted", "filled_shares": 100,
                          "avg_fill_price": 1000.0})
        t = self.trader(b, position_size_pct=0.2)
        trade = self.signal(t)
        self.assertEqual((trade["action"], trade["shares"]), ("BUY", 100))
        self.assertEqual(b.placed[0]["shares"], 200)
        self.assertEqual(t.buy_outcome, "bought")
        self.assertIn("6758.T", t.pending_orders)

    def test_rotation_whose_sell_has_not_filled_is_no_free_slot(self):
        b = Broker(place=WORKING, positions={"7203.T": 100})
        t = self.trader(b, max_positions=1, rotation_enabled=True)
        t.positions["7203.T"] = held("7203.T")
        self.assertIsNone(self.signal(t, kind="STRONG_BUY", score=8,
                                      prices={"6758.T": 1000.0, "7203.T": 900.0}))
        self.assertEqual(t.buy_outcome, "no_slot")
        # The SELL went out and is working; no BUY was sent.
        self.assertEqual([o["side"] for o in b.placed], ["SELL"])
        self.assertEqual(list(t.positions), ["7203.T"])
        self.assertEqual(list(t.pending_orders), ["7203.T"])

    def test_no_answer_from_the_broker(self):
        b = Broker(place=OrderOutcomeUnknown("TimeoutError: no reply", coid="kt-1-100"))
        t = self.trader(b)
        self.not_bought(t, "unconfirmed")
        self.assertEqual(len(b.placed), 1)

    def test_refused_by_an_error_then_refused_earlier_today(self):
        b = Broker(place=RuntimeError("no trading permission"))
        t = self.trader(b)
        self.not_bought(t, "refused")
        self.not_bought(t, "refused_today")
        self.assertEqual(len(b.placed), 1)

    def test_refused_by_a_status(self):
        b = Broker(place=REJECTED)
        t = self.trader(b)
        self.not_bought(t, "refused")

    def test_not_enough_cash_with_the_price_buffer(self):
        # 100 shares at 1,000 with a 5% buffer need 105,000 and commission.
        b = Broker(funds=105000)
        t = self.trader(b)
        self.not_bought(t, "cash_buffer")
        self.assertEqual(b.placed, [])

    def test_not_sent_by_the_order_gate(self):
        b = Broker()
        t = self.trader(b, order_gate=lambda side: "market closed (outside trading hours)")
        self.not_bought(t, "not_sent")
        self.assertEqual(b.placed, [])

    def test_not_sent_to_a_read_only_broker(self):
        b = Broker()
        b.readonly = True
        t = self.trader(b)
        self.not_bought(t, "not_sent")
        self.assertEqual(b.placed, [])

    def test_ledger_on_hold(self):
        b = Broker()
        t = self.trader(b)
        with mock.patch.object(PaperTrader, "orders_on_hold",
                               new_callable=mock.PropertyMock, return_value=True):
            self.not_bought(t, "ledger_not_ready")
        self.assertEqual(b.placed, [])

    def test_ledger_that_cannot_be_saved(self):
        b = Broker()
        t = self.trader(b)
        t.save_failing = True
        with mock.patch.object(t, "_save", side_effect=OSError("disk")):
            self.not_bought(t, "ledger_not_ready")
        self.assertEqual(b.placed, [])


class EveryPathHasACodeTests(unittest.TestCase):
    """A way out of _buy added later without a code would be counted as
    "other" and say nothing; these read the source for it."""

    @staticmethod
    def _sets_outcome(stmt):
        return (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Attribute)
                and stmt.targets[0].attr == "buy_outcome")

    def test_every_return_of_buy_follows_an_outcome(self):
        tree = ast.parse(textwrap.dedent(inspect.getsource(PaperTrader._buy)))
        returns = 0
        for node in ast.walk(tree):
            for field in ("body", "orelse", "finalbody"):
                block = getattr(node, field, None)
                if not isinstance(block, list):
                    continue
                for i, stmt in enumerate(block):
                    if isinstance(stmt, ast.Return):
                        returns += 1
                        self.assertTrue(i > 0 and self._sets_outcome(block[i - 1]),
                                        f"return at line {stmt.lineno} of _buy sets no outcome")
        self.assertGreaterEqual(returns, 10)

    @staticmethod
    def _returned_codes(function):
        """(the string constants a function returns, its other returns)."""
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        codes, other = [], []
        for node in ast.walk(tree):
            if isinstance(node, ast.Return):
                value = node.value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    codes.append(value.value)
                else:
                    other.append(value)
        return codes, other

    def test_every_refusal_of_the_plan_is_a_code(self):
        # _buy_plan answers with a plan or with the code of a refusal; _buy
        # stores that code. A refusal added without a code cannot be told
        # from a plan.
        codes, other = self._returned_codes(PaperTrader._buy_plan)
        self.assertEqual(set(codes) - set(CODES), set())
        self.assertEqual(sorted(set(codes)),
                         ["cash", "cash_buffer", "cooldown", "position_cap", "refused_today"])
        # One other return: the plan itself, three values.
        self.assertEqual([isinstance(v, ast.Tuple) and len(v.elts) for v in other], [3])
        self.assertNotIn("buy_outcome", inspect.getsource(PaperTrader._buy_plan).split('"""')[2])

    def test_the_ledger_sets_known_codes_and_every_one_of_its_own(self):
        tree = ast.parse(inspect.getsource(ledger_module))
        seen = set()
        for node in ast.walk(tree):
            if self._sets_outcome(node):
                seen |= {c.value for c in ast.walk(node.value)
                         if isinstance(c, ast.Constant) and isinstance(c.value, str)}
        # The refusals of _buy_plan reach buy_outcome through _buy and
        # through a rotation that is not started.
        for function in (PaperTrader._buy_plan, PaperTrader._buy_refusal_after_sale):
            seen |= set(self._returned_codes(function)[0])
        self.assertEqual(seen - set(CODES), set())
        self.assertEqual(set(CODES) - MONITOR_ONLY - seen, set())

    def test_codes_and_labels_are_unique_and_plain(self):
        labels = [label for _, label in BUY_OUTCOMES]
        self.assertEqual(len(set(CODES)), len(CODES))
        self.assertEqual(len(set(labels)), len(labels))
        for label in labels:
            # The line is "label count, label count": no comma, no digit at the end.
            self.assertNotIn(",", label)
            self.assertFalse(label[-1].isdigit())


class _Clock(datetime):
    """The monitor's clock, fixed at TS. On the real clock a case with a
    re-entry cooldown changes its outcome once the cooldown has run out:
    test_the_counts_add_up_to_the_buy_signals failed from 2027-01-08 on."""

    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 10, 10, 0, 0, tzinfo=tz)


def cycle(trader, alerts, prices, lunch=False):
    """One trade step of the monitor on this ledger, at TS. Returns (the
    BUY-signal lines printed, the monitor mock)."""
    m = mock.MagicMock()
    m.tz = ZoneInfo("Asia/Tokyo")
    m.currency_symbol = "¥"
    m.names = {}
    m.alerts = [{"ticker": t, "signal": s, "score": 8 if "STRONG" in s else 5, "reasons": []}
                for t, s in alerts]
    m.paper_trader = trader
    m._is_lunch_break.return_value = lunch
    out = io.StringIO()
    with redirect_stdout(out), mock.patch.object(monitor_module, "datetime", _Clock):
        Monitor._execute_paper_trades(m, [{"ticker": k, "price": v} for k, v in prices.items()])
    return [line for line in out.getvalue().splitlines() if line.startswith("BUY signals:")], m


class CycleLineTests(_Case):
    def test_position_cap_and_cash_which_used_to_look_like_no_signal(self):
        t = self.trader(max_position_pct=0.25)
        t.cash = 50000.0
        lines, _ = cycle(t, [("1111.T", "BUY"), ("2222.T", "BUY")],
                         {"1111.T": 3000.0, "2222.T": 900.0})
        self.assertEqual(lines, ["BUY signals: 2 (over the position cap 1, not enough cash 1)"])
        self.assertEqual(t.positions, {})

    def test_bought_held_and_no_price_in_the_order_of_the_table(self):
        t = self.trader()
        t.positions["3333.T"] = held("3333.T")
        t.positions["6666.T"] = held("6666.T")
        lines, _ = cycle(
            t, [("3333.T", "BUY"), ("5555.T", "STRONG_BUY"), ("6666.T", "SELL"), ("4444.T", "BUY")],
            {"3333.T": 1000.0, "4444.T": 1000.0, "6666.T": 1000.0})
        self.assertEqual(lines, ["BUY signals: 3 (bought 1, no price 1, already held 1)"])
        # The SELL between them was processed, and so was the BUY after it.
        self.assertEqual(sorted(t.positions), ["3333.T", "4444.T"])

    def test_lunch_break(self):
        t = self.trader()
        t.positions["6666.T"] = held("6666.T")
        lines, _ = cycle(t, [("1111.T", "BUY"), ("2222.T", "STRONG_BUY"), ("6666.T", "SELL")],
                         {"1111.T": 1000.0, "2222.T": 1000.0, "6666.T": 1000.0}, lunch=True)
        self.assertEqual(lines, ["BUY signals: 2 (lunch break 2)"])
        self.assertEqual(t.positions, {})

    def test_no_buy_signal_no_line(self):
        t = self.trader()
        t.positions["6666.T"] = held("6666.T")
        self.assertEqual(cycle(t, [("6666.T", "SELL")], {"6666.T": 1000.0})[0], [])
        self.assertEqual(cycle(t, [], {})[0], [])

    def test_one_line_a_cycle_and_each_cycle_starts_from_zero(self):
        t = self.trader(max_positions=1)
        first, _ = cycle(t, [("1111.T", "BUY"), ("2222.T", "BUY")],
                         {"1111.T": 1000.0, "2222.T": 1000.0})
        self.assertEqual(first, ["BUY signals: 2 (bought 1, no free slot 1)"])
        second, _ = cycle(t, [("1111.T", "BUY"), ("2222.T", "BUY")],
                          {"1111.T": 1000.0, "2222.T": 1000.0})
        self.assertEqual(second, ["BUY signals: 2 (already held 1, no free slot 1)"])

    def test_the_counts_add_up_to_the_buy_signals(self):
        alerts = [("1111.T", "BUY"), ("3333.T", "BUY"), ("5555.T", "BUY"), ("7777.T", "BUY"),
                  ("8888.T", "BUY"), ("9999.T", "STRONG_BUY")]
        prices = {"1111.T": 3000.0, "3333.T": 1000.0, "7777.T": 1000.0,
                  "8888.T": 1000.0, "9999.T": 1000.0}

        def ledger(slots):
            t = self.trader(max_positions=slots, max_position_pct=0.25, reentry_cooldown_days=30)
            t.positions["3333.T"] = held("3333.T")
            t.last_exit["7777.T"] = "2026-12-09 10:00:00"
            return t

        # A slot for every name that can be bought: each of the others is
        # turned down for its own reason. (The BUYs are taken by score and,
        # at the same score, in an order that changes by day, so a ledger
        # that runs out of slots half-way would count differently by day.)
        t = ledger(4)
        lines, _ = cycle(t, alerts, prices)
        self.assertEqual(lines, ["BUY signals: 6 (bought 2, no price 1, already held 1, "
                                 "re-entry cooldown 1, over the position cap 1)"])
        self.assertEqual(sorted(t.positions), ["3333.T", "8888.T", "9999.T"])

        # One free slot: it goes to the STRONG_BUY, though it is last in the
        # list, and the slot check comes before every other reason.
        t = ledger(2)
        lines, _ = cycle(t, alerts, prices)
        self.assertEqual(lines, ["BUY signals: 6 (bought 1, no price 1, already held 1, "
                                 "no free slot 3)"])
        self.assertEqual(sorted(t.positions), ["3333.T", "9999.T"])


class LineNeverCostsACycleTests(_Case):
    def test_an_outcome_that_cannot_be_read_still_trades(self):
        class Odd(PaperTrader):
            @property
            def buy_outcome(self):
                raise RuntimeError("boom")

            @buy_outcome.setter
            def buy_outcome(self, value):
                pass

        t = Odd(dict(CFG), state_dir=self.dir, notify=mock.MagicMock(return_value=True))
        t.positions["6666.T"] = held("6666.T")
        lines, _ = cycle(t, [("1111.T", "BUY"), ("6666.T", "SELL")],
                         {"1111.T": 1000.0, "6666.T": 1000.0})
        self.assertEqual(lines, [])
        self.assertEqual(list(t.positions), ["1111.T"])

    def test_a_ledger_without_the_code_is_counted_by_what_it_returned(self):
        stub = mock.MagicMock()
        stub.check_stop_loss_take_profit.return_value = []
        stub.process_signal.side_effect = [
            {"action": "BUY", "shares": 100, "score": 5}, None]
        lines, _ = cycle(stub, [("1111.T", "BUY"), ("2222.T", "BUY")],
                         {"1111.T": 1000.0, "2222.T": 1000.0})
        self.assertEqual(lines, ["BUY signals: 2 (bought 1, other 1)"])

    def test_an_unknown_code_is_other(self):
        counts = Counter()
        monitor_module._count_buy_outcome(counts, mock.MagicMock(buy_outcome="new_code"), None)
        monitor_module._count_buy_outcome(counts, mock.MagicMock(buy_outcome=None),
                                          {"action": "BUY"})
        monitor_module._count_buy_outcome(counts, None, None)
        self.assertEqual(dict(counts), {"other": 2, "bought": 1})

    def test_a_line_that_cannot_be_built_is_no_line(self):
        self.assertIsNone(monitor_module._buy_outcome_line(Counter()))
        self.assertIsNone(monitor_module._buy_outcome_line(None))
        self.assertIsNone(monitor_module._buy_outcome_line({"cash": "x"}))
        # A code that is not in the table is left out of the detail, not of the total.
        self.assertEqual(monitor_module._buy_outcome_line(Counter({"cash": 1, "new_code": 2})),
                         "BUY signals: 3 (not enough cash 1)")

    def test_the_snapshot_is_taken_when_the_line_cannot_be_printed(self):
        t = self.trader()
        with mock.patch.object(monitor_module, "_buy_outcome_line", side_effect=RuntimeError("boom")):
            _, m = cycle(t, [("1111.T", "BUY")], {"1111.T": 1000.0})
        self.assertEqual(list(t.positions), ["1111.T"])
        self.assertEqual(len(t.daily_snapshots), 1)


if __name__ == "__main__":
    unittest.main()
