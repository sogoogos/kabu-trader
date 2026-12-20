"""The order in which the trade step takes a cycle's alerts (issue #44).

The alerts are built in watchlist order and were traded in that order: with
one free slot and several BUY signals the name that stands first in the
config was bought, whatever its score, and a SELL signal further down the
list freed its slot only after the BUYs above it had been turned away (or
had rotated a loser out).

Now: SELLs first, then the BUYs from the highest score down; BUYs with the
same score in an order that depends on the day and the ticker, not on the
place in the watchlist. No network; the broker is a fake.
"""

import io
import itertools
import tempfile
import unittest
from datetime import datetime
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

from kabu_trader import monitor as monitor_module
from kabu_trader.monitor import Monitor, _trade_order
from kabu_trader.paper_trader import PaperTrader, Position

# Example-config numbers: capital 1,000,000, budget 100,000 a position.
CFG = {"initial_capital": 1000000, "commission_rate": 0.00088, "commission_min": 88,
       "position_size_pct": 0.1, "max_positions": 3, "shares_per_lot": 100,
       "stop_loss_pct": 0.05, "take_profit_pct": 0.5, "atr_stop_enabled": False,
       "trailing_stop_enabled": False, "max_hold_days": 0, "reentry_cooldown_days": 0}
DAY = "2026-12-21"


class _Clock(datetime):
    """The monitor's clock, fixed: the order of equal scores depends on the day."""

    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 21, 10, 0, 0, tzinfo=tz)


def alert(ticker, signal, score):
    return {"ticker": ticker, "signal": signal, "score": score, "price": 1000.0, "reasons": []}


def tickers(alerts):
    return [a["ticker"] for a in alerts]


class OrderTests(unittest.TestCase):
    def test_buys_by_score_whatever_their_place_in_the_list(self):
        alerts = [alert("1301.T", "BUY", 4), alert("2371.T", "BUY", 6),
                  alert("6758.T", "STRONG_BUY", 11), alert("9984.T", "STRONG_BUY", 8)]
        for mixed in itertools.permutations(alerts):
            self.assertEqual(tickers(_trade_order(list(mixed), DAY)),
                             ["6758.T", "9984.T", "2371.T", "1301.T"])

    def test_sells_first_in_the_order_they_came(self):
        alerts = [alert("1301.T", "STRONG_BUY", 9), alert("2371.T", "SELL", -5),
                  alert("6758.T", "BUY", 5), alert("9984.T", "STRONG_SELL", -9),
                  alert("4063.T", "SELL", -4)]
        self.assertEqual(tickers(_trade_order(alerts, DAY)),
                         ["2371.T", "9984.T", "4063.T", "1301.T", "6758.T"])

    def test_equal_scores_do_not_follow_the_list(self):
        names = ["1301.T", "1332.T", "1605.T", "1721.T", "1801.T"]
        alerts = [alert(t, "BUY", 5) for t in names]
        first = set()
        for n in range(1, 29):
            day = f"2026-12-{n:02d}"
            order = tickers(_trade_order(alerts, day))
            self.assertEqual(sorted(order), names)
            # The same on that day whatever order the alerts came in.
            self.assertEqual(tickers(_trade_order(alerts[::-1], day)), order)
            self.assertEqual(tickers(_trade_order(alerts, day)), order)
            first.add(order[0])
        # Over four weeks every one of the five was first at least once.
        self.assertEqual(first, set(names))

    def test_a_tie_is_only_broken_inside_its_score(self):
        alerts = [alert("1301.T", "BUY", 5), alert("1332.T", "BUY", 6), alert("1605.T", "BUY", 5)]
        for n in range(1, 29):
            self.assertEqual(tickers(_trade_order(alerts, f"2026-12-{n:02d}"))[0], "1332.T")

    def test_the_list_itself_is_left_as_it_was(self):
        alerts = [alert("1301.T", "BUY", 4), alert("6758.T", "STRONG_BUY", 11)]
        before = list(alerts)
        _trade_order(alerts, DAY)
        self.assertEqual(alerts, before)

    def test_alerts_it_cannot_read_come_back_as_they_were_and_the_log_says_so(self):
        for odd in ([{"ticker": "1301.T", "signal": "BUY"}, alert("6758.T", "BUY", 9)],
                    [alert("1301.T", "BUY", None), alert("6758.T", "BUY", 9)],
                    [alert("1301.T", "BUY", "high"), alert("6758.T", "BUY", 9)],
                    ["not an alert", alert("6758.T", "BUY", 9)]):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(_trade_order(odd, DAY), odd)
            # Otherwise a fallback that lasts would be the old order again, unnoticed.
            self.assertIn("Trade order: the alerts are taken in watchlist order", out.getvalue())
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(_trade_order([], DAY), [])
            _trade_order([alert("1301.T", "BUY", 4), alert("6758.T", "SELL", -5)], DAY)
        self.assertEqual(out.getvalue(), "")


class Broker:
    readonly = False

    def __init__(self):
        self.placed = []

    def place_order(self, **kw):
        self.placed.append(kw)
        return {"order_id": str(len(self.placed)), "status": "Filled",
                "filled_shares": kw["shares"], "avg_fill_price": 1000.0}

    def get_positions(self, fresh=False):
        return []

    def get_position_shares(self, ticker, fresh=True):
        return 100

    def get_orders(self):
        return []

    def get_order_status(self, order_id):
        return {}

    def get_account_summary(self):
        return {"AvailableFunds": 10_000_000}


class TradeStepTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def trader(self, broker=None, **cfg):
        with redirect_stdout(io.StringIO()):
            return PaperTrader({**CFG, **cfg}, state_dir=Path(self._tmp.name), live_broker=broker,
                               notify=mock.MagicMock(return_value=True))

    def cycle(self, trader, alerts, prices=None, lunch=False):
        m = mock.MagicMock()
        m.tz = ZoneInfo("Asia/Tokyo")
        m.currency_symbol = "¥"
        m.names = {}
        m.alerts = alerts
        m.paper_trader = trader
        m._is_lunch_break.return_value = lunch
        prices = prices or {a["ticker"]: 1000.0 for a in alerts}
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(monitor_module, "datetime", _Clock):
            Monitor._execute_paper_trades(m, [{"ticker": k, "price": v} for k, v in prices.items()])
        return out.getvalue()

    def test_one_free_slot_goes_to_the_higher_score(self):
        t = self.trader(max_positions=1)
        out = self.cycle(t, [alert("1301.T", "BUY", 4), alert("6758.T", "STRONG_BUY", 11)])
        self.assertEqual(list(t.positions), ["6758.T"])
        self.assertIn("BUY signals: 2 (bought 1, no free slot 1)", out)

    def test_two_slots_go_to_the_two_highest(self):
        t = self.trader(max_positions=2)
        self.cycle(t, [alert("1301.T", "BUY", 4), alert("2371.T", "BUY", 6),
                       alert("6758.T", "BUY", 5), alert("9984.T", "STRONG_BUY", 8)])
        self.assertEqual(sorted(t.positions), ["2371.T", "9984.T"])

    def test_a_sell_signal_frees_its_slot_for_a_buy_listed_before_it(self):
        t = self.trader(max_positions=1)
        t.positions["9984.T"] = Position("9984.T", "9984.T", 1000.0, 100, "2026-12-08 10:00:00", 5, [])
        t.cash -= 100000.0
        # 4% down: not at its stop, but a loser a STRONG_BUY may rotate out.
        out = self.cycle(t, [alert("1301.T", "STRONG_BUY", 9), alert("9984.T", "SELL", -5)],
                         {"1301.T": 1000.0, "9984.T": 960.0})
        self.assertEqual(list(t.positions), ["1301.T"])
        sells = [x for x in t.trade_log if x["action"] == "SELL"]
        # Sold on its own signal, not rotated out for the newcomer.
        self.assertEqual([(x["ticker"], x["reason"]) for x in sells], [("9984.T", "signal")])
        self.assertIn("BUY signals: 1 (bought 1)", out)

    def test_live_orders_go_out_sell_first_then_by_score(self):
        broker = Broker()
        t = self.trader(broker=broker, max_positions=3)
        t.positions["9984.T"] = Position("9984.T", "9984.T", 1000.0, 100, "2026-12-08 10:00:00", 5, [])
        self.cycle(t, [alert("1301.T", "BUY", 4), alert("6758.T", "STRONG_BUY", 11),
                       alert("9984.T", "SELL", -5), alert("2371.T", "BUY", 6)])
        self.assertEqual([(o["side"], o["ticker"]) for o in broker.placed],
                         [("SELL", "9984.T"), ("BUY", "6758.T"), ("BUY", "2371.T"), ("BUY", "1301.T")])

    def test_lunch_break_still_defers_the_buys_and_takes_the_sell(self):
        t = self.trader(max_positions=2)
        t.positions["9984.T"] = Position("9984.T", "9984.T", 1000.0, 100, "2026-12-08 10:00:00", 5, [])
        out = self.cycle(t, [alert("1301.T", "BUY", 4), alert("9984.T", "SELL", -5),
                             alert("6758.T", "STRONG_BUY", 11)], lunch=True)
        self.assertEqual(t.positions, {})
        self.assertIn("BUY signals: 2 (lunch break 2)", out)

    def test_the_alerts_of_the_cycle_keep_their_order(self):
        # signals.json and the LINE alerts read self.alerts: watchlist order stays.
        t = self.trader(max_positions=1)
        alerts = [alert("1301.T", "BUY", 4), alert("6758.T", "STRONG_BUY", 11)]
        self.cycle(t, alerts)
        self.assertEqual(tickers(alerts), ["1301.T", "6758.T"])

    def test_a_name_rotated_out_is_not_bought_back_by_a_second_rotation(self):
        # Two slots, both taken: 4063 and 8306, both losing. Three STRONG_BUYs:
        # a newcomer (9), 4063 itself (7), and another newcomer (7).
        # By score the newcomer goes first and 4063, the worst loser, is
        # rotated out for it. 4063's own STRONG_BUY then finds no slot. A
        # second rotation for it would sell 8306 and then be refused by the
        # re-entry cooldown (4063 was sold seconds ago); the check a
        # rotation makes before it sells stops that, so 8306 is kept.
        t = self.trader(max_positions=2, reentry_cooldown_days=1, rotation_enabled=True,
                        rotation_min_score_margin=2)
        for ticker, price in (("4063.T", 1000.0), ("8306.T", 1000.0)):
            t.positions[ticker] = Position(ticker, ticker, price, 100, "2026-12-08 10:00:00", 5, [])
        out = self.cycle(t, [alert("4063.T", "STRONG_BUY", 7), alert("6758.T", "STRONG_BUY", 9),
                             alert("8306.T", "BUY", 6)],
                         {"4063.T": 960.0, "8306.T": 970.0, "6758.T": 1000.0})   # 4% and 3% down: no stop
        sells = [(x["ticker"], x["reason"]) for x in t.trade_log if x["action"] == "SELL"]
        self.assertEqual(sells, [("4063.T", "rotated_out")])
        self.assertEqual(sorted(t.positions), ["6758.T", "8306.T"])
        self.assertIn("Rotation 8306.T -> 4063.T not started: the BUY would be turned down "
                      "after the sale (re-entry cooldown)", out)
        self.assertIn("BUY signals: 3 (bought 1, already held 1, re-entry cooldown 1)", out)

    def test_a_single_buy_and_no_alert_at_all(self):
        t = self.trader()
        self.assertEqual(self.cycle(t, []).count("BUY signals:"), 0)
        self.cycle(t, [alert("1301.T", "BUY", 4)])
        self.assertEqual(list(t.positions), ["1301.T"])


if __name__ == "__main__":
    unittest.main()
