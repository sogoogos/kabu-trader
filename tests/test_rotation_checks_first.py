"""A rotation asks whether the newcomer can be bought before it sells (issue #37).

_try_rotate sold the losing position and then called _buy, which could still
turn the newcomer down: re-entry cooldown, a BUY refused earlier that day, one
lot the cash does not pay for even with the proceeds of the sale, orders not
being sent. The loss was realized, the slot stayed empty, and the sale was not
announced.

Now the checks of _buy run first, on the cash as it will be after the sale
(_buy_plan, shared with _buy), and nothing is sold when the BUY would be
turned down. Paper: the sale is booked at the price the check used, so a sale
without its BUY cannot happen. Live: the fill price and the broker's answer
are not known beforehand, so that case is rarer, not gone; the sale is then
announced.

Example-config numbers (capital 1,000,000, 100,000 a position). No network;
the broker is a fake.
"""

import io
import tempfile
import unittest
from collections import Counter
from datetime import datetime
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

from kabu_trader import monitor as monitor_module
from kabu_trader.monitor import Monitor
from kabu_trader.paper_trader import PaperTrader, Position

TS = "2026-12-10 10:00:00"
CFG = {"initial_capital": 1000000, "commission_rate": 0.00088, "commission_min": 88,
       "position_size_pct": 0.1, "max_positions": 1, "shares_per_lot": 100,
       "stop_loss_pct": 0.2, "take_profit_pct": 0.5, "atr_stop_enabled": False,
       "trailing_stop_enabled": False, "max_hold_days": 0, "reentry_cooldown_days": 0,
       "rotation_enabled": True}
LOSER, NEW = "7203.T", "6758.T"
# The loser: 100 shares bought at 1,000, now 900. Sold, it brings 90,000 less
# the commission floor of 88: 89,912.
PROCEEDS = 89912.0


class _Clock(datetime):
    """The monitor's clock, fixed at TS."""

    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 10, 10, 0, 0, tzinfo=tz)


class Broker:
    """Fills every order in full at the price it is told. Its funds move
    with the fills, as the real account's do."""

    readonly = False

    def __init__(self, held, funds, fill=None):
        self.held = dict(held)
        self.funds = funds
        self.fill = dict(fill or {})     # ticker -> fill price
        self.placed = []
        self.replies = []                # queued replies (or Exceptions), else a full fill
        self.orders = []
        self.calls = Counter()

    def place_order(self, **kw):
        self.placed.append(kw)
        reply = self.replies.pop(0) if self.replies else None
        if isinstance(reply, Exception):
            raise reply
        if reply is None:
            price = self.fill.get(kw["ticker"], 1000.0)
            reply = {"order_id": str(len(self.placed)), "status": "Filled",
                     "filled_shares": kw["shares"], "avg_fill_price": price}
        filled = reply.get("filled_shares", 0)
        value = filled * reply.get("avg_fill_price", 0.0)
        if kw["side"] == "SELL":
            self.held[kw["ticker"]] = self.held.get(kw["ticker"], 0) - filled
            self.funds += value
        else:
            self.held[kw["ticker"]] = self.held.get(kw["ticker"], 0) + filled
            self.funds -= value
        return dict(reply)

    def get_positions(self, fresh=False):
        self.calls["positions"] += 1
        return [{"ticker": t, "shares": s} for t, s in self.held.items() if s]

    def get_position_shares(self, ticker, fresh=True):
        return self.held.get(ticker, 0)

    def get_orders(self):
        self.calls["orders"] += 1
        return list(self.orders)

    def get_order_status(self, order_id):
        return {}

    def get_account_summary(self):
        self.calls["summary"] += 1
        return {"AvailableFunds": self.funds}


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.out = io.StringIO()
        ctx = redirect_stdout(self.out)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def trader(self, broker=None, cash=0.0, order_gate=None, **cfg):
        for old in Path(self._tmp.name).iterdir():
            old.unlink()
        self.notify = mock.MagicMock(return_value=True)
        t = PaperTrader({**CFG, **cfg}, state_dir=Path(self._tmp.name), live_broker=broker,
                        notify=self.notify, order_gate=order_gate)
        t.positions[LOSER] = Position(LOSER, "Loser", 1000.0, 100, "2026-12-08 10:00:00", 5, [])
        t.cash = cash
        return t

    @staticmethod
    def strong_buy(t, price=1000.0, score=8, ts=TS, loser_at=900.0):
        return t.process_signal(NEW, "New", "STRONG_BUY", score, price, ["r"], ts,
                                current_prices={NEW: price, LOSER: loser_at})

    def kept(self, t, code, **kw):
        """Nothing was sold or bought, and the outcome is `code`."""
        before = (t.cash, {k: v.shares for k, v in t.positions.items()}, len(t.trade_log))
        self.assertIsNone(self.strong_buy(t, **kw))
        self.assertEqual(t.buy_outcome, code)
        self.assertEqual((t.cash, {k: v.shares for k, v in t.positions.items()}, len(t.trade_log)), before)
        self.assertIsNone(t.rotated_out)

    def rotated(self, t, **kw):
        trade = self.strong_buy(t, **kw)
        self.assertEqual((trade or {}).get("action"), "BUY")
        self.assertEqual(list(t.positions), [NEW])
        self.assertEqual([x["reason"] for x in t.trade_log if x["action"] == "SELL"], ["rotated_out"])
        self.assertEqual(t.rotated_out["ticker"], LOSER)
        self.assertEqual(t.buy_outcome, "bought")
        return trade


class PaperTests(_Case):
    def test_a_lot_the_cash_does_not_pay_for_after_the_sale_keeps_the_loser(self):
        t = self.trader(cash=0.0)
        self.kept(t, "cash")
        self.assertIn(f"Rotation {LOSER} -> {NEW} not started: the BUY would be turned down "
                      f"after the sale (not enough cash)", self.out.getvalue())

    def test_the_proceeds_count_toward_the_buy(self):
        # 20,000 alone does not buy a lot of 100,000; with the proceeds it does.
        t = self.trader(cash=20000.0)
        self.rotated(t)
        self.assertAlmostEqual(t.cash, 20000.0 + PROCEEDS - 100088.0)

    def test_the_edge_is_the_cost_of_the_buy_to_the_yen(self):
        # One lot at 1,000 costs 100,000 + 88. With the proceeds of 89,912
        # that takes 10,176 of cash: enough, and one yen less is not.
        t = self.trader(cash=10176.0)
        self.rotated(t)
        self.assertAlmostEqual(t.cash, 0.0)
        t = self.trader(cash=10175.0)
        self.kept(t, "cash")

    def test_re_entry_cooldown_keeps_the_loser(self):
        t = self.trader(cash=600000.0, reentry_cooldown_days=30)
        t.last_exit[NEW] = "2026-12-09 10:00:00"
        self.kept(t, "cooldown")
        self.assertIn("(re-entry cooldown)", self.out.getvalue())

    def test_a_sale_is_always_followed_by_its_buy(self):
        # Whatever the cash and the prices: either nothing happens, or the
        # loser is sold AND the newcomer bought.
        done = Counter()
        for cash in range(0, 130001, 2500):
            for price in (300.0, 899.0, 900.0, 999.0, 1000.0, 1001.0, 1100.0, 2400.0):
                for loser_at in (700.0, 900.0, 979.0):
                    t = self.trader(cash=float(cash))
                    trade = self.strong_buy(t, price=price, loser_at=loser_at)
                    sold = LOSER not in t.positions
                    bought = NEW in t.positions
                    self.assertEqual(sold, bought, (cash, price, loser_at, t.buy_outcome))
                    self.assertEqual(trade is not None, bought)
                    self.assertGreaterEqual(t.cash, 0.0)
                    done["rotated" if sold else t.buy_outcome] += 1
        # Both happen in this grid, or it proves nothing.
        self.assertGreater(done["rotated"], 100)
        self.assertGreater(done["cash"], 100)

    def test_the_sale_of_one_signal_is_forgotten_at_the_next(self):
        t = self.trader(cash=20000.0)
        self.rotated(t)
        t.process_signal("9984.T", "Other", "BUY", 5, 1000.0, ["r"], TS, current_prices={})
        self.assertIsNone(t.rotated_out)

    def test_the_position_cap_and_a_failing_save_are_still_asked_first(self):
        t = self.trader(cash=600000.0, max_position_pct=0.25)
        self.kept(t, "position_cap", price=2501.0)
        t = self.trader(cash=600000.0)
        t.save_failing = True
        self.kept(t, "ledger_not_ready")


class LiveTests(_Case):
    def live(self, funds, cash=600000.0, order_gate=None, **cfg):
        self.broker = Broker({LOSER: 100}, funds, fill={LOSER: 900.0, NEW: 1000.0})
        return self.trader(self.broker, cash=cash, order_gate=order_gate, **cfg)

    def test_funds_the_broker_does_not_have_keep_the_loser(self):
        # The ledger's cash would pay; the broker's funds, with the proceeds
        # and the 5% price buffer, do not reach one lot.
        t = self.live(funds=0.0)
        self.kept(t, "cash_buffer")
        self.assertEqual(self.broker.placed, [])
        self.assertIn("(not enough cash with the price buffer)", self.out.getvalue())
        # No BUY was being skipped: the line of a skipped BUY is not printed.
        self.assertNotIn("Live BUY", self.out.getvalue())

    def test_the_brokers_funds_must_cover_the_buy_as_they_stand(self):
        # One lot with the buffer and commission: 1,050 x 100 x 1.00088 = 105,092.4.
        # The proceeds of the sale (89,912) are not counted on the broker's
        # side: its funds may not show them when the BUY is checked again.
        t = self.live(funds=105093.0)
        self.rotated(t)
        self.assertEqual([(o["side"], o["ticker"], o["shares"]) for o in self.broker.placed],
                         [("SELL", LOSER, 100), ("BUY", NEW, 100)])
        t = self.live(funds=105092.0)      # 40 sen short
        self.kept(t, "cash_buffer")
        self.assertEqual(self.broker.placed, [])
        t = self.live(funds=105092.0 - 89912.0 + 1000.0)   # would reach only with the proceeds
        self.kept(t, "cash_buffer")
        self.assertEqual(self.broker.placed, [])

    def test_the_ledgers_cash_counts_the_proceeds(self):
        # The ledger's cash alone does not pay for the lot; with the proceeds
        # it does, and the broker's funds cover it anyway.
        t = self.live(funds=1e7, cash=20000.0)
        self.rotated(t)
        t = self.live(funds=1e7, cash=0.0)
        self.kept(t, "cash")
        self.assertEqual(self.broker.placed, [])

    def test_funds_that_do_not_show_the_proceeds_after_the_sale_still_buy(self):
        # The broker's funds lag: the sale is not credited when _buy asks
        # again. The BUY goes through, because the check did not count on it.
        t = self.live(funds=105093.0)
        credit = self.broker.place_order

        def lagging(**kw):
            before = self.broker.funds
            reply = credit(**kw)
            if kw["side"] == "SELL":
                self.broker.funds = before
            return reply
        self.broker.place_order = lagging
        self.rotated(t)

    def test_a_buy_that_would_not_be_sent_keeps_the_loser(self):
        gate = mock.MagicMock(side_effect=lambda side: "outside the session" if side == "BUY" else None)
        t = self.live(funds=1e7, order_gate=gate)
        self.kept(t, "not_sent")
        self.assertEqual(self.broker.placed, [])
        # No order was tried: the line says "would not", not "not sent".
        self.assertIn(f"Live BUY {NEW} would not be sent: outside the session", self.out.getvalue())

    def test_a_read_only_broker_keeps_the_loser(self):
        t = self.live(funds=1e7)
        self.broker.readonly = True
        self.kept(t, "not_sent")
        self.assertEqual(self.broker.placed, [])

    def test_a_ledger_on_hold_keeps_the_loser_without_an_alert(self):
        # The SELL used to be tried, held back, and alerted as an exit that
        # was not sent.
        t = self.live(funds=1e7)
        t.ledger_recovery = {"reason": "state.json unusable"}
        self.assertTrue(t.orders_on_hold)
        self.kept(t, "ledger_not_ready")
        self.assertEqual(self.broker.placed, [])
        self.notify.assert_not_called()

    def test_a_buy_refused_earlier_today_keeps_the_loser(self):
        t = self.live(funds=1e7)
        t._buy_rejected_on[NEW] = TS[:10]
        self.kept(t, "refused_today")
        self.assertEqual(self.broker.placed, [])

    def test_the_check_does_not_ask_for_the_order_list(self):
        t = self.live(funds=0.0)
        self.kept(t, "cash_buffer")
        self.assertEqual(self.broker.calls["orders"], 0)
        # A rotation that goes through reads it once: in _buy, as any BUY does.
        t = self.live(funds=1e7)
        self.rotated(t)
        self.assertEqual(self.broker.calls["orders"], 1)

    def test_a_working_buy_is_held_back_from_the_brokers_funds(self):
        # Another BUY is still working: its cash is spoken for. The broker's
        # figure of 120,000 is not what a newcomer can use.
        t = self.live(funds=120000.0, max_positions=2)
        t.pending_orders["9984.T"] = {"order_id": "9", "side": "BUY", "shares": 100, "filled": 0,
                                      "filled_value": 0.0, "signal_price": 1000.0,
                                      "submitted_at": TS}
        self.broker.orders = [{"order_id": "9", "ticker": "9984.T", "side": "BUY", "shares": 100,
                               "status": "Submitted", "filled": 0, "remaining": 100}]
        # 120,000 - 105,000 held back = 15,000: under one lot with the buffer.
        self.kept(t, "cash_buffer")
        self.assertEqual(self.broker.placed, [])
        # The figure without the order list is the one with it, when the
        # broker's list shows what the ledger tracks.
        self.assertAlmostEqual(t._live_buy_budget(read_orders=False), t._live_buy_budget())
        self.assertAlmostEqual(t._live_buy_budget(read_orders=False), 15000.0)

    def test_what_remains_the_broker_refuses_the_buy_after_the_sale(self):
        # Nothing known beforehand stood in the way. The sale is booked and
        # kept for the monitor to announce.
        t = self.live(funds=1e7)
        self.broker.replies = [None, RuntimeError("order rejected")]
        self.assertIsNone(self.strong_buy(t))
        self.assertEqual(t.buy_outcome, "refused")
        self.assertEqual(t.positions, {})
        self.assertEqual((t.rotated_out["ticker"], t.rotated_out["reason"], t.rotated_out["shares"]),
                         (LOSER, "rotated_out", 100))

    def test_a_sell_that_is_still_working_is_not_followed_by_the_buy(self):
        t = self.live(funds=1e7)
        self.broker.replies = [{"order_id": "41", "status": "Submitted", "filled_shares": 0,
                                "avg_fill_price": 0.0}]
        self.assertIsNone(self.strong_buy(t))
        self.assertEqual([o["side"] for o in self.broker.placed], ["SELL"])
        self.assertEqual(t.buy_outcome, "no_slot")
        self.assertIsNone(t.rotated_out)
        self.assertEqual(list(t.positions), [LOSER])

    def test_the_filled_part_of_a_sell_is_kept_for_the_monitor(self):
        t = self.live(funds=1e7)
        t.positions[LOSER].shares = 200
        self.broker.held[LOSER] = 200
        self.broker.replies = [{"order_id": "41", "status": "Submitted", "filled_shares": 100,
                                "avg_fill_price": 900.0}]
        self.assertIsNone(self.strong_buy(t))
        self.assertEqual([o["side"] for o in self.broker.placed], ["SELL"])
        self.assertEqual((t.rotated_out["ticker"], t.rotated_out["shares"]), (LOSER, 100))
        self.assertEqual(t.positions[LOSER].shares, 100)


class MonitorTests(_Case):
    def cycle(self, t, alerts, prices, notify_trades=True):
        m = mock.MagicMock()
        m.tz = ZoneInfo("Asia/Tokyo")
        m.currency_symbol = "¥"
        m.names = {LOSER: "Loser", NEW: "New"}
        m.alerts = alerts
        m.paper_trader = t
        m.config = {"line": {"notify_paper_trades": notify_trades}}
        m._mode_label, m._mode_tag, m.market_name = "Paper", "PAPER", "JP"
        m._is_lunch_break.return_value = False
        with mock.patch.object(monitor_module, "datetime", _Clock):     # not the day the test runs on
            Monitor._execute_paper_trades(m, [{"ticker": k, "price": v} for k, v in prices.items()])
        printed = [str(c.args[0]) for c in m.console.print.call_args_list]
        subjects = [c.args[0] for c in m._notify.call_args_list]
        return printed, subjects

    ALERT = [{"ticker": NEW, "signal": "STRONG_BUY", "score": 8, "reasons": []}]
    PRICES = {NEW: 1000.0, LOSER: 900.0}

    def test_a_rotation_announces_the_sale_and_the_buy(self):
        t = self.trader(cash=20000.0)
        printed, subjects = self.cycle(t, self.ALERT, self.PRICES)
        sells = [p for p in printed if "SELL:" in p]
        self.assertEqual(len(sells), 1)
        self.assertIn(f"Loser ({LOSER}) @ ¥900.00", sells[0])
        self.assertIn("(-10.0%) (rotated out)", sells[0])
        self.assertEqual(len([p for p in printed if "BUY:" in p]), 1)
        self.assertEqual(len(subjects), 2)
        self.assertIn(f"Paper SELL Loser ({LOSER}) -10.0%", subjects[0])
        self.assertIn(f"Paper BUY New ({NEW})", subjects[1])

    def test_a_rotation_that_is_not_started_announces_nothing(self):
        t = self.trader(cash=0.0)
        printed, subjects = self.cycle(t, self.ALERT, self.PRICES)
        self.assertEqual([p for p in printed if "SELL:" in p or "BUY:" in p], [])
        self.assertEqual(subjects, [])
        self.assertIn("BUY signals: 1 (not enough cash 1)", self.out.getvalue())
        self.assertEqual(list(t.positions), [LOSER])

    def test_a_sale_whose_buy_did_not_follow_is_announced(self):
        broker = Broker({LOSER: 100}, 1e7, fill={LOSER: 900.0})
        broker.replies = [None, RuntimeError("order rejected")]
        t = self.trader(broker, cash=600000.0)
        printed, subjects = self.cycle(t, self.ALERT, self.PRICES)
        self.assertEqual(len([p for p in printed if "SELL:" in p and "(rotated out)" in p]), 1)
        self.assertEqual([p for p in printed if "BUY:" in p], [])
        self.assertEqual(len([s for s in subjects if "SELL" in s]), 1)
        self.assertIn("BUY signals: 1 (refused by the broker 1)", self.out.getvalue())

    def test_an_ordinary_sell_is_announced_once(self):
        t = self.trader(cash=0.0)
        printed, subjects = self.cycle(
            t, [{"ticker": LOSER, "signal": "SELL", "score": -5, "reasons": []}], {LOSER: 900.0})
        sells = [p for p in printed if "SELL:" in p]
        self.assertEqual(len(sells), 1)
        self.assertNotIn("rotated out", sells[0])
        self.assertEqual(len(subjects), 1)

    def test_muted_trade_messages_stay_muted(self):
        t = self.trader(cash=20000.0)
        printed, subjects = self.cycle(t, self.ALERT, self.PRICES, notify_trades=False)
        self.assertEqual(len([p for p in printed if "SELL:" in p]), 1)
        self.assertEqual(subjects, [])


if __name__ == "__main__":
    unittest.main()
