"""A loss beyond five times the stop: a split to apply, or a real gap to sell.

Regression for issue #38: check_stop_loss_take_profit skipped such a position
on every check, to avoid a fake stop-out on a split the ledger did not know
yet. It printed a warning and nothing else: no stop, no trailing stop, no time
exit, no alert, for as long as the loss stayed beyond the floor. And the
corporate-actions data that would have settled it was cached for 7 days, with
a failed fetch cached as "no events".

No network; the broker, the notifier and yfinance are fakes. Amounts are made
up.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from kabu_trader import cli, corporate_actions, monitor as monitor_module
from kabu_trader.corporate_actions import CorporateActionsTracker
from kabu_trader.monitor import Monitor
from kabu_trader.paper_trader import PaperTrader

TS = "2026-12-10 10:00:00"
NEXT_DAY = "2026-12-11 09:00:00"
# Flat 4% stop, so the floor is -20%.
CFG = {"initial_capital": 1000000, "commission_rate": 0.001,
       "position_size_pct": 0.1, "max_positions": 3, "shares_per_lot": 100,
       "stop_loss_pct": 0.04, "take_profit_pct": 0.5, "atr_stop_enabled": False,
       "trailing_stop_enabled": False, "max_hold_days": 30,
       "reentry_cooldown_days": 0, "dividend_tax_rate": 0.0}
NO_EVENTS = {"splits": [], "dividends": []}
SPLIT_2 = {"splits": [{"date": "2026-12-10", "ratio": 2.0}], "dividends": []}


def _position(entry_date="2026-12-01 09:05:00", **extra):
    return {"ticker": "7203.T", "name": "Toyota", "entry_price": 1000.0,
            "shares": 100, "entry_date": entry_date, "signal_score": 8,
            "reasons": ["r"], **extra}


class _Lookup:
    """Stands in for Monitor.fresh_corporate_actions."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def __call__(self, ticker, since):
        self.calls.append((ticker, since))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class _Broker:
    readonly = False

    def __init__(self, held, reply=None):
        self.held = dict(held)
        self.reply = reply or {"order_id": "1", "status": "Filled",
                               "filled_shares": 100, "avg_fill_price": 790.0}
        self.calls = []
        self.positions_error = None

    def get_positions(self, fresh=False):
        self.calls.append(("get_positions",))
        if self.positions_error:
            raise self.positions_error
        return [{"ticker": t, "shares": s, "avg_cost": 0.0} for t, s in self.held.items()]

    def get_position_shares(self, ticker, fresh=True):
        self.calls.append(("get_position_shares", ticker))
        return self.held.get(ticker, 0)

    def place_order(self, ticker, side, shares, order_type="MKT", limit_price=None):
        self.calls.append(("place_order", side, ticker, shares))
        return dict(self.reply, ticker=ticker, side=side, shares=shares,
                    filled_shares=min(shares, self.reply["filled_shares"])
                    if self.reply["status"] == "Filled" else self.reply["filled_shares"])

    def get_order_status(self, order_id):
        return dict(self.reply)

    def cancel_order(self, order_id):
        self.calls.append(("cancel_order", order_id))
        return True

    def get_account_summary(self):
        return {}

    def orders(self):
        return [c[1:] for c in self.calls if c[0] == "place_order"]


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.alerts = []

    def _seed(self, **position):
        state = {"initial_capital": 1000000, "cash": 900000,
                 "positions": {"7203.T": _position(**position)}, "trade_log": [],
                 "daily_snapshots": [], "last_exit": {}, "pending_orders": {}}
        (self.dir / "state.json").write_text(json.dumps(state), encoding="utf-8")

    def _trader(self, lookup=None, broker=None, cfg=None):
        def notify(subject, message, force_email=False):
            self.alerts.append((subject, message))
            return True
        return PaperTrader({**CFG, **(cfg or {})}, state_dir=self.dir,
                           live_broker=broker, notify=notify,
                           order_gate=(lambda side: None) if broker else None,
                           corp_action_lookup=lookup)

    def _subjects(self):
        return [s for s, _ in self.alerts]


class PaperLedgerTests(_Case):
    """No broker: the corporate-actions data alone decides."""

    def test_just_above_the_floor_is_an_ordinary_stop_and_asks_nothing(self):
        self._seed()
        lookup = _Lookup(NO_EVENTS)
        t = self._trader(lookup)
        (sold,) = t.check_stop_loss_take_profit({"7203.T": 801.0}, TS)    # -19.9%
        self.assertEqual(sold["reason"], "stop_loss")
        self.assertEqual(lookup.calls, [])
        self.assertEqual(self.alerts, [])

    def test_at_the_floor_with_no_split_it_is_held_the_first_day_and_sold_the_next(self):
        for price in (800.0, 790.0, 500.0):            # -20.0%, -21%, -50%
            with self.subTest(price=price):
                self.setUp()
                self._seed()
                lookup = _Lookup(NO_EVENTS)
                t = self._trader(lookup)
                # Day one: probably real, but a split whose data is late looks
                # the same. Alert, no sale, however often it is checked.
                for minute in range(5):
                    self.assertEqual(t.check_stop_loss_take_profit(
                        {"7203.T": price}, f"2026-12-10 10:0{minute}:00"), [])
                self.assertIn("7203.T", t.positions)
                self.assertEqual(lookup.calls[0], ("7203.T", "2026-12-01 09:05:00"))
                (subject, message), = self.alerts
                self.assertIn("Exit WITHHELD today, probably a real loss: 7203.T", subject)
                self.assertIn("no split to apply", message)
                self.assertIn("Sell by hand if it is real", message)
                self.assertIn("From the next trading day", message)
                # Day two, same answers: sold.
                (sold,) = t.check_stop_loss_take_profit({"7203.T": price}, NEXT_DAY)
                self.assertEqual((sold["reason"], sold["shares"]), ("stop_loss", 100))
                self.assertNotIn("7203.T", t.positions)
                subject, message = self.alerts[-1]
                self.assertIn("Gap through the stop: 7203.T", subject)
                self.assertIn("A stop-loss exit is due", message)
                self.assertNotIn("Selling", message)       # no promise that it went out
                self.assertEqual(len(self.alerts), 2)

    def test_buying_the_same_ticker_again_starts_with_a_clean_first_day(self):
        # Sold on day two; bought again later; another gap. The earlier
        # episode must not make this one's first day look like a later day.
        self._seed()
        lookup = _Lookup(NO_EVENTS)
        t = self._trader(lookup)
        t.check_stop_loss_take_profit({"7203.T": 790.0}, TS)
        (sold,) = t.check_stop_loss_take_profit({"7203.T": 790.0}, NEXT_DAY)
        self.assertEqual(sold["reason"], "stop_loss")
        bought = t.process_signal("7203.T", "Toyota", "STRONG_BUY", 8, 800.0, ["r"],
                                  "2026-12-11 09:05:00")
        self.assertEqual(bought["action"], "BUY")
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 600.0},
                                                       "2026-12-11 09:06:00"), [])
        self.assertIn("7203.T", t.positions)
        self.assertIn("Exit WITHHELD today", self._subjects()[-1])
        self.assertNotIn("extreme_loss_first_seen",
                         json.loads((self.dir / "state.json").read_text(encoding="utf-8"))
                         ["positions"]["7203.T"])              # never written to the ledger

    def test_a_restart_starts_the_first_day_again(self):
        # The first day is kept in memory only. Losing it must err towards
        # holding, never towards selling.
        self._seed()
        t = self._trader(_Lookup(NO_EVENTS))
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 790.0}, TS), [])
        restarted = self._trader(_Lookup(NO_EVENTS))
        self.assertEqual(restarted.check_stop_loss_take_profit({"7203.T": 790.0}, NEXT_DAY), [])
        (sold,) = restarted.check_stop_loss_take_profit({"7203.T": 790.0}, "2026-12-14 09:00:00")
        self.assertEqual(sold["reason"], "stop_loss")

    def test_the_first_day_starts_again_after_the_loss_was_ordinary_in_between(self):
        # Blocked stop (session gate) keeps the position; it recovers above
        # the floor, then gaps again days later: that is a new first day.
        self._seed()
        gate = {"reason": "closed"}
        t = PaperTrader(CFG, state_dir=self.dir, live_broker=_Broker({"7203.T": 100}),
                        notify=lambda s, m, force_email=False: self.alerts.append((s, m)) or True,
                        order_gate=lambda side: gate["reason"],
                        corp_action_lookup=_Lookup(NO_EVENTS))
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 790.0}, TS), [])
        self.assertEqual(t.positions["7203.T"].extreme_loss_first_seen, "2026-12-10")
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 900.0}, NEXT_DAY), [])  # -10%, gated
        self.assertIsNone(t.positions["7203.T"].extreme_loss_first_seen)
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 780.0}, "2026-12-14 09:00:00"), [])
        self.assertIn("Exit WITHHELD today", self.alerts[-1][0])
        gate["reason"] = None
        (sold,) = t.check_stop_loss_take_profit({"7203.T": 780.0}, "2026-12-15 09:00:00")
        self.assertEqual(sold["reason"], "stop_loss")

    def test_a_split_in_the_data_is_applied_and_nothing_is_sold(self):
        self._seed(entry_atr=20.0, high_water_mark=1040.0)
        lookup = _Lookup(SPLIT_2)
        t = self._trader(lookup, cfg={"atr_stop_enabled": True, "atr_stop_multiple": 2.0,
                                      "atr_stop_min_pct": 0.04, "atr_stop_max_pct": 0.10})
        self.assertAlmostEqual(t._effective_stop_pct(t.positions["7203.T"]), 0.04)
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 505.0}, TS), [])
        pos = t.positions["7203.T"]
        self.assertEqual((pos.entry_price, pos.shares), (500.0, 200))
        self.assertEqual(pos.high_water_mark, 520.0)
        self.assertEqual(pos.entry_atr, 10.0)                  # in price units too
        self.assertAlmostEqual(t._effective_stop_pct(pos), 0.04)   # same stop in %
        self.assertEqual(pos.last_adjusted_at, "2026-12-10")
        self.assertEqual([r["action"] for r in t.trade_log], ["ADJUST_SPLIT"])
        (subject, message), = self.alerts
        self.assertIn("Corporate action applied: 7203.T", subject)
        self.assertIn("split 2:1 on 2026-12-10", message)
        # saved: a restart sees the adjusted position and asks nothing
        again = self._trader(_Lookup(NO_EVENTS))
        self.assertEqual(again.positions["7203.T"].shares, 200)
        self.assertEqual(again.check_stop_loss_take_profit({"7203.T": 505.0}, TS), [])

    def test_after_the_split_is_applied_the_ordinary_stop_still_works(self):
        # 2:1 split and, on the adjusted numbers, a 6% loss: sold on the same
        # check, all 200 post-split shares, at the adjusted entry.
        self._seed()
        t = self._trader(_Lookup(SPLIT_2))
        (sold,) = t.check_stop_loss_take_profit({"7203.T": 470.0}, TS)
        self.assertEqual((sold["reason"], sold["shares"], sold["entry_price"]),
                         ("stop_loss", 200, 500.0))
        self.assertAlmostEqual(sold["pnl_pct"], -6.0, places=1)
        self.assertEqual(self._subjects(), ["[kabu-trader] Corporate action applied: 7203.T"])

    def test_a_split_plus_a_real_gap_is_treated_as_a_real_gap_on_the_adjusted_numbers(self):
        # 2:1 split, then down 30% on the adjusted numbers: still beyond the
        # floor after the split is applied. Held the first day, sold the next.
        self._seed()
        lookup = _Lookup(SPLIT_2)
        t = self._trader(lookup)
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 350.0}, TS), [])
        self.assertEqual(t.positions["7203.T"].shares, 200)        # the split was applied
        self.assertIn("Exit WITHHELD today", self._subjects()[-1])
        lookup.answer = NO_EVENTS                                   # nothing new after it
        (sold,) = t.check_stop_loss_take_profit({"7203.T": 350.0}, NEXT_DAY)
        self.assertEqual((sold["reason"], sold["shares"]), ("stop_loss", 200))
        self.assertIn("Gap through the stop", self._subjects()[-1])

    def test_dividends_alone_do_not_explain_it(self):
        self._seed()
        lookup = _Lookup({"splits": [], "dividends": [{"date": "2026-12-09", "amount": 10.0}]})
        t = self._trader(lookup)
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 780.0}, TS), [])
        self.assertEqual(t.positions["7203.T"].entry_price, 990.0)   # the dividend was applied
        lookup.answer = NO_EVENTS
        (sold,) = t.check_stop_loss_take_profit({"7203.T": 780.0}, NEXT_DAY)
        self.assertEqual(sold["reason"], "stop_loss")
        self.assertEqual(sold["entry_price"], 990.0)
        self.assertEqual([r["action"] for r in t.trade_log], ["DIVIDEND", "SELL"])

    def test_data_that_cannot_be_read_holds_and_alerts_once_a_day(self):
        for label, answer in (("returns None", None), ("raises", RuntimeError("yahoo down"))):
            with self.subTest(label):
                self.setUp()
                self._seed()
                lookup = _Lookup(answer)
                t = self._trader(lookup)
                for minute in range(5):
                    self.assertEqual(t.check_stop_loss_take_profit(
                        {"7203.T": 780.0}, f"2026-12-10 10:0{minute}:00"), [])
                self.assertIn("7203.T", t.positions)
                self.assertEqual(len(lookup.calls), 5)          # asked again each time
                (subject, message), = self.alerts
                self.assertIn("Exit WITHHELD, possible split: 7203.T", subject)
                self.assertIn("could not be read", message)
                self.assertIn("sell by hand", message)
                t.check_stop_loss_take_profit({"7203.T": 780.0}, "2026-12-11 09:00:00")
                self.assertEqual(len(self.alerts), 2)           # next day: once more

    def test_a_later_day_sells_as_soon_as_the_data_answers(self):
        self._seed()
        lookup = _Lookup(None)
        t = self._trader(lookup)
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 780.0}, TS), [])
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 780.0}, NEXT_DAY), [])
        lookup.answer = NO_EVENTS
        (sold,) = t.check_stop_loss_take_profit({"7203.T": 780.0}, "2026-12-11 09:01:00")
        self.assertEqual(sold["reason"], "stop_loss")
        self.assertEqual([s.split("] ")[1].split(":")[0] for s in self._subjects()],
                         ["Exit WITHHELD, possible split", "Exit WITHHELD, possible split",
                          "Gap through the stop"])

    def test_answers_that_come_and_go_alert_once_each_per_day(self):
        # The data readable on one check and not on the next, all day.
        self._seed()
        lookup = _Lookup(None)
        t = self._trader(lookup)
        for minute in range(20):
            lookup.answer = None if minute % 2 else NO_EVENTS
            t.check_stop_loss_take_profit({"7203.T": 780.0}, f"2026-12-10 10:{minute:02d}:00")
        self.assertEqual(sorted(s.split("] ")[1].split(":")[0] for s in self._subjects()),
                         ["Exit WITHHELD today, probably a real loss",
                          "Exit WITHHELD, possible split"])

    def test_without_a_lookup_it_holds_as_before_but_says_so(self):
        self._seed()
        t = self._trader(lookup=None)
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 780.0}, TS), [])
        self.assertIn("7203.T", t.positions)
        self.assertEqual(len(self.alerts), 1)

    def test_a_position_past_its_time_limit_is_no_longer_stuck_behind_the_guard(self):
        # Held 70 days (limit 30) at -21%: this was never exited at all, and
        # nobody was told. Now: an alert at once, and out the next day.
        self._seed(entry_date="2026-10-01 09:05:00")
        t = self._trader(_Lookup(NO_EVENTS))
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 790.0}, TS), [])
        self.assertEqual(len(self.alerts), 1)
        (sold,) = t.check_stop_loss_take_profit({"7203.T": 790.0}, NEXT_DAY)
        self.assertEqual(sold["reason"], "stop_loss")
        self.assertEqual(len(t.positions), 0)

    def test_a_held_position_gets_no_exit_of_any_kind(self):
        # While it may be a split, the time exit must not sell either: the
        # share count and the price are the things in doubt.
        self._seed(entry_date="2026-10-01 09:05:00")
        t = self._trader(_Lookup(None))
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 790.0}, TS), [])

    def test_other_positions_are_checked_as_usual(self):
        self._seed()
        s = json.loads((self.dir / "state.json").read_text(encoding="utf-8"))
        s["positions"]["6758.T"] = {**_position(), "ticker": "6758.T", "name": "Sony"}
        (self.dir / "state.json").write_text(json.dumps(s), encoding="utf-8")
        t = self._trader(_Lookup(None))
        sold = t.check_stop_loss_take_profit({"7203.T": 780.0, "6758.T": 950.0}, TS)
        self.assertEqual([(a["ticker"], a["reason"]) for a in sold], [("6758.T", "stop_loss")])
        self.assertIn("7203.T", t.positions)


class LiveLedgerTests(_Case):
    """With a broker, a real loss needs the data and the share count to agree."""

    def test_no_split_and_the_same_share_count_sells_from_the_second_day(self):
        self._seed()
        broker = _Broker({"7203.T": 100})
        t = self._trader(_Lookup(NO_EVENTS), broker)
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 790.0}, TS), [])
        self.assertEqual(broker.orders(), [])
        (subject, message), = self.alerts
        self.assertIn("Exit WITHHELD today, probably a real loss: 7203.T", subject)
        self.assertIn("the broker holds 100 shares, as the ledger does", message)
        (sold,) = t.check_stop_loss_take_profit({"7203.T": 790.0}, NEXT_DAY)
        self.assertEqual(sold["reason"], "stop_loss")
        self.assertEqual(broker.orders(), [("SELL", "7203.T", 100)])
        self.assertIn("Gap through the stop: 7203.T", self.alerts[-1][0])

    def test_a_split_on_its_ex_date_is_not_sold_when_data_and_broker_are_both_behind(self):
        # TSE: the price is divided on the ex-date, the new shares are
        # credited on the effective date two business days later, and the
        # data can be late on the day. "No split, same count" all day long.
        self._seed()
        broker = _Broker({"7203.T": 100})
        lookup = _Lookup(NO_EVENTS)
        t = self._trader(lookup, broker)
        for minute in range(30):
            self.assertEqual(t.check_stop_loss_take_profit(
                {"7203.T": 505.0}, f"2026-12-10 10:{minute:02d}:00"), [])
        self.assertEqual(broker.orders(), [])
        self.assertEqual(len(self.alerts), 1)
        # next morning the data has it: applied, nothing sold
        lookup.answer = SPLIT_2
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 505.0}, NEXT_DAY), [])
        self.assertEqual(t.positions["7203.T"].shares, 200)
        self.assertEqual(broker.orders(), [])

    def test_a_different_share_count_at_the_broker_holds_even_if_the_data_shows_nothing(self):
        # The split is at the broker already (100 -> 200) and not in the data
        # yet. Selling the ledger's 100 here is the fake stop-out.
        self._seed()
        broker = _Broker({"7203.T": 200})
        lookup = _Lookup(NO_EVENTS)
        t = self._trader(lookup, broker)
        for minute in range(3):
            self.assertEqual(t.check_stop_loss_take_profit(
                {"7203.T": 505.0}, f"2026-12-10 10:0{minute}:00"), [])
        self.assertEqual(broker.orders(), [])
        (subject, message), = self.alerts
        self.assertIn("Exit WITHHELD, possible split: 7203.T", subject)
        self.assertIn("the broker holds 200 shares, the ledger 100", message)
        # the data catches up: applied, counts agree, nothing is sold
        lookup.answer = SPLIT_2
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 505.0},
                                                       "2026-12-10 10:10:00"), [])
        self.assertEqual(t.positions["7203.T"].shares, 200)
        self.assertEqual(broker.orders(), [])
        self.assertIn("Corporate action applied", self._subjects()[-1])

    def test_unreadable_data_holds_even_when_the_share_count_is_the_same(self):
        self._seed()
        broker = _Broker({"7203.T": 100})
        t = self._trader(_Lookup(None), broker)
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 790.0}, TS), [])
        self.assertEqual(broker.orders(), [])
        (subject, message), = self.alerts
        self.assertIn("Exit WITHHELD, possible split", subject)
        self.assertIn("could not be read", message)
        self.assertIn("as the ledger does", message)
        # the next day too: without an answer from the data it is not sold
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 790.0}, NEXT_DAY), [])
        self.assertEqual(broker.orders(), [])

    def test_an_unreadable_share_count_holds(self):
        self._seed()
        broker = _Broker({"7203.T": 100})
        broker.positions_error = RuntimeError("positions feed down")
        t = self._trader(_Lookup(NO_EVENTS), broker)
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 790.0}, TS), [])
        self.assertEqual(broker.orders(), [])
        (subject, message), = self.alerts
        self.assertIn("Exit WITHHELD, possible split", subject)    # not "probably real"
        self.assertIn("share count could not be read", message)
        # the next day too: an unreadable count is never "the same count"
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 790.0}, NEXT_DAY), [])
        self.assertEqual(broker.orders(), [])
        self.assertEqual([s for s in self._subjects() if "Gap through the stop" in s], [])
        self.assertEqual(len(self.alerts), 2)

    def test_a_changed_situation_alerts_again_the_same_one_does_not(self):
        self._seed()
        broker = _Broker({"7203.T": 200})
        lookup = _Lookup(None)
        t = self._trader(lookup, broker)
        t.check_stop_loss_take_profit({"7203.T": 505.0}, TS)
        t.check_stop_loss_take_profit({"7203.T": 505.0}, "2026-12-10 10:01:00")
        self.assertEqual(len(self.alerts), 1)
        lookup.answer = NO_EVENTS                 # the data now answers: a new situation
        t.check_stop_loss_take_profit({"7203.T": 505.0}, "2026-12-10 10:02:00")
        t.check_stop_loss_take_profit({"7203.T": 505.0}, "2026-12-10 10:03:00")
        self.assertEqual(len(self.alerts), 2)
        lookup.answer = None                      # ... and back: already said today
        t.check_stop_loss_take_profit({"7203.T": 505.0}, "2026-12-10 10:04:00")
        self.assertEqual(len(self.alerts), 2)

    def test_a_sell_that_stays_working_is_sent_once_and_alerted_once(self):
        self._seed()
        broker = _Broker({"7203.T": 100}, reply={"order_id": "7", "status": "Submitted",
                                                 "filled_shares": 0, "avg_fill_price": 0.0})
        t = self._trader(_Lookup(NO_EVENTS), broker)
        t.check_stop_loss_take_profit({"7203.T": 790.0}, TS)            # day one: held
        for minute in range(3):
            self.assertEqual(t.check_stop_loss_take_profit(
                {"7203.T": 790.0}, f"2026-12-11 09:0{minute}:00"), [])
        self.assertEqual(broker.orders(), [("SELL", "7203.T", 100)])
        self.assertEqual([s for s in self._subjects() if "Gap through the stop" in s],
                         ["[kabu-trader] Gap through the stop: 7203.T"])

    def test_the_alert_does_not_claim_a_sale_that_cannot_go_out(self):
        # Second day, real loss, but orders cannot be sent: read-only broker,
        # or the session gate (lunch break).
        for label in ("read-only", "gate"):
            with self.subTest(label):
                self.setUp()
                self._seed()
                broker = _Broker({"7203.T": 100})
                broker.readonly = label == "read-only"
                t = PaperTrader(CFG, state_dir=self.dir, live_broker=broker,
                                notify=lambda s, m, force_email=False: self.alerts.append((s, m)) or True,
                                order_gate=lambda side: "lunch break" if label == "gate" else None,
                                corp_action_lookup=_Lookup(NO_EVENTS))
                t.check_stop_loss_take_profit({"7203.T": 790.0}, TS)
                self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 790.0}, NEXT_DAY), [])
                self.assertEqual(broker.orders(), [])
                subject, message = self.alerts[-1]
                self.assertIn("Gap through the stop", subject)
                self.assertIn("as soon as orders can be sent", message)
                self.assertNotIn("Selling", message)

    def test_an_ordinary_stop_asks_the_data_nothing(self):
        self._seed()
        broker = _Broker({"7203.T": 100})
        lookup = _Lookup(NO_EVENTS)
        t = self._trader(lookup, broker)
        (sold,) = t.check_stop_loss_take_profit({"7203.T": 950.0}, TS)
        self.assertEqual(sold["reason"], "stop_loss")
        self.assertEqual(lookup.calls, [])
        self.assertEqual(self.alerts, [])

    def test_on_a_ledger_hold_nothing_is_asked_of_the_broker(self):
        # state.json damaged, previous copy loaded (#59): no order, no query.
        self._seed()
        (self.dir / "state.json.prev").write_bytes((self.dir / "state.json").read_bytes())
        (self.dir / "state.json").write_bytes(b"{")
        broker = _Broker({"7203.T": 100})
        lookup = _Lookup(NO_EVENTS)
        t = self._trader(lookup, broker)
        self.assertTrue(t.orders_on_hold)
        self.alerts.clear()
        self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 790.0}, TS), [])
        self.assertEqual(broker.calls, [])
        self.assertEqual(lookup.calls, [])
        (subject, _), = self.alerts
        self.assertIn("held back", subject)


class _FakeTicker:
    def __init__(self, splits, dividends):
        self._splits, self._dividends = splits, dividends

    @property
    def splits(self):
        if isinstance(self._splits, Exception):
            raise self._splits
        return self._splits

    @property
    def dividends(self):
        return self._dividends


def _series(events):
    return pd.Series({pd.Timestamp(d + " 09:00", tz="Asia/Tokyo"): v for d, v in events.items()},
                     dtype=float)


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.fetches = []
        self.answer = (_series({"2026-12-10": 2.0}), _series({}))
        self.now = 1_000_000.0

        def ticker(symbol):
            self.fetches.append(symbol)
            return _FakeTicker(*self.answer)

        for target, value in ((corporate_actions.yf, ticker),):
            p = mock.patch.object(target, "Ticker", value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(corporate_actions.time, "time", lambda: self.now)
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(corporate_actions.rate_limit, "is_cooling_down",
                              return_value=False)
        p.start()
        self.addCleanup(p.stop)

    def test_a_request_that_returned_nothing_is_not_known_and_is_not_cached(self):
        tracker = CorporateActionsTracker()
        self.answer = (None, None)            # what yfinance hands back on a failed request
        self.assertIsNone(tracker.get_actions_since("7203.T", "2026-12-01"))
        self.assertEqual(tracker._cache, {})
        # the next day's check gets the real answer, not a cached "no events"
        self.answer = (_series({"2026-12-10": 2.0}), _series({}))
        self.now += 24 * 3600
        self.assertEqual(tracker.get_actions_since("7203.T", "2026-12-01"),
                         {"splits": [{"date": "2026-12-10", "ratio": 2.0}], "dividends": []})

    def test_the_daily_check_always_gets_data_from_that_day(self):
        tracker = CorporateActionsTracker()
        tracker.get_actions_since("7203.T", "2026-12-01")
        self.now += 23 * 3600
        tracker.get_actions_since("7203.T", "2026-12-01")
        self.assertEqual(len(self.fetches), 2)
        self.assertLess(tracker._cache_ttl, 24 * 3600)

    def test_max_age_asks_again_when_the_cached_answer_is_older(self):
        tracker = CorporateActionsTracker()
        self.answer = (_series({}), _series({}))
        self.assertEqual(tracker.get_actions_since("7203.T", "2026-12-01"),
                         {"splits": [], "dividends": []})
        self.now += 3600                               # an hour-old "no events"
        self.answer = (_series({"2026-12-10": 2.0}), _series({}))
        self.assertEqual(tracker.get_actions_since("7203.T", "2026-12-01"),
                         {"splits": [], "dividends": []})          # plain call: cache
        fresh = tracker.get_actions_since("7203.T", "2026-12-01", max_age=600)
        self.assertEqual(fresh["splits"], [{"date": "2026-12-10", "ratio": 2.0}])
        self.assertEqual(len(self.fetches), 2)
        self.now += 300                                # five minutes later: still fresh enough
        tracker.get_actions_since("7203.T", "2026-12-01", max_age=600)
        self.assertEqual(len(self.fetches), 2)
        self.now += 301
        tracker.get_actions_since("7203.T", "2026-12-01", max_age=600)
        self.assertEqual(len(self.fetches), 3)

    def test_a_failed_request_is_not_repeated_on_every_tick(self):
        tracker = CorporateActionsTracker()
        self.answer = (None, None)
        for _ in range(9):                             # the exit check, once a minute
            self.assertIsNone(tracker.get_actions_since("7203.T", "2026-12-01", max_age=600))
            self.now += 60
        self.assertEqual(len(self.fetches), 1)
        self.now += 120                                # ten minutes after the failure
        self.answer = (_series({}), _series({}))
        self.assertEqual(tracker.get_actions_since("7203.T", "2026-12-01", max_age=600),
                         {"splits": [], "dividends": []})
        self.assertEqual(len(self.fetches), 2)

    def test_an_exception_is_not_known_either(self):
        tracker = CorporateActionsTracker()
        self.answer = (RuntimeError("dns"), None)
        with mock.patch.object(corporate_actions.rate_limit, "detect_and_record") as rec:
            self.assertIsNone(tracker.get_actions_since("7203.T", "2026-12-01", max_age=600))
        rec.assert_called_once()
        self.assertEqual(tracker._cache, {})

    def test_while_rate_limited_nothing_is_known(self):
        tracker = CorporateActionsTracker()
        with mock.patch.object(corporate_actions.rate_limit, "is_cooling_down",
                               return_value=True):
            self.assertIsNone(tracker.get_actions_since("7203.T", "2026-12-01", max_age=600))
        self.assertEqual(self.fetches, [])


class WiringTests(_Case):
    def test_the_monitor_asks_the_tracker_for_a_fresh_answer(self):
        m = Monitor.__new__(Monitor)
        m.corporate_actions = mock.Mock()
        m.corporate_actions.get_actions_since.return_value = NO_EVENTS
        self.assertEqual(m.fresh_corporate_actions("7203.T", "2026-12-01"), NO_EVENTS)
        m.corporate_actions.get_actions_since.assert_called_once_with(
            "7203.T", "2026-12-01", max_age=monitor_module.FRESH_ACTIONS_MAX_AGE_S)
        self.assertLessEqual(monitor_module.FRESH_ACTIONS_MAX_AGE_S, 900)

    def test_cmd_monitor_gives_the_ledger_the_lookup_with_or_without_a_broker(self):
        self._seed()
        for broker in (None, _Broker({"7203.T": 100})):
            with self.subTest(broker=bool(broker)):
                m = mock.Mock()
                m.market_name = "JP"
                trader = cli._open_ledger(CFG, m, self.dir, broker, self.dir)
                self.assertEqual(trader._corp_action_lookup, m.fresh_corporate_actions)

    def test_a_monitor_without_the_method_leaves_the_ledger_as_before(self):
        self._seed()

        class Bare:
            market_name = "JP"
            def _notify(self, *a, **k): return True
            def _order_block_reason(self, side): return None

        trader = cli._open_ledger(CFG, Bare(), self.dir, None, self.dir)
        self.assertIsNone(trader._corp_action_lookup)


if __name__ == "__main__":
    unittest.main()
