"""Exchange holidays and a session check immediately before every live order.

Regression for issue #32: the monitor decided the market was open from the
weekday and clock only (True at 10:00 JST on 2026-12-31, 2027-01-01 and
2027-01-11, all TSE holidays) and checked it only at the start of a cycle.
No network.
"""

import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

from kabu_trader import market_calendar as mc
from kabu_trader import monitor as monitor_mod
from kabu_trader.monitor import Monitor
from kabu_trader.paper_trader import PaperTrader, Position

JST = ZoneInfo("Asia/Tokyo")
HAVE_HOLIDAYS = mc.calendar_available()
NEED_HOLIDAYS = unittest.skipUnless(
    HAVE_HOLIDAYS, "holidays package not installed (pip install -r requirements.txt)")


def _at(y, mo, d, hh, mm, ss=0):
    class _DT(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(y, mo, d, hh, mm, ss, tzinfo=tz)
    return mock.patch.object(monitor_mod, "datetime", _DT)


def _monitor(market="JP"):
    m = Monitor.__new__(Monitor)
    m.market_name = market
    m.tz = JST if market == "JP" else ZoneInfo("America/New_York")
    m.monitor_config = ({"trading_hours_start": "09:00", "trading_hours_end": "15:00"}
                        if market == "JP" else
                        {"trading_hours_start": "09:30", "trading_hours_end": "16:00"})
    return m


class CalendarTests(unittest.TestCase):
    @NEED_HOLIDAYS
    def test_tse_holidays(self):
        closed = {
            date(2026, 12, 31): "year-end",
            date(2027, 1, 1): "New Year's Day",
            date(2027, 1, 11): "Coming of Age Day",
            date(2025, 1, 2): "year-end (Thu)",
            date(2025, 1, 3): "year-end (Fri)",
            date(2026, 5, 6): "substitute holiday",
            date(2026, 9, 22): "citizens' holiday",
            date(2026, 12, 12): "Saturday",
        }
        for d, why in closed.items():
            self.assertFalse(mc.is_trading_day("JP", d), (d, why))
        for d in (date(2026, 12, 10), date(2026, 12, 30), date(2027, 1, 4),
                  date(2024, 12, 30), date(2027, 1, 12)):
            self.assertTrue(mc.is_trading_day("JP", d), d)

    @NEED_HOLIDAYS
    def test_nyse_holidays(self):
        for d in (date(2026, 11, 26), date(2026, 12, 25), date(2026, 7, 3)):
            self.assertFalse(mc.is_trading_day("US", d), d)
        # Dec 31 is a TSE holiday, not an NYSE one.
        for d in (date(2026, 12, 24), date(2026, 12, 31)):
            self.assertTrue(mc.is_trading_day("US", d), d)

    def test_year_end_holds_without_the_holidays_package(self):
        with mock.patch.object(mc, "_holidays", None):
            mc._holiday_set.cache_clear()
            try:
                self.assertFalse(mc.calendar_available())
                self.assertFalse(mc.is_trading_day("JP", date(2026, 12, 31)))
                self.assertFalse(mc.is_trading_day("JP", date(2027, 1, 1)))
                # Degrades to weekdays for national holidays (alerted at start).
                self.assertTrue(mc.is_trading_day("JP", date(2027, 1, 11)))
                self.assertTrue(mc.is_trading_day("US", date(2026, 12, 25)))
            finally:
                mc._holiday_set.cache_clear()

    def test_unknown_market_is_weekdays_only(self):
        self.assertTrue(mc.is_trading_day("HK", date(2026, 12, 31)))
        self.assertFalse(mc.is_trading_day("HK", date(2026, 12, 12)))


class TradingHoursTests(unittest.TestCase):
    @NEED_HOLIDAYS
    def test_audit_dates_closed_at_10am(self):
        m = _monitor()
        for y, mo, d in ((2026, 12, 31), (2027, 1, 1), (2027, 1, 11)):
            with _at(y, mo, d, 10, 0):
                self.assertFalse(m._is_trading_hours(), (y, mo, d))
                self.assertFalse(m._is_watchdog_window(), (y, mo, d))

    def test_normal_weekday_window(self):
        m = _monitor()
        cases = {(8, 59, 59): False, (9, 0, 0): True, (10, 0, 0): True,
                 (15, 0, 0): True, (15, 0, 1): False, (15, 1, 0): False}
        for (hh, mm, ss), expected in cases.items():
            with _at(2026, 12, 30, hh, mm, ss):
                self.assertEqual(m._is_trading_hours(), expected, (hh, mm, ss))

    @NEED_HOLIDAYS
    def test_us_holiday(self):
        m = _monitor("US")
        with _at(2026, 11, 26, 11, 0):
            self.assertFalse(m._is_trading_hours())
        with _at(2026, 11, 27, 11, 0):
            self.assertTrue(m._is_trading_hours())


class OrderBlockReasonTests(unittest.TestCase):
    def test_reasons(self):
        m = _monitor()
        with _at(2026, 12, 31, 10, 0):
            self.assertIn("year-end", m._order_block_reason("SELL"))
            self.assertIn("year-end", m._order_block_reason("BUY"))
        with _at(2026, 12, 30, 15, 1):
            self.assertIn("outside trading hours", m._order_block_reason("SELL"))
        with _at(2026, 12, 30, 11, 45):
            self.assertEqual(m._order_block_reason("BUY"), "lunch break")
            self.assertIsNone(m._order_block_reason("SELL"))  # exits not deferred
        with _at(2026, 12, 30, 12, 30):
            self.assertIsNone(m._order_block_reason("BUY"))
        with _at(2026, 12, 30, 10, 0):
            self.assertIsNone(m._order_block_reason("BUY"))
            self.assertIsNone(m._order_block_reason("SELL"))

    @NEED_HOLIDAYS
    def test_national_holiday_reason(self):
        m = _monitor()
        with _at(2027, 1, 11, 10, 0):
            self.assertEqual(m._order_block_reason("SELL"),
                             "market closed (Coming of Age Day)")


CFG = {"initial_capital": 1000000, "commission_rate": 0.00088, "commission_min": 88,
       "position_size_pct": 0.2, "max_positions": 3, "shares_per_lot": 100,
       "stop_loss_pct": 0.05, "atr_stop_enabled": False,
       "trailing_stop_enabled": False, "max_hold_days": 0, "reentry_cooldown_days": 0}
TS = "2026-12-30 14:59:30"


def _broker():
    b = mock.MagicMock()
    b.get_positions.return_value = [{"ticker": "7203.T", "shares": 100}]
    b.get_account_summary.return_value = {"AvailableFunds": 1e9}
    b.get_orders.return_value = []
    b.place_order.return_value = {"order_id": "1", "status": "Filled",
                                  "filled_shares": 100, "avg_fill_price": 900.0}
    return b


def _trader(tmp, broker, gate):
    t = PaperTrader(CFG, state_dir=Path(tmp), live_broker=broker,
                    notify=mock.MagicMock(), order_gate=gate)
    t.positions["7203.T"] = Position("7203.T", "Toyota", 1000.0, 100,
                                     "2026-12-28 10:00:00", 5, [])
    return t


class PreOrderGateTests(unittest.TestCase):
    def test_closed_session_sends_nothing_and_books_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = _broker()
            t = _trader(tmp, b, lambda side: "market closed (TSE year-end holiday)")
            cash0 = t.cash
            self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 900.0}, TS), [])
            self.assertIsNone(t.process_signal("6762.T", "TDK", "BUY", 4, 1000.0, [], TS))
            b.place_order.assert_not_called()
            self.assertEqual(t.positions["7203.T"].shares, 100)
            self.assertEqual(t.cash, cash0)
            self.assertEqual(t.trade_log, [])
            self.assertEqual(t.pending_orders, {})
            # A gated BUY is not a reject: no same-day cooldown.
            self.assertEqual(t._buy_rejected_on, {})

    def test_open_session_sends(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = _broker()
            t = _trader(tmp, b, lambda side: None)
            (trade,) = t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            self.assertEqual(b.place_order.call_args.kwargs["side"], "SELL")
            self.assertNotIn("7203.T", t.positions)

    def test_broken_gate_fails_open(self):
        def gate(side):
            raise RuntimeError("boom")
        with tempfile.TemporaryDirectory() as tmp:
            b = _broker()
            t = _trader(tmp, b, gate)
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            b.place_order.assert_called_once()

    def test_cycle_that_runs_past_the_close_does_not_order(self):
        # The cycle started at 14:59:30 (trading hours) but reaches the order
        # after the close: the check is made again at order time.
        m = _monitor()
        with tempfile.TemporaryDirectory() as tmp:
            b = _broker()
            t = _trader(tmp, b, m._order_block_reason)
            with _at(2026, 12, 30, 15, 0, 1):
                t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
                b.place_order.assert_not_called()
            with _at(2026, 12, 30, 15, 0, 0):
                t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
                b.place_order.assert_called_once()

    def test_buy_held_in_lunch_break_at_order_time(self):
        m = _monitor()
        with tempfile.TemporaryDirectory() as tmp:
            b = _broker()
            b.place_order.return_value = {"order_id": "2", "status": "Filled",
                                          "filled_shares": 200, "avg_fill_price": 1000.0}
            t = _trader(tmp, b, m._order_block_reason)
            with _at(2026, 12, 30, 11, 30, 0):
                self.assertIsNone(t.process_signal("6762.T", "TDK", "BUY", 4, 1000.0, [], TS))
                b.place_order.assert_not_called()
            with _at(2026, 12, 30, 11, 29, 59):
                self.assertIsNotNone(t.process_signal("6762.T", "TDK", "BUY", 4, 1000.0, [], TS))


class HolidayLoopTests(unittest.TestCase):
    @NEED_HOLIDAYS
    def test_fast_stop_loop_idle_on_holiday(self):
        m = _monitor()
        m.paper_trader = mock.MagicMock()
        m.paper_trader.positions = {"7203.T": object()}
        m._held_price = mock.MagicMock(return_value=(900.0, "IBKR"))
        m._poll_pending_orders = mock.MagicMock()
        with _at(2027, 1, 11, 10, 0):
            Monitor._run_fast_stop_check(m)
        m._held_price.assert_not_called()
        with _at(2027, 1, 12, 10, 0):
            m.console = mock.MagicMock()
            m.paper_trader.check_stop_loss_take_profit.return_value = []
            Monitor._run_fast_stop_check(m)
        m._held_price.assert_called_once_with("7203.T")

    def test_no_daily_summary_on_year_end_holiday(self):
        m = _monitor()
        m.line = mock.MagicMock(enabled=True)
        m.paper_trader = mock.MagicMock(positions={})
        m._last_summary_date = ""

        class Reached(Exception):
            pass
        m.paper_trader.get_summary.side_effect = Reached
        with _at(2026, 12, 31, 16, 0):
            m._send_daily_summary()
        m.paper_trader.get_summary.assert_not_called()
        with _at(2026, 12, 30, 16, 0), self.assertRaises(Reached):
            m._send_daily_summary()


if __name__ == "__main__":
    unittest.main()
