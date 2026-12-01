"""Live BUY guards: broker-aware cash budget, same-day reject cooldown, and
TSE lunch-break deferral.

Regression for 2026-12-01: two MKT BUYs sent during the TSE lunch break sat
PreSubmitted, a third (2317.T) passed the local cash check but IBKR rejected
it (pending orders reserved at the price cap, accrued dividends in local
cash), and the signal re-fired every cycle with an alert each time. No network.
"""

import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from zoneinfo import ZoneInfo

from kabu_trader import monitor as monitor_mod
from kabu_trader.monitor import Monitor
from kabu_trader.paper_trader import PaperTrader, Position

TS = "2026-12-01 11:37:51"
# Shape of IBKR's reject; amounts are illustrative, not account figures.
REJECT = ('While handling questions an error was returned: {\'error\': \'"BUY 200 2317 TSEJ"\\n'
          'Available converted to base: 540000 JPY Cash needed for this order '
          'and other pending orders: 563000 JPY\'}')


def _live_trader(tmp, broker):
    # The live JP config as of 2026-12-01.
    cfg = {"initial_capital": 500000, "commission_rate": 0.00088,
           "commission_min": 88, "position_size_pct": 0.3, "max_positions": 3,
           "shares_per_lot": 100}
    notify = mock.MagicMock()
    t = PaperTrader(cfg, state_dir=Path(tmp), live_broker=broker, notify=notify)
    # Local ledger right after 1878.T / 2124.T were booked at signal price.
    # Cash figures throughout are illustrative.
    t.cash = 100000.0
    t.positions["1878.T"] = Position("1878.T", "Daito", 3315.0, 100, TS, 8, [])
    t.positions["2124.T"] = Position("2124.T", "JAC", 1132.0, 100, TS, 4, [])
    return t, notify


def _broker(working=True):
    b = mock.MagicMock()
    b.get_account_summary.return_value = {"AvailableFunds": 540000.0}
    b.get_orders.return_value = [
        {"ticker": "1878.T", "side": "BUY", "status": "PreSubmitted", "remaining": 100},
        {"ticker": "2124.T", "side": "BUY", "status": "PreSubmitted", "remaining": 100},
        {"ticker": "2317.T", "side": "BUY", "status": "Cancelled", "remaining": 200},
    ] if working else []
    b.place_order.return_value = {"status": "Filled", "filled_shares": 100,
                                  "avg_fill_price": 446.0}
    return b


class LiveBuyBudgetTests(unittest.TestCase):
    def test_working_orders_reserved_at_buffered_price(self):
        with tempfile.TemporaryDirectory() as tmp:
            t, _ = _live_trader(tmp, _broker())
            # 540,000 - (331,500 + 113,200) x 1.05 = 73,065; local 100,000 is higher.
            self.assertAlmostEqual(t._live_buy_budget(), 540000 - 444700 * 1.05)

    def test_dec01_2317_downsized_to_what_ibkr_accepts(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = _broker()
            t, notify = _live_trader(tmp, b)
            trade = t._buy("2317.T", "Systena", 446.0, 5, [], TS)
            # Old check: 200 shares fit local ¥100K at +5%, but IBKR also
            # reserves the two working orders at the cap: 466,935 + 93,660 >
            # 540,000 → reject. New: 100 shares → 513,765 < 540,000.
            b.place_order.assert_called_once_with(
                ticker="2317.T", side="BUY", shares=100, order_type="MKT")
            self.assertEqual(trade["shares"], 100)
            notify.assert_not_called()

    def test_after_fill_local_dividend_cash_is_not_spendable(self):
        # Orders filled: no working orders, broker cash is below local cash
        # by the accrued (unpaid) dividends.
        with tempfile.TemporaryDirectory() as tmp:
            b = _broker(working=False)
            b.get_account_summary.return_value = {"AvailableFunds": 90000.0}
            t, _ = _live_trader(tmp, b)
            self.assertEqual(t._live_buy_budget(), 90000.0)
            t._buy("2317.T", "Systena", 446.0, 5, [], TS)
            self.assertEqual(b.place_order.call_args.kwargs["shares"], 100)

    def test_broker_query_failure_falls_back_to_local_cash(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = _broker()
            b.get_account_summary.side_effect = RuntimeError("session down")
            t, _ = _live_trader(tmp, b)
            self.assertAlmostEqual(t._live_buy_budget(), 100000.0)

    def test_orders_failure_still_caps_at_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = _broker()
            b.get_account_summary.return_value = {"AvailableFunds": 50000.0}
            b.get_orders.side_effect = RuntimeError("timeout")
            t, _ = _live_trader(tmp, b)
            self.assertEqual(t._live_buy_budget(), 50000.0)

    def test_skips_when_budget_below_one_lot(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = _broker()
            b.get_account_summary.return_value = {"AvailableFunds": 470000.0}
            t, notify = _live_trader(tmp, b)
            # 470,000 - 466,935 = 3,065 < one lot of 2317.T at +5% (~46.9K).
            self.assertIsNone(t._buy("2317.T", "Systena", 446.0, 5, [], TS))
            b.place_order.assert_not_called()
            notify.assert_not_called()


class RejectCooldownTests(unittest.TestCase):
    def test_rejected_buy_not_retried_or_realerted_same_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = _broker(working=False)
            b.get_account_summary.return_value = {"AvailableFunds": 1e9}
            b.place_order.side_effect = RuntimeError(REJECT)
            t, notify = _live_trader(tmp, b)
            t.cash = 1e6
            for minute in ("11:37:51", "11:44:00", "11:50:00", "14:59:00"):
                self.assertIsNone(t._buy("2317.T", "Systena", 446.0, 5, [],
                                         f"2026-12-01 {minute}"))
            self.assertEqual(b.place_order.call_count, 1)
            self.assertEqual(notify.call_count, 1)
            self.assertIn("no further 2317.T BUY attempts today", notify.call_args.args[1])
            self.assertTrue(notify.call_args.kwargs["force_email"])
            # Another ticker is unaffected; the next day retries.
            b.place_order.side_effect = None
            self.assertIsNotNone(t._buy("2269.T", "Meiji", 446.0, 5, [], "2026-12-01 13:00:00"))
            t._buy("2317.T", "Systena", 446.0, 5, [], "2026-12-02 09:10:00")
            self.assertEqual(b.place_order.call_args.kwargs["ticker"], "2317.T")

    def test_non_ok_status_also_cools_down(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = _broker(working=False)
            b.get_account_summary.return_value = {"AvailableFunds": 1e9}
            b.place_order.return_value = {"status": "Inactive"}
            t, notify = _live_trader(tmp, b)
            t.cash = 1e6
            t._buy("2317.T", "Systena", 446.0, 5, [], TS)
            t._buy("2317.T", "Systena", 446.0, 5, [], "2026-12-01 11:44:00")
            self.assertEqual(b.place_order.call_count, 1)
            self.assertEqual(notify.call_count, 1)


def _at(hh, mm):
    class _DT(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 1, hh, mm, tzinfo=tz)
    return mock.patch.object(monitor_mod, "datetime", _DT)


class LunchBreakTests(unittest.TestCase):
    def _mon(self, market="JP", **cfg):
        return SimpleNamespace(monitor_config=cfg, market_name=market,
                               tz=ZoneInfo("Asia/Tokyo"))

    def test_tse_default_window_boundaries(self):
        m = self._mon()
        for (hh, mm), expected in {(11, 29): False, (11, 30): True, (11, 38): True,
                                   (12, 29): True, (12, 30): False}.items():
            with _at(hh, mm):
                self.assertEqual(Monitor._is_lunch_break(m), expected, (hh, mm))

    def test_us_and_disabled_have_no_break(self):
        with _at(11, 38):
            self.assertFalse(Monitor._is_lunch_break(self._mon("US")))
            self.assertFalse(Monitor._is_lunch_break(self._mon(lunch_break=None)))
            self.assertTrue(Monitor._is_lunch_break(self._mon("US", lunch_break=["11:00", "12:00"])))

    def test_buys_deferred_but_sells_processed(self):
        m = mock.MagicMock()
        m.tz = ZoneInfo("Asia/Tokyo")
        m.currency_symbol = "¥"
        m._is_lunch_break.return_value = True
        m.paper_trader.check_stop_loss_take_profit.return_value = []
        m.paper_trader.process_signal.return_value = None
        m.names = {}
        m.alerts = [
            {"ticker": "2317.T", "signal": "BUY", "score": 5, "reasons": []},
            {"ticker": "1878.T", "signal": "STRONG_BUY", "score": 8, "reasons": []},
            {"ticker": "9984.T", "signal": "SELL", "score": -4, "reasons": []},
        ]
        prices = [{"ticker": k, "price": 100.0} for k in ("2317.T", "1878.T", "9984.T")]
        Monitor._execute_paper_trades(m, prices)
        called = [c.kwargs["ticker"] for c in m.paper_trader.process_signal.call_args_list]
        self.assertEqual(called, ["9984.T"])

        m._is_lunch_break.return_value = False
        m.paper_trader.process_signal.reset_mock()
        Monitor._execute_paper_trades(m, prices)
        self.assertEqual(m.paper_trader.process_signal.call_count, 3)


if __name__ == "__main__":
    unittest.main()
