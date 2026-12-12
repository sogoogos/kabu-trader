"""A live SELL never closes the ledger without an order (fail closed).

Regression for issue #33: when the broker's (cached) positions list lacked
the ticker, _sell logged "local-only close", sent no order and deleted the
local position, leaving the shares at the broker untracked and unprotected.
No network; the broker / ibind client are fakes.
"""

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from kabu_trader.brokers import ibkr_webapi
from kabu_trader.paper_trader import PaperTrader, Position

TS = "2026-12-10 10:00:00"
CFG = {"initial_capital": 1000000, "commission_rate": 0.00088, "commission_min": 88,
       "position_size_pct": 0.2, "max_positions": 3, "shares_per_lot": 100,
       "stop_loss_pct": 0.05, "atr_stop_enabled": False,
       "trailing_stop_enabled": False, "max_hold_days": 0, "reentry_cooldown_days": 0}


class FakeBroker:
    """cached = get_positions() reply; fresh = get_position_shares() reply."""

    def __init__(self, cached, fresh=0):
        self.cached = cached
        self.fresh = fresh
        self.fresh_calls = 0
        self.placed = []

    def get_positions(self, fresh=False):
        if isinstance(self.cached, Exception):
            raise self.cached
        return [{"ticker": t, "shares": s} for t, s in self.cached.items()]

    def get_position_shares(self, ticker, fresh=True):
        self.fresh_calls += 1
        if isinstance(self.fresh, Exception):
            raise self.fresh
        return self.fresh

    def place_order(self, **kw):
        self.placed.append(kw)
        return {"order_id": "9", "status": "Filled", "filled_shares": kw["shares"],
                "avg_fill_price": 900.0}


def _trader(tmp, broker):
    notify = mock.MagicMock()
    t = PaperTrader(CFG, state_dir=Path(tmp), live_broker=broker, notify=notify)
    t.positions["7203.T"] = Position("7203.T", "Toyota", 1000.0, 100,
                                     "2026-12-08 10:00:00", 5, [])
    return t, notify


class FailClosedTests(unittest.TestCase):
    def test_missing_everywhere_keeps_position_sends_nothing_alerts_once_a_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker(cached={}, fresh=0)
            t, notify = _trader(tmp, b)
            cash0 = t.cash
            for ts in (TS, "2026-12-10 10:01:00", "2026-12-10 14:59:00"):
                self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 900.0}, ts), [])
            self.assertEqual(b.placed, [])
            self.assertEqual(t.positions["7203.T"].shares, 100)
            self.assertEqual(t.cash, cash0)
            self.assertEqual(t.trade_log, [])
            self.assertNotIn("7203.T", t.last_exit)
            self.assertEqual(notify.call_count, 1)
            self.assertIn("not held at broker", notify.call_args.args[0])
            self.assertTrue(notify.call_args.kwargs["force_email"])
            self.assertEqual(b.fresh_calls, 3)  # re-checked uncached every cycle
            # A new day gets one new alert; another ticker is independent.
            t.check_stop_loss_take_profit({"7203.T": 900.0}, "2026-12-11 09:01:00")
            self.assertEqual(notify.call_count, 2)
            t.positions["6762.T"] = Position("6762.T", "TDK", 1000.0, 100, TS, 5, [])
            t.process_signal("6762.T", "TDK", "SELL", -4, 990.0, [], "2026-12-11 09:02:00")
            self.assertEqual(notify.call_count, 3)

    def test_stale_cached_list_is_rechecked_uncached_and_the_sell_goes_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker(cached={}, fresh=100)
            t, notify = _trader(tmp, b)
            (trade,) = t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            self.assertEqual(len(b.placed), 1)
            self.assertEqual(b.placed[0]["side"], "SELL")
            self.assertNotIn("7203.T", t.positions)
            self.assertEqual(trade["shares"], 100)
            notify.assert_not_called()

    def test_cached_hit_skips_the_uncached_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker(cached={"7203.T": 100}, fresh=0)
            t, _ = _trader(tmp, b)
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            self.assertEqual(b.fresh_calls, 0)
            self.assertEqual(len(b.placed), 1)

    def test_held_boundary(self):
        for fresh, sent in ((0, False), (-100, False), (100, True)):
            with tempfile.TemporaryDirectory() as tmp:
                b = FakeBroker(cached={}, fresh=fresh)
                t, _ = _trader(tmp, b)
                t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
                self.assertEqual(bool(b.placed), sent, fresh)
                self.assertEqual("7203.T" in t.positions, not sent, fresh)

    def test_uncached_read_failure_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker(cached={}, fresh=RuntimeError("503"))
            t, notify = _trader(tmp, b)
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            self.assertEqual(b.placed, [])
            self.assertIn("7203.T", t.positions)
            notify.assert_called_once()

    def test_positions_query_failure_still_sends_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBroker(cached=RuntimeError("timeout"))
            t, _ = _trader(tmp, b)
            t.check_stop_loss_take_profit({"7203.T": 900.0}, TS)
            self.assertEqual(b.placed, [])
            self.assertIn("7203.T", t.positions)


class _FakeResult:
    def __init__(self, data):
        self.data = data


def _webapi(client, account_id="U0"):
    b = ibkr_webapi.IBKRWebAPIBroker.__new__(ibkr_webapi.IBKRWebAPIBroker)
    b.account_id = account_id
    b._lock = threading.RLock()
    b._conid_cache = {}
    b._client = client
    b._ensure = lambda: client
    return b


class AdapterPositionTests(unittest.TestCase):
    def test_fresh_read_invalidates_and_uses_portfolio2(self):
        client = mock.MagicMock()
        client.positions2.return_value = _FakeResult([
            {"conid": 15126, "position": 100.0, "description": "TOYOTA MOTOR CORP",
             "currency": "JPY", "avgCost": 1000.0}])
        b = _webapi(client)
        b._resolve_conid = lambda t: 15126
        self.assertEqual(b.get_position_shares("7203.T"), 100)
        client.invalidate_backend_portfolio_cache.assert_called_once_with(account_id="U0")
        client.positions2.assert_called_once_with(account_id="U0")
        client.positions.assert_not_called()

    def test_match_is_by_conid_not_symbol_text(self):
        client = mock.MagicMock()
        client.positions2.return_value = _FakeResult([
            {"conid": "999", "position": "300", "description": "7203", "currency": "JPY"},
            {"conid": "15126", "position": "100.0", "description": "x", "currency": "JPY"}])
        b = _webapi(client)
        b._resolve_conid = lambda t: 15126
        self.assertEqual(b.get_position_shares("7203.T"), 100)

    def test_symbol_fallback_when_conid_unknown(self):
        client = mock.MagicMock()
        client.positions2.return_value = _FakeResult(
            {"positions": [{"position": 200, "contractDesc": "7203 @TSEJ", "currency": "JPY"}]})
        b = _webapi(client)

        def no_conid(t):
            raise ValueError("No conid found")
        b._resolve_conid = no_conid
        self.assertEqual(b.get_position_shares("7203.T"), 200)
        self.assertEqual(b.get_position_shares("6762.T"), 0)

    def test_old_ibind_without_positions2_uses_raw_get(self):
        client = mock.MagicMock(spec=["positions", "get"])
        client.get.return_value = _FakeResult([])
        b = _webapi(client)
        b._resolve_conid = lambda t: 15126
        self.assertEqual(b.get_position_shares("7203.T"), 0)
        client.get.assert_called_once_with("portfolio2/U0/positions")

    def test_default_read_still_cached_endpoint_and_maps_by_conid(self):
        client = mock.MagicMock()
        client.positions.return_value = _FakeResult([
            {"conid": 15126, "position": 100, "contractDesc": "7203", "currency": "JPY",
             "avgCost": 1000.0},
            {"conid": 1, "position": 0, "contractDesc": "9984", "currency": "JPY"}])
        b = _webapi(client)
        self.assertEqual(b.get_positions(), [
            {"ticker": "7203.T", "shares": 100, "avg_cost": 1000.0, "conid": 15126}])
        client.positions2.assert_not_called()
        b._conid_cache["7203.T"] = 15126
        client.positions.return_value = _FakeResult([
            {"conid": "15126", "position": "100.0", "description": "TOYOTA", "currency": "JPY"}])
        self.assertEqual(b.get_positions()[0]["ticker"], "7203.T")

    def test_connect_primes_portfolio_accounts_with_configured_account(self):
        fake_ibind = mock.MagicMock()
        client = fake_ibind.IbkrClient.return_value
        b = _webapi(None)
        b._client = None
        b._ensure_brokerage_session = lambda c=None: None
        with mock.patch.dict(sys.modules, {
                "ibind": fake_ibind, "ibind.oauth": fake_ibind.oauth,
                "ibind.oauth.oauth1a": fake_ibind.oauth.oauth1a}):
            b.connect()
        client.portfolio_accounts.assert_called_once_with()
        self.assertEqual(b.account_id, "U0")


if __name__ == "__main__":
    unittest.main()
