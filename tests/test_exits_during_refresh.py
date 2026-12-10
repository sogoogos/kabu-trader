"""Exit checks keep running while a full cycle is busy refreshing.

Regression for issue #35: the 60 s fast-stop check ran only in the sleep
between full cycles, so a cold-start earnings refresh (2 s sleep per
uncached ticker, 13+ min for 403) or sentiment refresh held every stop for
its whole duration. No network; time is a fake clock.
"""

import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import pandas as pd

from kabu_trader import earnings_tracker as et
from kabu_trader import monitor as monitor_mod
from kabu_trader.llm_sentiment import LLMSentimentAnalyzer
from kabu_trader.monitor import Monitor
from kabu_trader.paper_trader import PaperTrader, Position


class FakeClock:
    """Shared fake time: sleep() advances monotonic() instead of waiting."""

    def __init__(self):
        self.t = 1000.0

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += s


def _at_trading_time():
    class _DT(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 10, 10, 0, tzinfo=tz)  # Thu 10:00 JST
    return mock.patch.object(monitor_mod, "datetime", _DT)


def _monitor(tmp, fast=60):
    m = Monitor.__new__(Monitor)
    m.market_name = "JP"
    m.tz = ZoneInfo("Asia/Tokyo")
    m.monitor_config = {"trading_hours_start": "09:00", "trading_hours_end": "15:00",
                        "fast_stop_interval_seconds": fast}
    m.config = {}
    m.console = mock.MagicMock()
    m._notify = mock.MagicMock(return_value=True)
    m.currency_symbol = "¥"
    m._last_fast_stop = 0.0
    m._in_fast_stop = False
    m.watchlist = [f"{1000 + i}.T" for i in range(403)]
    m.names = {}
    m.strategy = mock.MagicMock()
    # Held position whose stop (-5%) is already hit at the quoted 900.
    m.paper_trader = PaperTrader(
        {"stop_loss_pct": 0.05, "atr_stop_enabled": False, "trailing_stop_enabled": False,
         "max_hold_days": 0}, state_dir=Path(tmp))
    m.paper_trader.positions["7203.T"] = Position(
        "7203.T", "Toyota", 1000.0, 100, "2026-12-08 10:00:00", 5, [])
    m.fetcher = mock.MagicMock()
    m.fetcher.fetch_historical.return_value = pd.DataFrame({"Close": [900.0]})
    return m


class CycleExitTests(unittest.TestCase):
    def test_cold_earnings_refresh_still_fires_the_stop(self):
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as tmp, _at_trading_time(), \
                mock.patch.object(time, "monotonic", clock.monotonic), \
                mock.patch.object(time, "sleep", clock.sleep):
            m = _monitor(tmp)
            m._last_fast_stop = clock.t   # the sleep loop just checked
            m._last_earnings_time = 0
            m.earnings = et.EarningsTracker()
            sold_at = []

            def fetch(ticker):
                clock.t += 0.5  # network time
                if "7203.T" not in m.paper_trader.positions and not sold_at:
                    sold_at.append(clock.t)
                return None
            with mock.patch.object(m.earnings, "_fetch", side_effect=fetch):
                m._refresh_earnings()
            refresh_seconds = clock.t - 1000.0
            self.assertGreater(refresh_seconds, 13 * 60)  # 403 x 2.5 s
            self.assertNotIn("7203.T", m.paper_trader.positions)
            # Sold within one fast interval of the refresh starting, not after it.
            self.assertLessEqual(sold_at[0] - 1000.0, 60 + 2.5)
            sells = [t for t in m.paper_trader.trade_log if t["action"] == "SELL"]
            self.assertEqual(sells[0]["reason"], "stop_loss")

    def test_tick_rate_limit_boundary(self):
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(time, "monotonic", clock.monotonic):
            m = _monitor(tmp)
            m._run_fast_stop_check = mock.MagicMock()
            m._last_fast_stop = clock.t
            clock.t += 59.999
            m._fast_stop_tick()
            m._run_fast_stop_check.assert_not_called()
            clock.t += 0.001
            m._fast_stop_tick()
            self.assertEqual(m._run_fast_stop_check.call_count, 1)
            m._fast_stop_tick()  # same instant: not again
            self.assertEqual(m._run_fast_stop_check.call_count, 1)

    def test_tick_disabled_without_fast_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = _monitor(tmp, fast=0)
            m._run_fast_stop_check = mock.MagicMock()
            m._fast_stop_tick()
            m._run_fast_stop_check.assert_not_called()

    def test_tick_failure_does_not_abort_the_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = _monitor(tmp)
            m._run_fast_stop_check = mock.MagicMock(side_effect=RuntimeError("quote down"))
            m._fast_stop_tick()  # no raise
            self.assertFalse(m._in_fast_stop)

    def test_sentiment_refresh_passes_the_tick(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = _monitor(tmp)
            m._last_sentiment_time = 0
            m.llm = mock.MagicMock(enabled=True)
            m.llm.analyze_multiple.return_value = {}
            m._refresh_sentiment()
            self.assertEqual(m.llm.analyze_multiple.call_args.kwargs["on_progress"],
                             m._fast_stop_tick)

    def test_analyze_signals_ticks_between_and_inside_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = _monitor(tmp)
            m._fast_stop_tick = mock.MagicMock()
            for step in ("_refresh_sentiment", "_refresh_earnings", "_refresh_rates",
                         "_check_corporate_actions", "_evaluate_market_regime",
                         "_persist_signals"):
                setattr(m, step, mock.MagicMock())
            m.fetcher.fetch_multiple.return_value = {
                t: pd.DataFrame({"Close": [1.0] * 10}) for t in ("A", "B", "C")}
            m._analyze_signals()
            # 3 between refreshes + 1 after the bulk fetch + 1 per ticker.
            self.assertEqual(m._fast_stop_tick.call_count, 3 + 1 + 3)


class RefreshLoopTests(unittest.TestCase):
    def test_earnings_progress_called_per_ticker(self):
        tr = et.EarningsTracker()
        calls = []
        with mock.patch.object(tr, "_fetch", return_value=None), \
                mock.patch.object(et.time, "sleep"):
            tr.refresh_all(["A", "B", "C"], on_progress=lambda: calls.append(1))
        self.assertEqual(len(calls), 3)

    def test_cached_none_is_not_throttled(self):
        tr = et.EarningsTracker()
        now = time.time()
        tr._cache = {"A": None, "B": {"date": "2026-01-01", "days_ago": 300, "gap_pct": 0.0}}
        tr._cache_time = {"A": now, "B": now}
        with mock.patch.object(tr, "_fetch", return_value=None) as fetch, \
                mock.patch.object(et.time, "sleep") as sleep:
            tr.refresh_all(["A", "B", "C"])
        fetch.assert_called_once_with("C")       # only the uncached ticker
        self.assertEqual(sleep.call_count, 1)    # was 2: A's cached None slept too

    def test_expired_cached_none_is_refetched(self):
        tr = et.EarningsTracker()
        tr._cache = {"A": None}
        tr._cache_time = {"A": time.time() - 24 * 3600 - 1}
        with mock.patch.object(tr, "_fetch", return_value=None) as fetch, \
                mock.patch.object(et.time, "sleep") as sleep:
            tr.refresh_all(["A"])
        fetch.assert_called_once_with("A")
        sleep.assert_called_once()

    def test_sentiment_progress_called_per_uncached_ticker(self):
        llm = LLMSentimentAnalyzer.__new__(LLMSentimentAnalyzer)
        llm.enabled = True
        llm._cache = {"A": {"_timestamp": time.time(), "score": 1}}
        llm._rate_limited_until = 0
        llm.analyze_batch = mock.MagicMock(return_value={})
        calls = []
        with mock.patch("kabu_trader.news_fetcher.fetch_stock_news", return_value=[]):
            llm.analyze_multiple(["A", "B", "C", "D"], {}, batch_size=2,
                                 on_progress=lambda: calls.append(1))
        self.assertEqual(len(calls), 3)  # B, C, D; A served from cache
        self.assertEqual(llm.analyze_batch.call_count, 2)


if __name__ == "__main__":
    unittest.main()
