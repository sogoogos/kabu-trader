"""Detect stock splits and dividends for held positions.

We use yfinance's `auto_adjust=True` for historical OHLCV, which keeps technical
indicators clean across corporate actions. But paper-trader state (entry_price,
shares) is stored at purchase time and gets stale when splits/dividends happen
after we've opened the position. Without correction:
- A 2:1 split makes a long-held position look like it crashed 50%, triggering
  the stop-loss artificially.
- An ex-dividend price drop also looks like a small loss.

This module fetches `.splits` and `.dividends` from yfinance for held tickers
(once a day per held ticker — trivial rate-limit footprint) and returns the
events that occurred since each position was last adjusted. The PaperTrader
then applies the adjustments to its state.

The exit check also asks here, with `max_age`, when a position shows a loss
too large for one cycle: that is what an unapplied split looks like, and it
needs an answer that is minutes old, not a day.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Dict, Optional

import pandas as pd
import yfinance as yf

from . import rate_limit


class CorporateActionsTracker:
    """Fetches stock splits and dividends from yfinance, cached per ticker.

    The cache lives a little under a day. The monitor asks once a day, and
    the 7 days this used to be meant that a split or dividend could go
    unapplied for a week: long enough for an ex-dividend drop to eat into a
    stop, and for a split to look like a crash.
    """

    def __init__(self, cache_ttl: int = 20 * 3600, retry_after: int = 600):
        self._cache: Dict[str, dict] = {}
        self._cache_time: Dict[str, float] = {}
        self._cache_ttl = cache_ttl
        # A fetch that failed is not repeated before this many seconds: the
        # exit check asks on every tick while a position looks split.
        self._retry_after = retry_after
        self._last_attempt: Dict[str, float] = {}

    def get_actions_since(self, ticker: str, since_date: str,
                          max_age: Optional[float] = None) -> Optional[dict]:
        """Return any splits and dividends for ticker after `since_date`.

        `max_age` (seconds) asks for an answer no older than that, fetching
        again if the cached one is older. Without it the cache TTL applies.

        Returns:
            {"splits":    [{"date": "YYYY-MM-DD", "ratio": float}, ...],
             "dividends": [{"date": "YYYY-MM-DD", "amount": float}, ...]}
            or None if rate-limited / fetch failed. None means "not known",
            never "no events".
        """
        if rate_limit.is_cooling_down():
            return None

        now = time.time()
        ttl = self._cache_ttl if max_age is None else min(self._cache_ttl, max_age)
        cached = self._cache.get(ticker)
        cache_age = now - self._cache_time.get(ticker, 0)
        if cached is None or cache_age >= ttl:
            if now - self._last_attempt.get(ticker, 0) < self._retry_after:
                # The last fetch was moments ago and did not give a usable
                # answer (a good one would still be in the cache).
                return None
            self._last_attempt[ticker] = now
            try:
                stock = yf.Ticker(ticker)
                splits = stock.splits
                dividends = stock.dividends
            except Exception as e:
                rate_limit.detect_and_record(e)
                return None
            if splits is None or dividends is None:
                # yfinance logs a failed request and hands back None instead
                # of raising. Caching that as "no events" hid every split and
                # dividend of the ticker until the cache expired.
                print(f"Corporate actions for {ticker}: no data returned")
                return None
            cached = {"splits": splits, "dividends": dividends}
            self._cache[ticker] = cached
            self._cache_time[ticker] = now

        since_dt = self._parse_date(since_date)
        if since_dt is None:
            return None

        return {
            "splits": _events_after(cached["splits"], since_dt, "ratio"),
            "dividends": _events_after(cached["dividends"], since_dt, "amount"),
        }

    @staticmethod
    def _parse_date(s: str) -> Optional[datetime]:
        if not s:
            return None
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                return datetime.strptime(s.split("+")[0].strip(), fmt)
            except ValueError:
                continue
        return None


def _events_after(series: pd.Series, since_dt: datetime, value_key: str) -> list:
    """Events dated strictly after since_dt's calendar day.

    Compared by DATE, not datetime: yfinance stamps JP events at 09:00 local
    while the applied-watermark (Position.last_adjusted_at) is stored as a bare
    date (= 00:00), so a datetime compare re-matched every already-applied
    event on every daily check — 2026-09-29 dividends were credited up to 4x.
    Date granularity is also the right semantics for entry: a position bought
    ON the ex/split date is not entitled to that dividend and already trades
    on post-split prices.
    """
    if series is None or len(series) == 0:
        return []
    out = []
    for ts, value in series.items():
        d = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        d_naive = d.replace(tzinfo=None) if hasattr(d, "tzinfo") and d.tzinfo else d
        if d_naive.date() > since_dt.date():
            out.append({"date": d_naive.strftime("%Y-%m-%d"), value_key: float(value)})
    return out
