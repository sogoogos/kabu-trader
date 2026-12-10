"""Exchange trading-day calendar.

TSE (market "JP") is closed on weekends, Japanese national holidays
(including substitute and citizens' holidays) and the year-end break
Dec 31 – Jan 3. NYSE (market "US") is closed on weekends and NYSE holidays.

National / NYSE holidays come from the `holidays` package. The TSE year-end
break is hard-coded, so it holds even if that package is missing; without
the package other holidays are treated as trading days (the old
weekday-only behaviour) and `calendar_available()` returns False so the
monitor can alert.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from typing import Optional

try:
    import holidays as _holidays
except ImportError:  # pragma: no cover - exercised via monkeypatch in tests
    _holidays = None

# TSE year-end / new-year closure (month, day). Dec 31, Jan 2 and Jan 3 are
# not national holidays, so a national-holiday calendar alone misses them.
_TSE_YEAR_END = {(12, 31), (1, 1), (1, 2), (1, 3)}


def calendar_available() -> bool:
    """True when national / exchange holidays can be looked up."""
    return _holidays is not None


@lru_cache(maxsize=None)
def _holiday_set(market: str, year: int):
    if _holidays is None:
        return None
    if market == "JP":
        return _holidays.Japan(years=year, language="en_US")
    if market == "US":
        return _holidays.NYSE(years=year)
    return None


def holiday_name(market: str, day: date) -> Optional[str]:
    """Why `day` is not a trading day on `market`, or None if it is one."""
    if day.weekday() >= 5:
        return "weekend"
    market = (market or "").upper()
    if market == "JP" and (day.month, day.day) in _TSE_YEAR_END:
        return "TSE year-end holiday"
    cal = _holiday_set(market, day.year)
    if cal is not None and day in cal:
        return cal.get(day) or "holiday"
    return None


def is_trading_day(market: str, day: date) -> bool:
    """True if the exchange for `market` ("JP" / "US") is open on `day`.

    Unknown markets fall back to weekdays only.
    """
    return holiday_name(market, day) is None
