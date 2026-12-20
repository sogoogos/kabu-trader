"""Real-time stock price monitor with alert system."""

from __future__ import annotations

import hashlib
import time
import json
import traceback
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

try:
    from zoneinfo import ZoneInfo
except ImportError:
    from backports.zoneinfo import ZoneInfo

from rich.console import Console
from rich.table import Table
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from .data_fetcher import DataFetcher
from .strategy import SwingCompositeStrategy, Signal, VETO_KINDS
from .notifier import LineNotifier
from .email_notifier import EmailNotifier
from .llm_sentiment import LLMSentimentAnalyzer
from .earnings_tracker import EarningsTracker
from .corporate_actions import CorporateActionsTracker
from .paper_trader import BUY_OUTCOMES, PaperTrader
from .market_calendar import calendar_available, holiday_name, is_trading_day
from .brokers import is_webapi

# How old a corporate-actions answer may be when the exit check needs to know
# whether a large loss is a split (see Monitor.fresh_corporate_actions).
FRESH_ACTIONS_MAX_AGE_S = 600


# Name of the exit-check step in failure alerts (see Monitor._report_failure).
EXIT_CHECK = "Exit check"
# Longest gap between two alerts about the same failing step.
ERROR_ALERT_MAX_INTERVAL_S = 24 * 3600
# A step that has not failed for this long starts a new incident when it
# fails again. Longer than the night between two sessions (17.5 h), so a
# step that only runs in trading hours and fails every day stays one
# incident; shorter than a day, so a once-a-day step is a new one each day.
ERROR_INCIDENT_GAP_S = 20 * 3600


def _span(seconds: float) -> str:
    """'45 min' / '2 h' for an alert text."""
    return f"{seconds / 3600:g} h" if seconds >= 3600 else f"{seconds / 60:g} min"


# Midday break with no continuous trading, per market (local time). A MKT
# order sent inside it sits PreSubmitted until the afternoon open auction, so
# the fill poll times out and the BUY is booked at the stale signal price.
# Override with monitor.lunch_break = ["HH:MM", "HH:MM"], or null to disable.
_DEFAULT_LUNCH_BREAK = {"JP": ("11:30", "12:30")}


def _count_buy_outcome(outcomes: Counter, trader, action) -> None:
    """Add what became of one BUY signal the ledger was given to the cycle's
    count. Never raises: the count is for the log and must not cost the
    signals that come after it (a SELL among them)."""
    try:
        code = getattr(trader, "buy_outcome", None)
        if not isinstance(code, str) or code not in dict(BUY_OUTCOMES):
            bought = isinstance(action, dict) and action.get("action") == "BUY"
            code = "bought" if bought else "other"
        outcomes[code] += 1
    except Exception:  # noqa: BLE001 - best effort
        pass


def _buy_outcome_line(outcomes: Counter) -> Optional[str]:
    """The cycle's BUY signals in one line: how many were left after the
    gates and what became of each, e.g. "BUY signals: 2 (over the position
    cap 1, not enough cash 1)". None when the cycle had no BUY signal or the
    line cannot be built; never raises."""
    try:
        total = sum(outcomes.values())
        if total <= 0:
            return None
        parts = [f"{label} {outcomes[code]}" for code, label in BUY_OUTCOMES if outcomes[code]]
        return f"BUY signals: {total} ({', '.join(parts)})"
    except Exception:  # noqa: BLE001 - best effort
        return None


def _trade_order(alerts: list, day: str) -> list:
    """The order in which the trade step takes a cycle's alerts: everything
    that is not a BUY first (the SELLs, in the order they came), then the
    BUYs from the highest score down.

    The alerts come in watchlist order, and the BUYs used to be taken in
    that order as well: with one free slot and several BUY signals, the name
    that stands first in the config was bought, whatever its score. TSE
    codes are grouped by industry, so the low codes took most of the slots.

    The SELLs go first so that the slot and the cash of a position sold on
    its signal are there for the best BUY of the same cycle. A STRONG_BUY
    then does not rotate a loser out just before a SELL signal frees a
    slot, provided that SELL fills at once; a live SELL that is left
    working keeps its slot, and the STRONG_BUY may still rotate another
    position out, as it did before.

    BUYs with the same score (scores are whole numbers, so that is common)
    are ordered by a hash of the day and the ticker: no name is favoured
    over time, and the order is the same in every cycle of a day and after
    a restart. Never raises: if the alerts are not what is expected they
    are returned as they came, with a line in the log (the trade step is
    worth more than its order).
    """
    try:
        buys = [a for a in alerts if a["signal"] in ("STRONG_BUY", "BUY")]
        rest = [a for a in alerts if a["signal"] not in ("STRONG_BUY", "BUY")]

        def rank(alert):
            mix = hashlib.sha256(f"{day}:{alert['ticker']}".encode()).hexdigest()
            return (-float(alert["score"]), mix)

        return rest + sorted(buys, key=rank)
    except Exception as e:  # noqa: BLE001 - the order must not cost the trade step
        print(f"Trade order: the alerts are taken in watchlist order "
              f"({type(e).__name__}: {e})")
        return list(alerts)


class Monitor:
    """Real-time monitor that watches stocks and generates alerts."""

    # State of _report_failure. Class-level defaults so that it also works on
    # a monitor that never ran __init__ (tests build them piece by piece).
    # "<step>:<error type>" -> {"count", "unreported", "alerted_at"}
    _failure_alerts: Optional[dict] = None
    # (YYYY-MM-DD, failures that day), for the daily summary.
    _failures_on: tuple = ("", 0)

    def __init__(
        self,
        config: dict,
        names: Optional[Dict[str, str]] = None,
        aliases: Optional[Dict[str, List[str]]] = None,
    ):
        self.watchlist = config["watchlist"]
        self.names = names or {}
        self.aliases = aliases or {}
        self.strategy_params = config["strategy"]["params"]
        self.monitor_config = config["monitor"]
        market_config = config.get("market", {})
        self.currency_symbol = market_config.get("currency_symbol", "¥")
        self.benchmark_name = market_config.get("benchmark_name", "Nikkei 225")
        self.market_name = market_config.get("name", "JP")
        benchmark_ticker = market_config.get("benchmark_ticker", "^N225")
        self.fetcher = DataFetcher(benchmark_ticker=benchmark_ticker)
        self.strategy = SwingCompositeStrategy(self.strategy_params, self.benchmark_name)
        self.console = Console()
        self.alerts: List[dict] = []
        # What the last full cycle's signals came to (_summarise_signals).
        self.signal_summary: Optional[dict] = None
        self.tz = ZoneInfo(self.monitor_config["timezone"])
        self.line = LineNotifier(
            config.get("line", {}),
            currency_symbol=self.currency_symbol,
            market_name=self.market_name,
        )
        self.email = EmailNotifier(config.get("email", {}))
        # Persist the sentiment cache under the market's state_dir so a container
        # restart (which is otherwise routine) doesn't trigger a 5-10 minute
        # cold-start refresh of 400+ tickers. Path falls back to None if no
        # state_dir is configured, in which case the cache stays in-memory.
        self.state_dir_path: Optional[Path] = None
        sentiment_cache_path: Optional[Path] = None
        state_dir_str = market_config.get("state_dir")
        if state_dir_str:
            from .paper_trader import PROJECT_ROOT
            state_dir_path = Path(state_dir_str)
            if not state_dir_path.is_absolute():
                state_dir_path = PROJECT_ROOT / state_dir_path
            self.state_dir_path = state_dir_path
            sentiment_cache_path = state_dir_path / "sentiment_cache.json"
        self.llm = LLMSentimentAnalyzer(
            config.get("llm_sentiment", {}), cache_path=sentiment_cache_path,
        )
        self.earnings = EarningsTracker()
        # Rate inputs (JGB via MOF, US 10y via yfinance). The ~1 MB MOF history
        # file is cached under state_dir so restarts don't refetch it.
        from .rates import RatesTracker
        self.rates = RatesTracker(
            fetcher=self.fetcher,
            us_ticker=self.strategy_params.get("rates_us_ticker", "^TNX"),
            cache_path=(self.state_dir_path / "jgb_history.csv") if self.state_dir_path else None,
        )
        self.corporate_actions = CorporateActionsTracker()
        self.config = config
        self._sent_signals: set = set()  # track sent alerts to avoid duplicates
        self._last_sentiment_time: float = 0  # timestamp of last sentiment refresh
        self._last_earnings_time: float = 0  # timestamp of last earnings refresh
        self._last_summary_date: str = ""  # YYYY-MM-DD of last daily summary sent
        self._last_gap_alert_date: str = ""  # YYYY-MM-DD of last pre-open gap-risk check
        self._last_sunday_reminder_date: str = ""  # YYYY-MM-DD of last Sunday reminder sent
        self._last_actions_check: float = 0  # timestamp of last corporate-actions check
        # time.monotonic() of the last exit check (see _fast_stop_tick).
        self._last_fast_stop: float = 0.0
        self._in_fast_stop: bool = False
        self._last_retrain_week: int = -1  # ISO week number of last retrain
        self._seen_headlines: set = set()  # track seen news headlines
        self.paper_trader: Optional[PaperTrader] = None

        # Broker watchdog state. The IBKR Gateway needs nightly 2FA approval;
        # a missed approval leaves the API offline silently for hours. These
        # track when the outage started and when we last alerted so the LINE
        # message fires once shortly after open and then periodically — not
        # every cycle.
        self._broker_down_since: Optional[float] = None
        self._broker_alerted_at: float = 0.0

        # Per-ticker breaking-news cooldown. Different publishers recycle the
        # same story (e.g. Micron at $1T market cap → 7 alerts in one day from
        # different outlets). Title-level dedup doesn't catch that. Once we
        # alert on a ticker we suppress further news alerts for that ticker
        # until the cooldown expires.
        self._last_news_alert_per_ticker: Dict[str, float] = {}

        # Seed headlines at startup so existing news doesn't trigger alerts
        self._seed_headlines()

    def _seed_headlines(self):
        """Load all current headlines so only truly new ones trigger alerts."""
        from .news_fetcher import fetch_market_news
        news_by_ticker = fetch_market_news(self.market_name, self.names, self.aliases)
        for items in news_by_ticker.values():
            for item in items:
                if item["title"]:
                    self._seen_headlines.add(item["title"])

    def _is_live(self) -> bool:
        """True when the broker is wired through to a real-money IBKR account.

        PaperTrader is used for the local ledger in both paper- and live-mode,
        so its presence alone doesn't indicate live trading; the live_broker
        attribute is what distinguishes them.
        """
        return bool(self.paper_trader and getattr(self.paper_trader, "live_broker", None))

    @property
    def _mode_tag(self) -> str:
        return "💹 LIVE" if self._is_live() else "🧪 PAPER"

    @property
    def _mode_label(self) -> str:
        return "Live" if self._is_live() else "Paper"

    def _notify(self, subject: str, message: str, force_email: bool = False) -> bool:
        """Send an alert via LINE; fall back to email if LINE fails.

        LINE's 200 msg/mo free-tier cap means routine alerts (trades, breaking
        news, daily summary) can silently disappear once the quota is hit. The
        email channel has no such cap, so we use it as a safety net.

        - force_email=False (default): email only fires when LINE returns False.
          Conserves email volume during normal operation.
        - force_email=True: send via both channels regardless. Reserved for the
          highest-priority alerts (broker watchdog) where missed delivery is
          unacceptable.

        Returns True if at least one channel succeeded.
        """
        line_ok = self.line.send(message)
        if force_email or not line_ok:
            email_ok = self.email.send(subject, message)
            return line_ok or email_ok
        return line_ok

    def _report_failure(self, where: str, exc: BaseException) -> None:
        """A step of the loop raised: log it, count it, alert, carry on.

        Nothing caught exceptions in the loop before, so any of them ended
        the process. The restart policy brought it back, but without what the
        monitor keeps in memory: which BUYs were rejected today, which alerts
        already went out, when the refreshes last ran. And when the cause
        came back on every start (a malformed LLM reply, an undefined name
        after each trade) the monitor restarted about once a minute and
        nobody was told.

        Alerts on LINE and email the first time a step fails with a given
        kind of error. While it keeps failing the alert repeats after
        monitor.error_alert_repeat_seconds (default one hour), then after
        twice that, and so on up to once a day: a step that fails on every
        round for days must not use up LINE's monthly quota. The exit check
        is the exception and repeats at the base interval: it only runs in
        trading hours and a stop that may not fire is worth an hourly alert.
        Never raises.
        """
        try:
            self._report_failure_unguarded(where, exc)
        except Exception as e:  # noqa: BLE001 - the reporter must not end the loop
            try:
                print(f"Could not report the failure of {where} ({exc!r}): {e!r}")
            except Exception:  # noqa: BLE001
                pass

    def _report_failure_unguarded(self, where: str, exc: BaseException) -> None:
        kind = type(exc).__name__
        frames = traceback.extract_tb(exc.__traceback__)
        # print, not console.print: an error text containing "[...]" is rich
        # markup and would raise from inside the handler.
        print(f"MONITOR ERROR: {where} failed: {kind}: {exc}")
        print("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip())

        today = datetime.now(self.tz).strftime("%Y-%m-%d")
        day, n = self._failures_on
        self._failures_on = (today, n + 1 if day == today else 1)

        if self._failure_alerts is None:
            self._failure_alerts = {}
        state = self._failure_alerts.setdefault(
            f"{where}:{kind}",
            {"count": 0, "unreported": 0, "alerted_at": None, "interval": 0.0,
             "last_at": None})
        now = time.time()
        # After a long quiet spell what fails now is a new incident: its
        # alerts start at the first interval again, not where the old one's
        # back-off had got to (one alert, then nothing for up to a day).
        quiet = None if state["last_at"] is None else now - state["last_at"]
        if quiet is not None and not 0 <= quiet < ERROR_INCIDENT_GAP_S:
            state["alerted_at"] = None
        state["last_at"] = now
        state["count"] += 1
        state["unreported"] += 1
        try:
            repeat = max(0.0, float(
                self.monitor_config.get("error_alert_repeat_seconds", 3600)))
        except (TypeError, ValueError):
            repeat = 3600.0
        last = state["alerted_at"]
        if last is not None and 0 <= now - last < state["interval"]:
            return
        if last is None or where == EXIT_CHECK:
            state["interval"] = repeat
        else:
            state["interval"] = min(state["interval"] * 2,
                                    max(repeat, ERROR_ALERT_MAX_INTERVAL_S))

        text = str(exc)
        if len(text) > 300:
            text = text[:300] + "..."
        origin = " <- ".join(
            f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in reversed(frames[-3:]))
        if state["count"] == 1:
            subject = f"[kabu-trader {self.market_name}] Monitor error: {where}"
            counted = "First failure of this kind since the monitor started."
        else:
            subject = (f"[kabu-trader {self.market_name}] Monitor error: {where} "
                       f"(x{state['count']})")
            counted = (f"{state['count']} failures of this kind since the monitor "
                       f"started, {state['unreported']} since the last alert.")
        msg = (
            f"🚨 Monitor error [{self.market_name}]\n"
            f"\n"
            f"{where} failed: {kind}: {text}\n"
            + (f"At: {origin}\n" if origin else "")
            + (f"Stop-loss and other exits may NOT be executing while this "
               f"goes on.\n" if where == EXIT_CHECK else "")
            + f"\n"
            f"The monitor keeps running and tries this step again on its "
            f"next round. {counted}\n"
            f"Next alert for this error in {_span(state['interval'])} if it "
            f"keeps happening. The full traceback is in the container log."
        )
        state["alerted_at"] = now
        state["unreported"] = 0
        self._notify(subject, msg, force_email=True)

    def _step(self, where: str, fn, *args) -> bool:
        """Run one step of the loop; a failure is reported and does not stop
        the steps after it. True if the step completed."""
        try:
            fn(*args)
            return True
        except Exception as e:  # noqa: BLE001 - see _report_failure
            self._report_failure(where, e)
            return False

    def _check_broker_health(self) -> None:
        """Watchdog: alert via LINE if the IBKR Gateway is offline during trading hours.

        Active during the watchdog window (30 min before open through close,
        weekdays only). The pre-open margin gives the operator time to restart
        Gateway and approve IB Key 2FA before market open instead of losing
        the first 10-20 minutes to a missed nightly cycle. Silent outside the
        window so weekend nightly logouts don't spam.

        Sends one alert after `alert_after_seconds` of continuous downtime,
        then repeats every `alert_repeat_seconds`. Emits a recovery alert when
        the broker comes back.
        """
        broker = getattr(self.paper_trader, "live_broker", None) if self.paper_trader else None
        if broker is None or not hasattr(broker, "is_healthy"):
            return
        if not self._is_watchdog_window():
            return

        broker_cfg = self.config.get("broker", {})
        alert_after = broker_cfg.get("health_alert_after_seconds", 300)
        repeat_every = broker_cfg.get("health_alert_repeat_seconds", 1800)

        ok, reason = broker.is_healthy()
        now = time.time()

        if not ok:
            if self._broker_down_since is None:
                self._broker_down_since = now
                self.console.print(f"[yellow]Broker health check failed: {reason}[/yellow]")
            downtime = now - self._broker_down_since
            should_alert = (
                downtime >= alert_after
                and (self._broker_alerted_at == 0.0
                     or now - self._broker_alerted_at >= repeat_every)
            )
            if should_alert:
                mins = int(downtime / 60)
                what = self._broker_label
                subject = f"[kabu-trader {self.market_name}] {what} DOWN ({mins}m)"
                if is_webapi(broker_cfg):
                    # OAuth: there is no Gateway to restart and no login to
                    # approve. The adapter reconnects and re-establishes the
                    # brokerage session on every check by itself.
                    advice = (
                        f"No orders can be sent while this lasts; exits that "
                        f"are due are retried on every check.\n"
                        f"The adapter reconnects by itself (OAuth: no Gateway, "
                        f"no login or 2FA to approve). If it does not recover, "
                        f"the reason above and the container log say why; "
                        f"docs/IBKR_OAUTH_SETUP.md lists the errors seen so far."
                    )
                else:
                    advice = (
                        f"Likely cause: missed 2FA approval after nightly logout.\n"
                        f"Fix: ssh kabu-ec2 'docker restart ib-gateway' then approve\n"
                        f"the IB Key push on your phone within 30s."
                    )
                msg = (
                    f"🚨 {what} DOWN [{self.market_name}]\n"
                    f"\n"
                    f"API unreachable for {mins} min during trading hours.\n"
                    f"Reason: {reason}\n"
                    f"\n"
                    f"{advice}"
                )
                if self._notify(subject, msg, force_email=True):
                    self.console.print(
                        f"[bold red]Broker down {mins}m alert sent[/bold red]"
                    )
                self._broker_alerted_at = now
        else:
            if self._broker_alerted_at > 0:
                what = self._broker_label
                subject = f"[kabu-trader {self.market_name}] {what} RECOVERED"
                msg = (
                    f"✅ {what} RECOVERED [{self.market_name}]\n"
                    f"\n"
                    f"API is responsive again. Trading resumed."
                )
                self._notify(subject, msg, force_email=True)
                self.console.print(f"[bold green]Broker recovered; recovery alert sent[/bold green]")
            self._broker_down_since = None
            self._broker_alerted_at = 0.0

    @property
    def _broker_label(self) -> str:
        """What the configured broker connection is called in alerts."""
        if is_webapi(self.config.get("broker", {})):
            return "IBKR Web API"
        return "IBKR Gateway"

    def _is_trading_day(self, now: Optional[datetime] = None) -> bool:
        """True if the exchange is open today: not a weekend, exchange
        holiday or (JP) the Dec 31 - Jan 3 year-end break."""
        now = now or datetime.now(self.tz)
        return is_trading_day(self.market_name, now.date())

    def _is_trading_hours(self) -> bool:
        now = datetime.now(self.tz)
        start_h, start_m = map(int, self.monitor_config["trading_hours_start"].split(":"))
        end_h, end_m = map(int, self.monitor_config["trading_hours_end"].split(":"))

        start = now.replace(hour=start_h, minute=start_m, second=0)
        end = now.replace(hour=end_h, minute=end_m, second=0)

        # Weekends and exchange holidays: a MKT order sent on a holiday
        # queues until the next session while the ledger books it now.
        if not self._is_trading_day(now):
            return False

        return start <= now <= end

    def _order_block_reason(self, side: str) -> Optional[str]:
        """Why a live order must not be sent right now, or None.

        Checked by PaperTrader immediately before every place_order, not only
        at the start of a cycle: a cycle that starts just before the close (or
        the lunch break) can spend minutes in refreshes before it trades.
        Closed = holiday, weekend or outside trading hours. New BUYs are also
        held in the lunch break; exits are not (see _is_lunch_break).
        """
        if not self._is_trading_hours():
            now = datetime.now(self.tz)
            why = holiday_name(self.market_name, now.date())
            return f"market closed ({why or 'outside trading hours'})"
        if side.upper() == "BUY" and self._is_lunch_break():
            return "lunch break"
        return None

    def _is_lunch_break(self) -> bool:
        """True inside the market's midday break (TSE 11:30-12:30 by default).

        New BUYs are deferred here (see _execute_paper_trades); exits are not,
        since a queued MKT sell at the afternoon open is still the fastest way
        out of a position that hit its stop.
        """
        window = self.monitor_config.get(
            "lunch_break", _DEFAULT_LUNCH_BREAK.get(self.market_name))
        if not window:
            return False
        now = datetime.now(self.tz)
        (sh, sm), (eh, em) = (map(int, t.split(":")) for t in window)
        start = now.replace(hour=sh, minute=sm, second=0, microsecond=0)
        end = now.replace(hour=eh, minute=em, second=0, microsecond=0)
        return start <= now < end

    def _is_watchdog_window(self) -> bool:
        """True during the broker watchdog window: 30 min before trading start
        through the end of trading. This widens beyond _is_trading_hours so a
        missed nightly 2FA gets alerted *before* the open instead of 5-10 min
        after, giving the operator time to restart Gateway and approve the
        push without losing market open.
        """
        now = datetime.now(self.tz)
        if not self._is_trading_day(now):
            return False
        start_h, start_m = map(int, self.monitor_config["trading_hours_start"].split(":"))
        end_h, end_m = map(int, self.monitor_config["trading_hours_end"].split(":"))
        # 30 minutes before open
        pre_open = now.replace(hour=start_h, minute=start_m, second=0) - timedelta(minutes=30)
        end = now.replace(hour=end_h, minute=end_m, second=0)
        return pre_open <= now <= end

    def _build_price_table(self, prices: List[dict]) -> Table:
        table = Table(title="Stock Prices", show_header=True, header_style="bold cyan")
        table.add_column("Ticker", style="bold")
        table.add_column("Name", style="dim")
        table.add_column("Price", justify="right")
        table.add_column("Change %", justify="right")
        table.add_column("Volume", justify="right")
        table.add_column("Signal", justify="center")

        for p in prices:
            ticker = p["ticker"]
            name = self.names.get(ticker, "")
            change = p["change_pct"]

            if change > 0:
                change_str = f"[green]+{change:.2f}%[/green]"
            elif change < 0:
                change_str = f"[red]{change:.2f}%[/red]"
            else:
                change_str = f"{change:.2f}%"

            # Get signal for this ticker
            signal_str = ""
            for alert in self.alerts:
                if alert["ticker"] == ticker:
                    sig = alert["signal"]
                    if "BUY" in sig:
                        signal_str = f"[bold green]{sig}[/bold green]"
                    elif "SELL" in sig:
                        signal_str = f"[bold red]{sig}[/bold red]"
                    else:
                        signal_str = sig
                    break

            sym = self.currency_symbol
            table.add_row(
                ticker,
                name,
                f"{sym}{p['price']:,.2f}" if p["price"] else "N/A",
                change_str,
                f"{p['volume']:,.0f}" if p.get("volume") else "N/A",
                signal_str,
            )

        return table

    def _build_alerts_panel(self) -> Panel:
        if not self.alerts:
            return Panel("[dim]No active signals[/dim]", title="Alerts", border_style="dim")

        lines = []
        for alert in self.alerts[-10:]:  # Show last 10
            sig = alert["signal"]
            if "BUY" in sig:
                color = "green"
            elif "SELL" in sig:
                color = "red"
            else:
                color = "yellow"

            name = self.names.get(alert["ticker"], alert["ticker"])
            sym = self.currency_symbol
            lines.append(
                f"[{color}][{alert['time']}] {sig} {name} ({alert['ticker']}) "
                f"@ {sym}{alert['price']:,.2f} (score: {alert['score']})[/{color}]"
            )
            for reason in alert.get("reasons", []):
                lines.append(f"  [dim]- {reason}[/dim]")

        return Panel("\n".join(lines), title="Trading Signals", border_style="bold yellow")

    def _refresh_sentiment(self):
        """Refresh LLM sentiment analysis.

        Interval is configurable via config.llm_sentiment.refresh_interval_seconds
        (default 21600 = 6 hours). Breaking-news path handles event-driven alerts
        separately at 60s cadence, so this only affects how stale the sentiment
        score in the composite signal can get.
        """
        if not self.llm.enabled:
            return

        interval = self.config.get("llm_sentiment", {}).get(
            "refresh_interval_seconds", 6 * 3600
        )

        import time as _time
        now = _time.time()
        if now - self._last_sentiment_time < interval:
            return

        self.console.print("[bold]Refreshing news sentiment via GPT...[/bold]")
        sentiment_data = self.llm.analyze_multiple(
            self.watchlist, self.names, on_progress=self._fast_stop_tick)
        self.strategy.set_sentiment_data(sentiment_data)
        self._last_sentiment_time = now
        self.console.print(
            f"[bold green]Sentiment updated for {len(sentiment_data)} stocks[/bold green]"
        )

    def _refresh_earnings(self):
        """Refresh earnings-gap data once a day.

        Yahoo/yfinance rate-limits aggressively. The tracker itself caches tickers
        with no recent earnings for 7 days, so the per-cycle cost is small, but we
        only trigger the iteration once/day to be safe.
        """
        import time as _time
        now = _time.time()
        if now - self._last_earnings_time < 24 * 3600:
            return

        self.console.print("[bold]Refreshing earnings-day gaps...[/bold]")
        earnings_data = self.earnings.refresh_all(
            self.watchlist, on_progress=self._fast_stop_tick)
        self.strategy.set_earnings_data(earnings_data)
        self._last_earnings_time = now
        self.console.print(
            f"[bold green]Earnings data updated for {len(earnings_data)} stocks[/bold green]"
        )

    def _check_corporate_actions(self):
        """Apply any splits/dividends that occurred for held positions.

        Runs daily, and the tracker's cache lives a little under a day, so an
        event is applied within about a day of its date. Until then the
        yfinance auto_adjust has already re-based live prices while
        entry_price is still pre-split: pnl_pct shows ≈ -50% on a 2:1 split.
        That window is covered by check_stop_loss_take_profit, which asks
        fresh_corporate_actions before it treats such a loss as real.
        """
        if not self.paper_trader or not self.paper_trader.positions:
            return
        import time as _time
        now = _time.time()
        if now - self._last_actions_check < 24 * 3600:
            return

        self.console.print("[bold]Checking corporate actions for held positions...[/bold]")
        actions_by_ticker = {}
        for ticker, pos in self.paper_trader.positions.items():
            # Use last_adjusted_at instead of entry_date so each split/dividend
            # is applied exactly once. With entry_date the same event was
            # picked up every weekly check, compounding entry_price each time
            # and resetting on every container restart.
            since = getattr(pos, "last_adjusted_at", pos.entry_date)
            result = self.corporate_actions.get_actions_since(ticker, since)
            if result and (result["splits"] or result["dividends"]):
                actions_by_ticker[ticker] = result

        if actions_by_ticker:
            applied = self.paper_trader.apply_corporate_actions(actions_by_ticker)
            sym = self.currency_symbol
            for entry in applied:
                if entry["action"] == "ADJUST_SPLIT":
                    self.console.print(
                        f"[bold cyan]SPLIT applied to {entry['name']} "
                        f"({entry['ticker']}): {entry['reason']} on {entry['timestamp'][:10]}"
                        f" — entry now {sym}{entry['price']:.2f}, shares {entry['shares']}[/bold cyan]"
                    )
                elif entry["action"] == "DIVIDEND":
                    self.console.print(
                        f"[bold cyan]DIVIDEND credited for {entry['name']} "
                        f"({entry['ticker']}): {sym}{entry['proceeds']:.2f} "
                        f"({entry['reason']})[/bold cyan]"
                    )

        self._last_actions_check = now

    def fresh_corporate_actions(self, ticker: str, since: str):
        """Splits and dividends of `ticker` after `since`, from an answer at
        most FRESH_ACTIONS_MAX_AGE_S old. None if it cannot be had right now.

        For the ledger's exit check (PaperTrader.corp_action_lookup): a loss
        beyond five times the stop is either a split the ledger does not know
        yet or a real gap, and the daily check above is too slow to tell.
        """
        return self.corporate_actions.get_actions_since(
            ticker, since, max_age=FRESH_ACTIONS_MAX_AGE_S)

    def _send_daily_summary(self):
        """Send a LINE end-of-day summary of paper trading performance.

        Fires once per trading day, shortly after the market closes. Uses the
        data fetcher's cache for current prices — no extra HTTP calls.
        """
        # Either channel will do: _notify falls back to email when LINE is
        # off or over its quota. This used to require LINE.
        if not (self.line.enabled or self.email.enabled) or not self.paper_trader:
            return

        now = datetime.now(self.tz)
        today = now.strftime("%Y-%m-%d")
        if self._last_summary_date == today:
            return

        # Only fire on trading days after trading_hours_end.
        if not self._is_trading_day(now):
            return
        end_h, end_m = map(int, self.monitor_config["trading_hours_end"].split(":"))
        end_time = now.replace(hour=end_h, minute=end_m, second=0, microsecond=0)
        if now < end_time:
            return

        # Build price dict from cached OHLCV (last close) — no network calls.
        price_dict = {}
        for ticker in self.paper_trader.positions:
            df = self.fetcher.get_cached(ticker)
            if df is not None and not df.empty:
                price_dict[ticker] = float(df["Close"].iloc[-1])

        summary = self.paper_trader.get_summary(price_dict)

        today_trades = [
            t for t in self.paper_trader.trade_log
            if t.get("timestamp", "").startswith(today)
        ]
        buys = [t for t in today_trades if t["action"] == "BUY"]
        sells = [t for t in today_trades if t["action"] == "SELL"]
        day_pnl = sum(t.get("pnl", 0) for t in sells)

        sym = self.currency_symbol
        ret = summary["total_return_pct"]
        msg = (
            f"📊 [{self.market_name}] Daily Summary [{self._mode_tag}]\n"
            f"{'🟢' if ret >= 0 else '🔴'} Total return: {ret:+.2f}%\n"
            f"💰 Value: {sym}{summary['total_value']:,.0f} "
            f"(cash {sym}{summary['cash']:,.0f})\n"
            f"📈 Today: {len(buys)} BUY / {len(sells)} SELL"
            + (f" | realized {sym}{day_pnl:+,.0f}" if sells else "")
            + f"\n"
            f"📌 Positions: {summary['open_positions']}/{self.paper_trader.max_positions} open\n"
            f"🏆 Overall: {summary['total_closed_trades']} closed trades, "
            f"{summary['win_rate']:.0f}% win rate"
        )
        if self.paper_trader.broker_readonly:
            # The start-up notice is sent once; without this line a read-only
            # run lasting days would have nothing reminding of it.
            msg += ("\n⚠️ READ-ONLY: no orders are sent; open positions are "
                    "not protected")
        if self.paper_trader.orders_on_hold:
            # Same reason: the hold is announced at start and once per held-
            # back exit, and it lasts until someone confirms the ledger.
            msg += ("\n⚠️ ON HOLD: the ledger was loaded from its previous "
                    "copy; no orders are sent until a checked state.json is "
                    "in place and the monitor is restarted")
        if getattr(self.paper_trader, "save_failing", False) is True:
            msg += ("\n⚠️ LEDGER NOT SAVED: the last save failed (disk full or "
                    "read-only?). No new positions are opened until a save "
                    "works; what happened since is lost on a restart")
        failed_day, failed = self._failures_on
        if failed_day == today and failed:
            # Each kind of failure alerts once and then at growing
            # intervals, so the alerts do not show how often it happened.
            msg += (f"\n⚠️ Loop errors today: {failed} (a step of the monitor "
                    f"raised; see the alerts and the container log)")
        subject = f"[kabu-trader {self.market_name}] Daily summary {today}"
        if self._notify(subject, msg):
            self._last_summary_date = today
            self.console.print(
                f"[bold cyan]Daily summary sent for {self.market_name}[/bold cyan]"
            )

    def _send_sunday_reminder(self):
        """Sunday-evening email reminding the operator to be ready for Monday open.

        The Gateway nightly cycle runs Saturday night JST; if the IB Key push
        is missed, the watchdog stays silent through Sunday (weekend gating)
        and the user finds out only minutes after Monday open — losing the
        first 10-20 minutes of trading to a recovery scramble. This proactive
        nudge gives them Sunday evening to verify Gateway state and put their
        phone on standby for the next nightly cycle.

        Only fires for containers that have a live broker wired in — paper-
        only services don't need the reminder.
        """
        if not self._is_live():
            return
        now = datetime.now(self.tz)
        if now.weekday() != 6:  # Sundays only
            return
        if now.hour < 20:  # fire from 20:00 JST onward
            return
        today = now.strftime("%Y-%m-%d")
        if self._last_sunday_reminder_date == today:
            return

        if is_webapi(self.config.get("broker", {})):
            # No Gateway and no IB Key push with OAuth: say what is true.
            subject = f"[kabu-trader {self.market_name}] Sunday reminder — market opens tomorrow"
            msg = (
                f"⏰ Sunday Reminder [{self.market_name}]\n"
                f"\n"
                f"Tomorrow's market opens at {self.monitor_config['trading_hours_start']} "
                f"{self.monitor_config['timezone']} (if it is a trading day).\n"
                f"The broker connection is the IBKR Web API (OAuth): there is "
                f"no Gateway to restart and no login to approve. The watchdog "
                f"checks the API from 30 min before the open and alerts if it "
                f"stays down.\n"
                f"\n"
                f"This message also shows that the monitor is running."
            )
            if self._notify(subject, msg):
                self._last_sunday_reminder_date = today
                self.console.print(
                    f"[bold cyan]Sunday reminder sent for {self.market_name}[/bold cyan]"
                )
            return

        subject = f"[kabu-trader {self.market_name}] Sunday reminder — verify Gateway for Monday open"
        msg = (
            f"⏰ Sunday Reminder [{self.market_name}]\n"
            f"\n"
            f"Tomorrow's market opens at {self.monitor_config['trading_hours_start']} "
            f"{self.monitor_config['timezone']}.\n"
            f"The IBKR Gateway nightly cycle Saturday night needs an IB Key approval; "
            f"if it was missed, port 4001 is silent right now and the watchdog "
            f"won't alert until 30 min before open at the earliest.\n"
            f"\n"
            f"Quick check:\n"
            f"  ssh kabu-ec2 'sudo ss -tlnp | grep :4001'\n"
            f"\n"
            f"If empty, restart now while you have time:\n"
            f"  ssh kabu-ec2 'docker restart ib-gateway'\n"
            f"and approve the IB Key push within 30 seconds."
        )
        if self._notify(subject, msg):
            self._last_sunday_reminder_date = today
            self.console.print(
                f"[bold cyan]Sunday reminder sent for {self.market_name}[/bold cyan]"
            )

    def _auto_retrain(self):
        """Retrain ML model once per week (Sunday night)."""
        now = datetime.now(self.tz)

        # Only retrain on Sundays after 20:00
        if now.weekday() != 6 or now.hour < 20:
            return

        # Only retrain once per ISO week
        current_week = now.isocalendar()[1]
        if current_week == self._last_retrain_week:
            return

        self.console.print("[bold magenta]Auto-retraining ML model (weekly)...[/bold magenta]")

        try:
            from .ml_model import train_final_model

            params = self.config["strategy"]["params"]
            ml_config = self.config.get("ml", {})

            data = self.fetcher.fetch_multiple(self.watchlist, days=730)
            benchmark_df = self.fetcher.fetch_benchmark(days=730)
            model_name = ml_config.get("model_name", "default")

            model, metrics = train_final_model(
                data, params, benchmark_df,
                forward_days=ml_config.get("forward_days", 5),
                threshold=ml_config.get("threshold", 0.03),
                ml_params=ml_config.get("model_params"),
                save_name=model_name,
            )

            self.strategy.set_ml_model(model)
            self._last_retrain_week = current_week

            self.console.print(
                f"[bold green]ML model retrained — "
                f"Accuracy: {metrics['accuracy']:.3f} | "
                f"AUC-ROC: {metrics['auc_roc']:.3f}[/bold green]"
            )

            self._notify(
                f"[kabu-trader {self.market_name}] ML model retrained",
                (f"🤖 ML Model Retrained [{self._mode_tag}]\n"
                 f"\n"
                 f"Accuracy: {metrics['accuracy']:.3f}\n"
                 f"AUC-ROC: {metrics['auc_roc']:.3f}\n"
                 f"Trained on {len(data)} stocks, 2 years of data"),
            )
        except Exception as e:
            self.console.print(f"[red]Auto-retrain failed: {e}[/red]")

    def _check_breaking_news(self):
        """Check for new headlines since last cycle. Analyze and alert if significant."""
        if not self.llm.enabled:
            return

        from .news_fetcher import fetch_market_news

        news_by_ticker = fetch_market_news(self.market_name, self.names, self.aliases)

        for ticker, news in news_by_ticker.items():
            self._fast_stop_tick()
            new_headlines = []

            for item in news:
                title = item["title"]
                if title and title not in self._seen_headlines:
                    self._seen_headlines.add(title)
                    new_headlines.append(item)

            if not new_headlines:
                continue

            # New headline(s) detected — analyze just these
            name = self.names.get(ticker, ticker)
            headlines_text = "\n".join(
                f"- {h['title']} ({h['publisher']})" for h in new_headlines
            )

            self.console.print(
                f"[bold yellow]Breaking news for {name}:[/bold yellow] "
                f"{new_headlines[0]['title']}"
            )

            result = self.llm.analyze_stock(
                ticker, company_name=name, price=0,
                performance=f"Breaking: {len(new_headlines)} new headline(s)",
            )

            if not result:
                continue

            score = result.get("score", 0)
            reasoning = result.get("reasoning", "")

            # Update sentiment data in strategy
            sentiment_data = dict(self.strategy.sentiment_data)
            sentiment_data[ticker] = result
            self.strategy.set_sentiment_data(sentiment_data)

            # Alert if significant. Threshold is configurable via
            # config.llm_sentiment.breaking_alert_threshold (default 3).
            alert_threshold = self.config.get("llm_sentiment", {}).get(
                "breaking_alert_threshold", 3
            )
            if abs(score) < alert_threshold:
                self.console.print(
                    f"[dim]  → score {score:+d} below threshold "
                    f"±{alert_threshold}, no LINE alert[/dim]"
                )
                continue
            if not self.line.enabled:
                continue

            cooldown_secs = self.config.get("llm_sentiment", {}).get(
                "alert_cooldown_seconds", 21600  # 6h default
            )
            now_ts = time.time()
            last_ts = self._last_news_alert_per_ticker.get(ticker, 0.0)
            if now_ts - last_ts < cooldown_secs:
                remaining_min = int((cooldown_secs - (now_ts - last_ts)) / 60)
                self.console.print(
                    f"[dim]  → {ticker} cooldown active ({remaining_min}m left), no LINE alert[/dim]"
                )
                continue

            direction = "BULLISH" if score > 0 else "BEARISH"
            from .news_fetcher import shorten_url
            link = shorten_url(new_headlines[0].get("link", ""))
            message = (
                f"🚨 Breaking News Alert [{self._mode_tag}]\n"
                f"\n"
                f"{'🟢' if score > 0 else '🔴'} {direction} ({score:+d})\n"
                f"📌 {name} ({ticker})\n"
                f"\n"
                f"📰 {new_headlines[0]['title']}\n"
                f"\n"
                f"💡 {reasoning}"
            )
            if link:
                message += f"\n\n🔗 {link}"

            today = datetime.now(self.tz).strftime("%Y-%m-%d")
            key = f"{today}:news:{ticker}:{new_headlines[0]['title'][:50]}"
            if key not in self._sent_signals:
                subject = f"[kabu-trader {self.market_name}] Breaking: {name} ({ticker}) {direction.lower()}"
                if self._notify(subject, message):
                    self._sent_signals.add(key)
                    self._last_news_alert_per_ticker[ticker] = now_ts
                    self.console.print(
                        f"[bold yellow]Breaking news alert sent for {name}[/bold yellow]"
                    )

    def _refresh_rates(self):
        """Refresh JGB / US yield inputs once a day (fail-open).

        The MOF close lands after the TSE session, so the value the bot sees
        during a session is the previous business day's — the same lag as the
        regime filter's US inputs. A fetch failure keeps the previous data (or
        none), which makes the `rates` scorer silent rather than wrong.
        """
        import time as _time
        if self.rates.data and _time.time() - self.rates._last_refresh < self.rates.refresh_interval:
            return
        try:
            data = self.rates.refresh()
        except Exception as e:  # noqa: BLE001
            self.console.print(f"[yellow]Rates refresh failed: {e}[/yellow]")
            return
        self.strategy.set_rates_data(data)
        for err in self.rates.errors:
            self.console.print(f"[yellow]Rates: {err}[/yellow]")
        if data:
            self.console.print(f"[bold green]Rates: {self.rates.describe(data)}[/bold green]")

    def _evaluate_market_regime(self, benchmark_df):
        """Fetch global-market inputs and evaluate the buy-suppression regime.

        No-op unless `regime_filter_enabled` is set. Fetches the US index
        (^GSPC) and VIX (^VIX) — both update once daily on the US close, which
        lands before the TSE session, so they lead the JP day. Fail-open: any
        fetch error just drops that input; evaluate_regime skips absent gates.
        """
        params = self.strategy_params
        if not params.get("regime_filter_enabled", False):
            return
        us_df = vix_df = None
        us_ticker = params.get("regime_us_ticker", "^GSPC")
        vix_ticker = params.get("regime_vix_ticker", "^VIX")
        if params.get("regime_us_drop_pct") is not None and us_ticker:
            try:
                us_df = self.fetcher.fetch_historical(us_ticker, days=30)
            except Exception as e:
                self.console.print(f"[yellow]Regime: {us_ticker} fetch failed: {e}[/yellow]")
        if params.get("regime_vix_above") is not None and vix_ticker:
            try:
                vix_df = self.fetcher.fetch_historical(vix_ticker, days=30)
            except Exception as e:
                self.console.print(f"[yellow]Regime: {vix_ticker} fetch failed: {e}[/yellow]")
        risk_off = self.strategy.evaluate_regime(benchmark_df, us_df, vix_df)
        if risk_off:
            self.console.print(
                f"[bold yellow]Market regime RISK-OFF — new buys suppressed "
                f"({self.strategy.regime_reason})[/bold yellow]"
            )

    def _check_gap_risk(self):
        """Pre-open overnight gap-down alert (notify-only, no auto-trading).

        The bot only trades in the configured trading hours, so a hard overnight
        US selloff / VIX spike (which leads the JP open) leaves held positions
        exposed to a gap-down that the bot can't exit until the open. This sends
        one LINE+email heads-up in the pre-open window so the operator can act
        manually if they want — it never places an order. Uses the same US/VIX
        inputs as the regime filter but NOT the N225-MA gate (that's a trend
        signal, not an overnight-gap predictor). Opt-in via `gap_alert_enabled`;
        runs once per day, weekdays only.
        """
        params = self.strategy_params
        if not params.get("gap_alert_enabled", False):
            return
        if not self.paper_trader or not self.paper_trader.positions:
            return
        now = datetime.now(self.tz)
        if not self._is_trading_day(now):
            return
        start_h, start_m = map(int, self.monitor_config["trading_hours_start"].split(":"))
        open_t = now.replace(hour=start_h, minute=start_m, second=0, microsecond=0)
        # Window: 2h before the open (US cash close is final by then year-round)
        # through the open. One check per day.
        if not (open_t - timedelta(hours=2) <= now < open_t):
            return
        today = now.strftime("%Y-%m-%d")
        if self._last_gap_alert_date == today:
            return
        self._last_gap_alert_date = today  # US close is final; one check suffices

        reasons = []
        us_ticker = params.get("regime_us_ticker", "^GSPC")
        drop_pct = params.get("gap_alert_us_drop_pct", params.get("regime_us_drop_pct", -1.5))
        try:
            us = self.fetcher.fetch_historical(us_ticker, days=10)["Close"].dropna()
            if len(us) >= 2:
                ret = (us.iloc[-1] / us.iloc[-2] - 1.0) * 100.0
                if ret <= drop_pct:
                    reasons.append(f"{us_ticker} {ret:+.1f}% overnight")
        except Exception:
            pass
        vix_ticker = params.get("regime_vix_ticker", "^VIX")
        vix_above = params.get("regime_vix_above", 25.0)
        try:
            vix = self.fetcher.fetch_historical(vix_ticker, days=10)["Close"].dropna()
            if len(vix) and float(vix.iloc[-1]) >= vix_above:
                reasons.append(f"{vix_ticker} {float(vix.iloc[-1]):.1f}")
        except Exception:
            pass
        if not reasons:
            return

        held = ", ".join(
            f"{self.names.get(t, t)} ({t})" for t in self.paper_trader.positions
        )
        subject = f"[kabu-trader {self.market_name}] Overnight gap-down risk at open"
        msg = (
            f"⚠️ [{self.market_name}] Overnight gap-down risk [{self._mode_tag}]\n"
            f"Trigger: {', '.join(reasons)}\n"
            f"Holdings may open lower: {held}\n"
            f"Bot exits fire only after {self.monitor_config['trading_hours_start']} "
            f"— review if you want to act pre-open."
        )
        self._notify(subject, msg, force_email=True)
        self.console.print(
            f"[bold yellow]Gap-risk alert sent: {', '.join(reasons)}[/bold yellow]"
        )

    def _analyze_signals(self):
        """Fetch recent data and analyze signals for all watchlist stocks."""
        self.alerts = []
        # Each step below can take minutes (cold-start sentiment / earnings
        # refreshes, the 400-ticker fetch); exits are checked between and
        # inside them via _fast_stop_tick so they are not held for the whole
        # cycle.
        self._refresh_sentiment()
        self._fast_stop_tick()
        self._refresh_earnings()
        self._fast_stop_tick()
        self._refresh_rates()
        self._fast_stop_tick()
        self._check_corporate_actions()
        # Ichimoku Senkou_B is rolling(52).max().shift(26) — needs 78 non-NaN
        # bars before the latest. days=60 (~40 trading days) leaves Senkou_A/B
        # NaN at the tail, which made `_score_ichimoku` silently return 0 in
        # live even though it's the highest-weight scorer (2.5) and contributed
        # normally during backtest/training (which fetch 365-730 days).
        # 180 calendar days ≈ 125 trading days gives ample headroom for the
        # 78-bar window plus weekends and holidays.
        benchmark_df = self.fetcher.fetch_benchmark(days=180)
        self.strategy.set_benchmark_data(benchmark_df)
        self._evaluate_market_regime(benchmark_df)
        data = self.fetcher.fetch_multiple(self.watchlist, days=180, interval="1d")
        self._fast_stop_tick()

        counts = Counter()
        for ticker, df in data.items():
            self._fast_stop_tick()
            if len(df) < 30:
                continue
            signal = self.strategy.get_latest_signal(df, ticker)
            self._count_signal(counts, signal)
            if signal.signal != Signal.HOLD:
                is_strong = signal.signal in (Signal.STRONG_BUY, Signal.STRONG_SELL)
                self.alerts.append({
                    "ticker": ticker,
                    "signal": signal.signal.name,
                    "score": signal.score,
                    "price": signal.price,
                    "reasons": signal.reasons,
                    "atr": signal.atr,
                    "time": datetime.now(self.tz).strftime("%H:%M:%S"),
                    "notify": is_strong,
                })

        self.signal_summary = self._summarise_signals(counts)
        self._persist_signals()

    @staticmethod
    def _count_signal(counts: Counter, signal) -> None:
        """Add one analysed ticker to the cycle's signal count. Never raises:
        the count is for the log and signals.json and must not cost a cycle."""
        try:
            name = signal.signal.name
            if name not in Signal.__members__:
                return
            counts["analysed"] += 1
            counts[name] += 1
            origin = signal.vetoed_from
            if origin in ("BUY", "STRONG_BUY"):
                counts["blocked"] += 1
                counts["blocked:" + origin] += 1
                for kind in signal.veto_kinds:
                    counts["by:" + kind] += 1
        except Exception:  # noqa: BLE001 - best effort
            pass

    def _summarise_signals(self, counts: Counter) -> Optional[dict]:
        """What a full cycle's signals came to: the tickers analysed out of
        the watchlist, the signals by kind, and the BUYs the veto turned into
        HOLD, by gate (one BUY can be blocked by several gates, so the gates
        can add up to more than the BUYs blocked). Printed as one line and
        written to signals.json, so that a day without a BUY can be told
        apart: nothing scored high enough, the gates blocked what did, or the
        data did not come (a ticker that was not fetched, or has fewer than
        30 bars, is skipped). A blocked BUY is otherwise a HOLD that leaves
        no trace. None if it cannot be built; never raises."""
        try:
            params = getattr(self.strategy, "params", None) or {}
            enabled = bool(params.get("regime_filter_enabled", False))
            risk_off = bool(getattr(self.strategy, "regime_risk_off", False))
            watchlist = len(self.watchlist)
            summary = {
                "watchlist": watchlist,
                "analysed": counts["analysed"],
                "skipped": max(0, watchlist - counts["analysed"]),
                "signals": {name: counts[name]
                            for name in ("STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL")},
                "buy_blocked": counts["blocked"],
                "strong_buy_blocked": counts["blocked:STRONG_BUY"],
                "blocked_by": {kind: counts["by:" + kind] for kind in VETO_KINDS},
                "regime_filter_enabled": enabled,
                "regime_risk_off": risk_off,
            }
            kinds = summary["signals"]
            gates = summary["blocked_by"]
            regime = ("risk-off" if risk_off else "risk-on") if enabled else "filter off"
            print(f"Signals: {summary['analysed']} of {watchlist} analysed, "
                  f"STRONG_BUY {kinds['STRONG_BUY']}, BUY {kinds['BUY']}, SELL {kinds['SELL']}, "
                  f"STRONG_SELL {kinds['STRONG_SELL']}, HOLD {kinds['HOLD']} "
                  f"(blocked BUYs {summary['buy_blocked']}: regime {gates['regime']}, "
                  f"ML {gates['ml']}, RSI {gates['rsi']}, Bollinger {gates['bollinger']}); "
                  f"regime {regime}")
            return summary
        except Exception as e:  # noqa: BLE001 - best effort
            print(f"Signal summary unavailable: {type(e).__name__}: {e}")
            return None

    def _persist_signals(self):
        """Write the current watchlist signals to state_dir/signals.json.

        The push_taskai cron is a separate process and can't see this monitor's
        in-memory alerts, so we snapshot them to disk. TaskAI reads this file and
        shows "現在どの銘柄に BUY/SELL シグナルが出ているか" in the chat / 投資タブ.
        Best-effort: a write failure must never break the monitoring loop.
        """
        if not self.state_dir_path:
            return
        try:
            self.state_dir_path.mkdir(parents=True, exist_ok=True)
            payload = {
                "generated_at": datetime.now(self.tz).isoformat(timespec="seconds"),
                "market": self.market_name,
                "signals": [
                    {
                        "ticker": a["ticker"],
                        "name": self.names.get(a["ticker"], ""),
                        "signal": a["signal"],
                        "score": a["score"],
                        "price": a["price"],
                        "reasons": a["reasons"],
                    }
                    for a in self.alerts
                ],
            }
            # The cycle's count of signals and blocked BUYs (see
            # _summarise_signals); readers that do not know the key ignore it.
            summary = getattr(self, "signal_summary", None)
            if summary is not None:
                payload["summary"] = summary
            tmp = self.state_dir_path / "signals.json.tmp"
            final = self.state_dir_path / "signals.json"
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(final)  # atomic swap so push never reads a half-written file
        except Exception as e:  # noqa: BLE001 - best effort
            self.console.print(f"[dim]signals.json write failed: {e}[/dim]")

    def _send_line_alerts(self):
        """Send LINE messages for STRONG_BUY/STRONG_SELL signals across the watchlist.

        Off by default — fires per signal regardless of whether a trade actually
        executes, which can blow through LINE's 200 msg/month free quota fast.
        Enable via config.line.notify_strong_signals: true if you want them.
        """
        if not self.config.get("line", {}).get("notify_strong_signals", False):
            return

        today = datetime.now(self.tz).strftime("%Y-%m-%d")
        for alert in self.alerts:
            if not alert.get("notify", False):
                continue
            key = f"{today}:{alert['ticker']}:{alert['signal']}"
            if key not in self._sent_signals:
                name = self.names.get(alert["ticker"], "")
                message = self.line.format_alert(alert, name)
                subject = f"[kabu-trader {self.market_name}] {alert['signal']} {name or alert['ticker']}"
                if self._notify(subject, message):
                    self._sent_signals.add(key)
                    self.console.print(f"[bold yellow]Strong-signal alert sent for {alert['ticker']}[/bold yellow]")

    def _notify_exit_action(self, action):
        """Print + LINE/email a stop-loss / take-profit / trailing exit."""
        sym = self.currency_symbol
        pnl = action["pnl"]
        color = "green" if pnl > 0 else "red"
        self.console.print(
            f"[bold {color}]PAPER {action['action']}: {action['name']} ({action['ticker']}) "
            f"@ {sym}{action['price']:,.2f} | {action['reason']} | "
            f"P&L: {sym}{pnl:+,.2f} ({action['pnl_pct']:+.1f}%)[/bold {color}]"
        )
        msg = (
            f"📋 [{self.market_name}] Trade: {action['reason'].upper()} [{self._mode_tag}]\n"
            f"{'🟢' if pnl > 0 else '🔴'} SELL {action['name']}\n"
            f"💰 {sym}{action['price']:,.2f} → P&L: {sym}{pnl:+,.2f} ({action['pnl_pct']:+.1f}%)"
        )
        subject = (
            f"[kabu-trader {self.market_name}] {action['reason'].upper()} "
            f"{action['name']} ({action['ticker']}) {action['pnl_pct']:+.1f}%"
        )
        self._notify(subject, msg)

    def _run_fast_stop_check(self):
        """Exit-only check run between full cycles to cut sell latency.

        Fetches current prices for HELD positions only (a handful of tickers,
        so it's cheap) and fires stop-loss / take-profit / trailing / time
        exits through the same path as the full cycle. No signal scan and no
        new entries — a fast drop is exited near the fast interval instead of
        waiting for the next ~full-cycle (~6 min) sweep. Held prices come from
        the live broker's IBKR real-time snapshot when available (yfinance,
        which is ~15-20 min delayed for TSE, is the fallback). Fills of live
        orders still working at the broker are booked first. No-op outside
        trading hours.
        """
        if not self.paper_trader:
            return
        if not self._is_trading_hours():
            return
        self._poll_pending_orders()
        if not self.paper_trader.positions:
            return
        price_dict = {}
        sources = []
        for ticker in list(self.paper_trader.positions.keys()):
            price, source = self._held_price(ticker)
            if price:
                price_dict[ticker] = price
                sources.append(f"{ticker}={price:g}({source})")
        if not price_dict:
            return
        self.console.print(f"[dim]Fast stop-check: {' '.join(sources)}[/dim]")
        now_str = datetime.now(self.tz).strftime("%Y-%m-%d %H:%M:%S")
        for action in self.paper_trader.check_stop_loss_take_profit(price_dict, now_str):
            self._notify_exit_action(action)

    def _poll_pending_orders(self):
        """Book fills of live orders still working at the broker (see
        PaperTrader.pending_orders) and announce them like any other trade."""
        if not self.paper_trader or not getattr(self.paper_trader, "pending_orders", None):
            return
        now_str = datetime.now(self.tz).strftime("%Y-%m-%d %H:%M:%S")
        for action in self.paper_trader.poll_pending_orders(now_str):
            if action["action"] == "SELL":
                self._notify_exit_action(action)
                continue
            sym = self.currency_symbol
            name, ticker = action["name"], action["ticker"]
            self.console.print(
                f"[bold green]{self._mode_label.upper()} BUY filled: {name} ({ticker}) "
                f"{action['shares']} shares @ {sym}{action['price']:,.2f}[/bold green]"
            )
            if self.config.get("line", {}).get("notify_paper_trades", True):
                self._notify(
                    f"[kabu-trader {self.market_name}] {self._mode_label} BUY {name} ({ticker})",
                    (f"🛒 [{self.market_name}] {self._mode_label} BUY filled [{self._mode_tag}]\n"
                     f"🟢 {name} ({ticker})\n"
                     f"💰 {action['shares']} shares @ {sym}{action['price']:,.2f}"),
                )

    def _held_price(self, ticker: str):
        """Current price for a held ticker, as (price, source).

        Prefers the live broker's IBKR real-time snapshot (removes yfinance's
        ~15-20 min TSE delay) for the exit path; falls back to a fresh yfinance
        daily bar when there's no live broker or the snapshot fails/returns 0.
        fetch_current_prices only reads the full cycle's cache, so the fallback
        calls fetch_historical for a real network fetch. Returns (None, "") if
        every source fails.
        """
        broker = getattr(self.paper_trader, "live_broker", None) if self.paper_trader else None
        if broker is not None:
            try:
                q = broker.get_quote(ticker)
                px = q.get("last") or 0
                if not px:  # no trade tick yet — use mid, then prior close
                    bid, ask = q.get("bid") or 0, q.get("ask") or 0
                    px = (bid + ask) / 2 if bid and ask else (q.get("close") or 0)
                if px:
                    return float(px), "IBKR"
            except Exception as e:
                self.console.print(
                    f"[yellow]Fast stop-check: {ticker} IBKR quote failed ({e}); using yfinance[/yellow]"
                )
        try:
            df = self.fetcher.fetch_historical(ticker, days=5)
            if df is not None and len(df):
                return float(df["Close"].iloc[-1]), "yf"
        except Exception as e:
            self.console.print(f"[yellow]Fast stop-check: {ticker} fetch failed: {e}[/yellow]")
        return None, ""

    def _fast_stop_tick(self):
        """Run the exit check from inside a long step of the full cycle.

        The fast-stop loop otherwise runs only in the sleep between full
        cycles, so everything a cycle does before trading — a cold-start
        earnings refresh alone sleeps 2 s per ticker, 13+ min for 400 — held
        every stop-loss, take-profit and trailing exit. Long loops call this
        between items; it runs _run_fast_stop_check at most once per
        fast_stop_interval_seconds (and, like that check, only in trading
        hours). Same thread as the cycle on purpose: the ledger is never
        changed concurrently. A failure is logged and does not abort the
        step that called it.
        """
        fast = self.monitor_config.get("fast_stop_interval_seconds", 0)
        if not fast or self._in_fast_stop:
            return
        now = time.monotonic()
        if now - self._last_fast_stop < fast:
            return
        self._last_fast_stop = now
        self._in_fast_stop = True
        try:
            self._run_fast_stop_check()
        except Exception as e:  # noqa: BLE001 - never break the refresh
            # Reported like any other failed step: an exit check that fails
            # is a stop that may not fire.
            self._report_failure(EXIT_CHECK, e)
        finally:
            self._in_fast_stop = False

    def _sleep_with_fast_stops(self, interval):
        """Sleep `interval` seconds, running _run_fast_stop_check every
        `fast_stop_interval_seconds` in between (if configured and shorter)."""
        fast = self.monitor_config.get("fast_stop_interval_seconds", 0)
        if not fast or fast >= interval:
            time.sleep(interval)
            return
        remaining = interval
        while remaining > 0:
            chunk = min(fast, remaining)
            time.sleep(chunk)
            remaining -= chunk
            if remaining > 0:
                # Guarded: an exception here used to end the process, and the
                # exit check is the last thing that should stop running.
                self._step(EXIT_CHECK, self._run_fast_stop_check)
                self._last_fast_stop = time.monotonic()

    def _execute_paper_trades(self, prices: list):
        """Execute paper trades based on current signals and prices."""
        if not self.paper_trader:
            return

        now_str = datetime.now(self.tz).strftime("%Y-%m-%d %H:%M:%S")
        sym = self.currency_symbol

        # Build price dict
        price_dict = {p["ticker"]: p["price"] for p in prices if p.get("price")}

        # Book fills of orders left working by earlier cycles before
        # evaluating exits on the positions they change.
        self._poll_pending_orders()

        # Check stop loss / take profit first
        sl_tp_actions = self.paper_trader.check_stop_loss_take_profit(price_dict, now_str)
        for action in sl_tp_actions:
            self._notify_exit_action(action)

        # Process signals. During the midday break new BUYs (and rotations,
        # which end in a BUY) wait for the afternoon session — an order sent
        # now can't fill until the open auction (1878.T/2124.T, 2026-12-01).
        lunch = self._is_lunch_break()
        if lunch and any(a["signal"] in ("STRONG_BUY", "BUY") for a in self.alerts):
            self.console.print("[dim]Lunch break — new BUYs deferred to the afternoon session[/dim]")
        def announce_sell(action, ticker, name, price, note=""):
            pnl = action["pnl"]
            color = "green" if pnl > 0 else "red"
            self.console.print(
                f"[bold {color}]{self._mode_label.upper()} SELL: {name} ({ticker}) "
                f"@ {sym}{price:,.2f} | P&L: {sym}{pnl:+,.2f} "
                f"({action['pnl_pct']:+.1f}%){note}[/bold {color}]"
            )
            if self.config.get("line", {}).get("notify_paper_trades", True):
                self._notify(
                    (f"[kabu-trader {self.market_name}] {self._mode_label} SELL "
                     f"{name} ({ticker}) {action['pnl_pct']:+.1f}%"),
                    (f"📋 [{self.market_name}] {self._mode_label} SELL [{self._mode_tag}]{note}\n"
                     f"{'🟢' if pnl > 0 else '🔴'} {name} ({ticker})\n"
                     f"💰 @ {sym}{price:,.2f}\n"
                     f"📊 P&L: {sym}{pnl:+,.2f} ({action['pnl_pct']:+.1f}%)"),
                )

        # What became of each BUY signal, for one line after the loop: most
        # of the ways a BUY is not bought print nothing of their own.
        buy_outcomes: Counter = Counter()
        # SELLs first, then the BUYs by score (see _trade_order).
        for alert in _trade_order(self.alerts, now_str[:10]):
            ticker = alert["ticker"]
            is_buy = alert["signal"] in ("STRONG_BUY", "BUY")
            if lunch and is_buy:
                buy_outcomes["lunch_break"] += 1
                continue
            price = price_dict.get(ticker, 0)
            if price <= 0:
                if is_buy:
                    buy_outcomes["no_price"] += 1
                continue

            name = self.names.get(ticker, ticker)
            action = self.paper_trader.process_signal(
                ticker=ticker, name=name, signal=alert["signal"],
                score=alert["score"], price=price, reasons=alert["reasons"],
                timestamp=now_str, current_prices=price_dict,
                atr=alert.get("atr"),
            )
            if is_buy:
                _count_buy_outcome(buy_outcomes, self.paper_trader, action)

            # A rotation sold a position to make room for this BUY. The
            # ledger returns the BUY alone (or nothing, when the SELL was
            # booked and the BUY did not follow), so the sale used to go
            # unannounced.
            sold = getattr(self.paper_trader, "rotated_out", None)
            if isinstance(sold, dict) and sold.get("action") == "SELL":
                announce_sell(sold, sold["ticker"],
                              self.names.get(sold["ticker"], sold["ticker"]),
                              sold["price"], note=" (rotated out)")

            if action:
                # Per-trade LINE notifications can be muted to conserve LINE
                # quota (free tier is 500 msgs/month). Daily summary + STRONG
                # signals + breaking news fire regardless.
                notify_trades = self.config.get("line", {}).get("notify_paper_trades", True)
                if action["action"] == "BUY":
                    self.console.print(
                        f"[bold green]{self._mode_label.upper()} BUY: {name} ({ticker}) "
                        f"{action['shares']} shares @ {sym}{price:,.2f} "
                        f"(score: {action['score']})[/bold green]"
                    )
                    if notify_trades:
                        self._notify(
                            f"[kabu-trader {self.market_name}] {self._mode_label} BUY {name} ({ticker})",
                            (f"🛒 [{self.market_name}] {self._mode_label} BUY [{self._mode_tag}]\n"
                             f"🟢 {name} ({ticker})\n"
                             f"💰 {action['shares']} shares @ {sym}{price:,.2f}\n"
                             f"📊 Signal score: {action['score']:+d}"),
                        )
                elif action["action"] == "SELL":
                    announce_sell(action, ticker, name, price)

        try:
            line = _buy_outcome_line(buy_outcomes)
            if line:
                print(line)
        except Exception:  # noqa: BLE001 - the line must not cost the snapshot
            pass

        # Daily snapshot
        self.paper_trader.take_daily_snapshot(price_dict, now_str)

    def _build_paper_panel(self, prices: list) -> Panel:
        """Build trading status panel (Paper or Live depending on broker wiring)."""
        if not self.paper_trader:
            return Panel("[dim]Trading disabled[/dim]", title="Trading", border_style="dim")

        price_dict = {p["ticker"]: p["price"] for p in prices if p.get("price")}
        summary = self.paper_trader.get_summary(price_dict)

        ret = summary["total_return_pct"]
        ret_color = "green" if ret > 0 else "red" if ret < 0 else "white"
        sym = self.currency_symbol

        lines = [
            f"Capital: {sym}{summary['initial_capital']:,.2f} → {sym}{summary['total_value']:,.2f} "
            f"[{ret_color}]({ret:+.2f}%)[/{ret_color}]",
            f"Cash: {sym}{summary['cash']:,.2f} | Positions: {summary['open_positions']}/{self.paper_trader.max_positions}",
            f"Trades: {summary['total_closed_trades']} closed "
            f"(Win: {summary['winning_trades']} / Loss: {summary['losing_trades']} | "
            f"Rate: {summary['win_rate']:.0f}%)",
            f"Running: {summary['days_running']} day(s)",
        ]

        # Show open positions
        if self.paper_trader.positions:
            lines.append("")
            lines.append("[bold]Open positions:[/bold]")
            for ticker, pos in self.paper_trader.positions.items():
                price = price_dict.get(ticker, pos.entry_price)
                pnl = pos.pnl(price)
                pnl_pct = pos.pnl_pct(price)
                color = "green" if pnl > 0 else "red"
                lines.append(
                    f"  [{color}]{pos.name} ({ticker}): "
                    f"{pos.shares} shares @ {sym}{pos.entry_price:,.2f} → {sym}{price:,.2f} "
                    f"({sym}{pnl:+,.2f} / {pnl_pct:+.1f}%)[/{color}]"
                )

        panel_title = f"{self._mode_label} Trading"
        panel_color = "bold red" if self._is_live() else "bold cyan"
        return Panel("\n".join(lines), title=panel_title, border_style=panel_color)

    def run_once(self):
        """Run a single monitoring cycle and print results."""
        self.console.print("\n[bold]Fetching data...[/bold]")
        self._check_broker_health()
        self._check_breaking_news()
        self._trade_cycle()

    def _trade_cycle(self):
        """Signals, trades and the status tables of one full cycle."""
        self._analyze_signals()
        self._send_line_alerts()

        prices = self.fetcher.fetch_current_prices(self.watchlist)

        # Execute paper trades
        self._execute_paper_trades(prices)

        self.console.print()
        self.console.print(self._build_price_table(prices))
        self.console.print()
        self.console.print(self._build_alerts_panel())
        self.console.print()
        self.console.print(self._build_paper_panel(prices))

        now = datetime.now(self.tz).strftime("%Y-%m-%d %H:%M:%S %Z")
        self.console.print(f"\n[dim]Last updated: {now}[/dim]")

    def run_continuous(self):
        """Run continuous monitoring loop."""
        interval = self.monitor_config["interval_seconds"]

        tz_label = str(self.tz).split("/")[-1] if "/" in str(self.tz) else str(self.tz)
        self.console.print(Panel(
            f"Monitoring {len(self.watchlist)} [{self.market_name}] stocks every {interval}s\n"
            f"Trading hours: {self.monitor_config['trading_hours_start']} - "
            f"{self.monitor_config['trading_hours_end']} {tz_label}\n"
            f"Press Ctrl+C to stop",
            title=f"Kabu Trader Monitor [{self.market_name}]",
            border_style="bold blue",
        ))

        if self.market_name in ("JP", "US") and not calendar_available():
            # Fall back to weekdays (+ the TSE Dec 31 - Jan 3 break) rather
            # than stopping exits, but make the gap visible.
            self._notify(
                f"[kabu-trader {self.market_name}] Exchange holiday calendar unavailable",
                "⚠️ The `holidays` package is not installed: exchange holidays "
                "other than the TSE year-end break are treated as trading days. "
                "Rebuild the image from requirements.txt.",
                force_email=True,
            )

        try:
            while True:
                # _run_cycle guards its steps one by one; this catches what
                # is left (the hours check, a status line). Either way the
                # sleep below runs, so a round that fails at once cannot
                # turn into a busy loop.
                self._step("Monitor cycle", self._run_cycle)
                self._sleep_with_fast_stops(interval)
        except KeyboardInterrupt:
            self.console.print("\n[bold]Monitor stopped.[/bold]")

    def _run_cycle(self):
        """One round of the continuous loop. Each step runs under _step, so
        a step that fails is reported and the others still run."""
        if self._is_trading_hours():
            self.console.print("\n[bold]Fetching data...[/bold]")
            self._step("Broker health check", self._check_broker_health)
            self._step("Breaking-news check", self._check_breaking_news)
            # One step: trading on signals that were only half analysed is
            # worse than skipping this round.
            if not self._step("Trading cycle", self._trade_cycle):
                # The cycle's own exit check may not have been reached, and
                # the one in the sleep below only runs when
                # fast_stop_interval_seconds is set: without this a cycle
                # that fails on every round would leave no exit check at all.
                self._step(EXIT_CHECK, self._run_fast_stop_check)
            return
        # Outside market hours: still check for breaking news. Also book
        # closing-auction fills / expiries of orders left working at the
        # close (status queries, no orders).
        self._step("Working-order check", self._poll_pending_orders)
        self._step("Breaking-news check", self._check_breaking_news)
        self._step("Sentiment refresh", self._refresh_sentiment)
        self._step("Earnings refresh", self._refresh_earnings)
        self._step("Corporate-actions check", self._check_corporate_actions)
        self._step("Daily summary", self._send_daily_summary)
        self._step("Sunday reminder", self._send_sunday_reminder)
        self._step("Broker health check", self._check_broker_health)  # active 30 min before open
        self._step("Gap-risk check", self._check_gap_risk)  # pre-open overnight gap-down alert
        self._step("Model retrain", self._auto_retrain)
        now = datetime.now(self.tz).strftime("%H:%M:%S")
        self.console.print(
            f"[dim][{now}] Market closed. Watching for news...[/dim]"
        )
