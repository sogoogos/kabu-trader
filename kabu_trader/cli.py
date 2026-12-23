"""CLI interface for Kabu Trader."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from .data_fetcher import DataFetcher
from .strategy import SwingCompositeStrategy
from .backtester import Backtester
from .brokers import WEBAPI_TYPES as _WEBAPI_TYPES
from .monitor import Monitor
from .llm_sentiment import LLMSentimentAnalyzer


console = Console()

DEFAULT_CONFIG = Path(__file__).parent.parent / "config" / "default.json"


def load_config(config_path: Optional[str] = None) -> dict:
    import os
    path = Path(config_path) if config_path else Path(
        os.environ.get("KABU_CONFIG", DEFAULT_CONFIG)
    )
    with open(path) as f:
        return json.load(f)


def get_market_settings(config: dict) -> dict:
    """Extract market-level settings (benchmark, currency, lot size, etc.)."""
    market = config.get("market", {})
    return {
        "currency_symbol": market.get("currency_symbol", "¥"),
        "currency_code": market.get("currency_code", "JPY"),
        "benchmark_ticker": market.get("benchmark_ticker", "^N225"),
        "benchmark_name": market.get("benchmark_name", "Nikkei 225"),
        "market_name": market.get("name", "JP"),
        "state_dir": market.get("state_dir"),
    }


def cmd_backtest(args):
    """Run backtest on historical data."""
    config = load_config(args.config)
    market = get_market_settings(config)
    tickers = args.tickers or config["watchlist"]
    days = args.days or config["backtest"]["lookback_days"]
    names = config.get("watchlist_names", {})
    model_name = config.get("ml", {}).get("model_name", "default")

    console.print(Panel(
        f"Running backtest on {len(tickers)} [{market['market_name']}] stocks over {days} days",
        title="Backtest",
        border_style="bold blue",
    ))

    fetcher = DataFetcher(benchmark_ticker=market["benchmark_ticker"])
    strategy = SwingCompositeStrategy(config["strategy"]["params"], market["benchmark_name"])
    backtester = Backtester(config["backtest"], currency_symbol=market["currency_symbol"])

    # Load ML model if available
    from .ml_model import MLPredictor
    ml = MLPredictor()
    if ml.load(model_name):
        strategy.set_ml_model(ml)
        console.print(f"[bold green]ML model '{model_name}' loaded[/bold green]")

    console.print("[bold]Fetching historical data...[/bold]")
    benchmark_df = fetcher.fetch_benchmark(days=days)
    strategy.set_benchmark_data(benchmark_df)
    data = fetcher.fetch_multiple(tickers, days=days)

    if not data:
        console.print("[red]No data fetched. Check your tickers.[/red]")
        return

    results = backtester.run_multiple(data, strategy)

    # Summary table
    table = Table(title="Backtest Results", show_header=True, header_style="bold cyan")
    table.add_column("Ticker", style="bold")
    table.add_column("Name", style="dim")
    table.add_column("Return", justify="right")
    table.add_column("Trades", justify="right")
    table.add_column("Win Rate", justify="right")
    table.add_column("Profit Factor", justify="right")
    table.add_column("Max DD", justify="right")
    table.add_column("Sharpe", justify="right")

    total_return = 0
    for ticker, result in results.items():
        s = result.summary()
        name = names.get(ticker, "")
        ret = result.total_return_pct
        total_return += ret

        ret_str = f"[green]{ret:+.2f}%[/green]" if ret > 0 else f"[red]{ret:+.2f}%[/red]"

        table.add_row(
            ticker, name, ret_str, str(s["total_trades"]),
            s["win_rate"], s["profit_factor"], s["max_drawdown"], s["sharpe_ratio"],
        )

    console.print()
    console.print(table)

    avg_return = total_return / len(results) if results else 0
    console.print(f"\n[bold]Average return: {avg_return:+.2f}%[/bold]")

    # Detailed trade log if requested
    if args.verbose:
        for ticker, result in results.items():
            name = names.get(ticker, ticker)
            console.print(f"\n[bold]Trade log for {name} ({ticker}):[/bold]")
            trade_table = Table(show_header=True, header_style="dim")
            trade_table.add_column("Entry Date")
            trade_table.add_column("Exit Date")
            trade_table.add_column("Entry Price", justify="right")
            trade_table.add_column("Exit Price", justify="right")
            trade_table.add_column("Shares", justify="right")
            trade_table.add_column("P&L", justify="right")
            trade_table.add_column("P&L %", justify="right")
            trade_table.add_column("Reason")

            sym = market["currency_symbol"]
            for trade in result.trades:
                pnl = trade.pnl
                pnl_str = f"[green]{sym}{pnl:+,.2f}[/green]" if pnl > 0 else f"[red]{sym}{pnl:+,.2f}[/red]"
                pnl_pct = trade.pnl_pct
                pnl_pct_str = f"[green]{pnl_pct:+.2f}%[/green]" if pnl_pct > 0 else f"[red]{pnl_pct:+.2f}%[/red]"

                trade_table.add_row(
                    str(trade.entry_date.date()),
                    str(trade.exit_date.date()) if trade.exit_date else "OPEN",
                    f"{sym}{trade.entry_price:,.2f}",
                    f"{sym}{trade.exit_price:,.2f}" if trade.exit_price else "-",
                    str(trade.shares),
                    pnl_str,
                    pnl_pct_str,
                    trade.exit_reason,
                )

            console.print(trade_table)


def cmd_monitor(args):
    """Start real-time monitoring."""
    config = load_config(args.config)
    market = get_market_settings(config)
    names = config.get("watchlist_names", {})
    aliases = config.get("watchlist_aliases", {})
    model_name = config.get("ml", {}).get("model_name", "default")
    monitor = Monitor(config, names, aliases)

    # Load ML model if available
    from .ml_model import MLPredictor
    ml = MLPredictor()
    if ml.load(model_name):
        monitor.strategy.set_ml_model(ml)
        console.print(f"[bold green]ML model '{model_name}' loaded[/bold green]")

    # Enable paper trading
    if args.paper:
        state_dir = Path(market["state_dir"]) if market["state_dir"] else None
        marker_dir = _ledger_dir(state_dir)

        # Optional live broker. Off by default — must be explicitly enabled in config.
        live_broker = None
        broker_cfg = config.get("broker", {})
        if broker_cfg.get("enabled", False):
            live_broker = _init_live_broker(broker_cfg, monitor, marker_dir)

        monitor.paper_trader = _open_ledger(
            config["backtest"], monitor, state_dir, live_broker, marker_dir
        )
        monitor.line.paper_mode = True if live_broker is None else False
        summary = monitor.paper_trader.get_summary()
        sym = market["currency_symbol"]
        is_live = live_broker is not None
        mode_label = "Live" if is_live else "Paper"
        console.print(Panel(
            f"{mode_label} trading enabled [{market['market_name']}]\n"
            f"Capital: {sym}{summary['initial_capital']:,.2f} | "
            f"Current: {sym}{summary['total_value']:,.2f} ({summary['total_return_pct']:+.2f}%)\n"
            f"Open positions: {summary['open_positions']} | "
            f"Closed trades: {summary['total_closed_trades']}",
            title=f"{mode_label} Trading",
            border_style="bold red" if is_live else "bold cyan",
        ))

    if args.once:
        monitor.run_once()
    else:
        monitor.run_continuous()


def _name_lookup(config: dict):
    """Return a function that maps a ticker to a company name.

    Handles both our local convention ("7203.T") and IBKR's bare-symbol form
    ("7203") that comes from execution records.
    """
    names = config.get("watchlist_names", {})

    def fn(ticker: str) -> str:
        if ticker in names:
            return names[ticker]
        # IBKR fills give bare symbols ("7203"); try with .T suffix
        if f"{ticker}.T" in names:
            return names[f"{ticker}.T"]
        return ""
    return fn


def cmd_broker(args):
    """Show the live broker account state (positions, orders, fills, cash)."""
    config = load_config(args.config)
    market = get_market_settings(config)
    broker_cfg = config.get("broker", {})
    if not broker_cfg.get("enabled"):
        console.print("[yellow]broker not enabled in config[/yellow]")
        return

    broker = _build_live_broker(broker_cfg, client_id=97, readonly=True)
    sym = market["currency_symbol"]
    mode = "PAPER" if broker_cfg.get("paper", True) else "LIVE"
    name_of = _name_lookup(config)

    try:
        broker.connect()

        summary = broker.get_account_summary()
        sum_table = Table(title=f"Account [{mode}]")
        sum_table.add_column("Tag"); sum_table.add_column("Value", justify="right")
        for tag in ("NetLiquidation", "TotalCashValue", "AvailableFunds", "BuyingPower"):
            v = summary.get(tag)
            sum_table.add_row(tag, f"{sym}{v:,.2f}" if v is not None else "—")
        console.print(sum_table)

        pos = broker.get_positions()
        if pos:
            pt = Table(title="Positions")
            pt.add_column("Ticker"); pt.add_column("Name")
            pt.add_column("Shares", justify="right"); pt.add_column("Avg cost", justify="right")
            for p in pos:
                pt.add_row(p["ticker"], name_of(p["ticker"]), str(p["shares"]),
                           f"{sym}{p['avg_cost']:,.2f}")
            console.print(pt)
        else:
            console.print("[dim]No open positions.[/dim]")

        orders = broker.get_orders()
        if orders:
            ot = Table(title="Open orders")
            for c in ("Order", "Ticker", "Name", "Side", "Shares", "Status", "Filled"):
                ot.add_column(c)
            for o in orders:
                ot.add_row(
                    str(o["order_id"]), o["ticker"], name_of(o["ticker"]),
                    o["side"], str(o["shares"]), o["status"], str(o["filled"]),
                )
            console.print(ot)
        else:
            console.print("[dim]No working orders.[/dim]")

        # Recent fills (today only, by IBKR's wall clock). Only the TWS-API
        # adapter exposes ib_insync's fills(); skip for the Web API adapter.
        from datetime import datetime, timezone
        today = datetime.now(timezone.utc).date()
        ib = getattr(broker, "_ib", None)
        fills = [f for f in ib.fills() if f.execution.time.date() == today] if ib else []
        if fills:
            ft = Table(title=f"Today's fills ({today})")
            for c in ("Time", "Ticker", "Name", "Side", "Shares", "Price"):
                ft.add_column(c)
            for f in fills:
                ft.add_row(
                    f.execution.time.strftime("%H:%M:%S"),
                    f.contract.symbol,
                    name_of(f.contract.symbol),
                    f.execution.side,
                    f"{int(f.execution.shares)}",
                    f"{sym}{float(f.execution.price):,.2f}",
                )
            console.print(ft)
        else:
            console.print("[dim]No fills today.[/dim]")
    finally:
        broker.disconnect()



def _build_live_broker(broker_cfg, *, client_id, readonly):
    """Construct the configured broker adapter.

    broker.type "ibkr" (default) → TWS-API IBKRBroker (needs IB Gateway);
    "webapi"/"ibkr_webapi"/"oauth" → OAuth Web API IBKRWebAPIBroker (no Gateway).
    host/port/client_id are ignored by the Web API adapter. Raises ValueError on
    an unknown type.
    """
    broker_type = broker_cfg.get("type", "ibkr").lower()
    paper = broker_cfg.get("paper", True)
    if broker_type in _WEBAPI_TYPES:
        from .brokers.ibkr_webapi import IBKRWebAPIBroker
        return IBKRWebAPIBroker(
            account_id=broker_cfg.get("account_id"),
            paper=paper,
            readonly=readonly,
        )
    if broker_type == "ibkr":
        from .brokers.ibkr import IBKRBroker
        return IBKRBroker(
            host=broker_cfg.get("host", "127.0.0.1"),
            port=broker_cfg.get("port", 4002),
            client_id=client_id,
            paper=paper,
            readonly=readonly,
        )
    raise ValueError(f"Unknown broker.type: {broker_type}")


# Exit status of `monitor` when broker.enabled is true but no adapter could be
# built. Non-zero so the supervisor (docker restart policy, deploy checks)
# sees a failed start instead of a healthy-looking process.
BROKER_INIT_EXIT_CODE = 2
# Start-up alerts are rate-limited across restarts with marker files next to
# the ledger: after the non-zero exit the restart policy brings the monitor
# straight back (about once a minute), and LINE's free tier is 200 messages a
# month.
BROKER_ALERT_COOLDOWN_S = 6 * 3600
BROKER_INIT_MARKER = "broker_init_failed.json"
BROKER_READONLY_MARKER = "broker_readonly.json"
# When the marker cannot be written (read-only or full filesystem) nothing
# remembers that the alert went out, and the restart loop would send it again
# every minute, on both channels, until the LINE quota is gone. A monitor
# that is about to exit waits this long first, which slows the loop instead.
BROKER_ALERT_UNRECORDED_PAUSE_S = 30 * 60
# Same for a ledger that cannot be loaded (state.json and its previous copy
# both unusable): same exit status, same rate limit.
LEDGER_EXIT_CODE = BROKER_INIT_EXIT_CODE
LEDGER_MARKER = "ledger_unusable.json"


def _ledger_dir(state_dir) -> Path:
    """The directory PaperTrader keeps the ledger in for this `state_dir`
    (relative paths are relative to the project root, not to the cwd)."""
    from .paper_trader import DEFAULT_DATA_DIR, PROJECT_ROOT

    if not state_dir:
        return DEFAULT_DATA_DIR
    path = Path(state_dir)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _broker_alert_due(marker: Path, now: float) -> bool:
    """True unless an alert for this condition went out within the cooldown.

    A missing or unreadable marker, or one dated in the future, counts as due:
    a repeated alert is cheaper than a silent dead monitor.
    """
    try:
        last = float(json.loads(marker.read_text())["alerted_at"])
    except Exception:
        return True
    return not (0 <= now - last < BROKER_ALERT_COOLDOWN_S)


def _broker_alert(monitor, marker: Path, subject: str, message: str) -> bool:
    """LINE + email, at most once per cooldown for the condition `marker`
    stands for. Never raises: the caller's next step (exit, or start) must
    happen whether or not the alert got out.

    Returns False only when an alert was delivered and could not be recorded:
    the next start would send it again. A caller that is about to exit into a
    restart loop should then slow that loop (_pause_if_unrecorded).
    """
    import time

    now = time.time()
    if not _broker_alert_due(marker, now):
        return True
    try:
        sent = monitor._notify(subject, message, force_email=True)
    except Exception as e:
        sent = False
        console.print(f"[red]Alert failed: {e}[/red]")
    if not sent:
        # Only a delivered alert starts the cooldown; an undelivered one is
        # retried on the next start.
        return True
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"alerted_at": now, "subject": subject}))
    except OSError as e:
        console.print(
            f"[red]Could not write {marker}: {e} — the alert will repeat on "
            "every restart[/red]"
        )
        return False
    return True


def _pause_if_unrecorded(recorded: bool) -> None:
    """Before exiting into the restart loop: if the alert just sent could not
    be recorded, wait, so that the loop repeats it every
    BROKER_ALERT_UNRECORDED_PAUSE_S and not every minute."""
    import time

    if recorded:
        return
    minutes = BROKER_ALERT_UNRECORDED_PAUSE_S // 60
    console.print(
        f"[bold red]The alert could not be recorded, so the next start will "
        f"send it again. Waiting {minutes} min before exiting to keep the "
        f"restart loop from repeating it every minute. After fixing the "
        f"cause, restart the monitor by hand instead of waiting.[/bold red]"
    )
    time.sleep(BROKER_ALERT_UNRECORDED_PAUSE_S)


def _clear_marker(marker: Path) -> None:
    """The condition is over: the next occurrence alerts immediately."""
    try:
        marker.unlink()
    except OSError:
        pass


def _init_live_broker(broker_cfg: dict, monitor, marker_dir: Path):
    """Build the broker adapter for `monitor`, or stop the process.

    Called only when broker.enabled is true. If the adapter cannot be built
    (ibind missing after an image rebuild, unknown broker.type, ...) the
    monitor must not start: with no broker object PaperTrader runs as a pure
    simulator, and pointed at the live ledger it would book BUYs and SELLs
    that never reach the broker (issue #40). So alert and exit non-zero, before
    the ledger is opened.
    """
    marker_dir = Path(marker_dir)
    init_marker = marker_dir / BROKER_INIT_MARKER
    readonly_marker = marker_dir / BROKER_READONLY_MARKER
    readonly = bool(broker_cfg.get("readonly", False))
    name = monitor.market_name
    try:
        broker = _build_live_broker(
            broker_cfg,
            client_id=broker_cfg.get("client_id", 1),
            readonly=readonly,
        )
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"
        console.print(f"[bold red]Failed to init broker: {reason}[/bold red]")
        console.print(
            "[bold red]broker.enabled is true — refusing to start without a "
            "broker. Ledger not touched; open positions are NOT being managed. "
            f"Exiting with status {BROKER_INIT_EXIT_CODE}.[/bold red]"
        )
        recorded = _broker_alert(
            monitor, init_marker,
            f"[kabu-trader {name}] Monitor NOT started: broker init failed",
            f"🚨 Monitor NOT started [{name}]\n"
            f"\n"
            f"broker.enabled is true but the broker adapter could not be "
            f"built.\n"
            f"Reason: {reason}\n"
            f"\n"
            f"The monitor exited without touching the ledger. Open positions "
            f"are NOT being managed (no stop-loss, no exits) until this is "
            f"fixed.\n"
            f"Next reminder in {BROKER_ALERT_COOLDOWN_S // 3600}h if it is "
            f"still failing.",
        )
        _pause_if_unrecorded(recorded)
        sys.exit(BROKER_INIT_EXIT_CODE)

    _clear_marker(init_marker)

    mode = "PAPER" if broker_cfg.get("paper", True) else "LIVE"
    btype = broker_cfg.get("type", "ibkr").lower()
    dest = (
        "Web API (OAuth)" if btype in _WEBAPI_TYPES
        else f"{broker_cfg.get('host','127.0.0.1')}:{broker_cfg.get('port',4002)}"
    )
    if readonly:
        console.print(
            f"[bold red]IBKR live broker ENABLED ({mode}) via {dest} — "
            f"READ-ONLY: no orders will be sent[/bold red]"
        )
        # Said once here instead of once per skipped order (PaperTrader skips
        # them with a log line): a stop that is due is retried every tick.
        _broker_alert(
            monitor, readonly_marker,
            f"[kabu-trader {name}] Monitor started READ-ONLY: no orders",
            f"⚠️ Monitor started READ-ONLY [{name}]\n"
            f"\n"
            f"broker.readonly is true: no BUY, SELL or cancel is sent to the "
            f"broker and nothing is booked. Open positions are NOT protected "
            f"(no stop-loss, no exits) while this is set.\n"
            f"\n"
            f"To trade, set broker.readonly to false and restart.",
        )
    else:
        _clear_marker(readonly_marker)
        console.print(
            f"[bold red]IBKR live broker ENABLED ({mode}) via {dest} — "
            f"orders will be submitted[/bold red]"
        )
    return broker


def _open_ledger(backtest_cfg: dict, monitor, state_dir, live_broker,
                 marker_dir: Path):
    """Open the ledger for `monitor`, or stop the process.

    PaperTrader raises LedgerError when state.json and its previous copy are
    both unusable, rather than start empty over an existing ledger. Left to
    itself that is a traceback and, under a restart policy, a restart about
    once a minute: nothing manages the open positions and nobody is told.
    So alert (rate-limited like the broker start-up alerts) and exit non-zero.
    """
    from .market_calendar import is_trading_day
    from .paper_trader import LedgerError, PaperTrader

    marker = Path(marker_dir) / LEDGER_MARKER
    name = monitor.market_name
    try:
        trader = PaperTrader(
            backtest_cfg, state_dir=state_dir, live_broker=live_broker,
            notify=(monitor._notify if live_broker is not None else None),
            order_gate=(monitor._order_block_reason if live_broker is not None else None),
            # Paper ledgers too: a split looks the same to them.
            corp_action_lookup=getattr(monitor, "fresh_corporate_actions", None),
            # The exchange's calendar, for what holds until the next session.
            trading_day=((lambda day: is_trading_day(name, day))
                         if live_broker is not None else None),
        )
    except LedgerError as e:
        console.print(f"[bold red]Ledger unusable: {e}[/bold red]")
        console.print(
            "[bold red]Refusing to start without a ledger. The ledger files "
            "were not touched; open positions are NOT being managed. "
            f"Exiting with status {LEDGER_EXIT_CODE}.[/bold red]"
        )
        recorded = _broker_alert(
            monitor, marker,
            f"[kabu-trader {name}] Monitor NOT started: ledger unusable",
            f"🚨 Monitor NOT started [{name}]\n"
            f"\n"
            f"The ledger could not be loaded.\n"
            f"Reason: {e}\n"
            f"\n"
            f"The monitor exited without touching the ledger files. Open "
            f"positions are NOT being managed (no stop-loss, no exits) until "
            f"a usable state.json is in place; the next restart picks it up.\n"
            f"Next reminder in {BROKER_ALERT_COOLDOWN_S // 3600}h if it is "
            f"still failing.",
        )
        _pause_if_unrecorded(recorded)
        sys.exit(LEDGER_EXIT_CODE)
    _clear_marker(marker)
    return trader


# Exit status of `reconcile`: 1 = ledger and broker differ, 2 = the
# comparison could not be made (ledger or broker unreadable).
RECONCILE_DRIFT_EXIT_CODE = 1
RECONCILE_FAILED_EXIT_CODE = 2


def _reconcile_alert(config: dict, market: dict, subject: str, message: str) -> bool:
    """LINE and email, both: a ledger that disagrees with a real-money
    account must not depend on LINE's monthly quota (it used to go to LINE
    only). True if either channel took it. Never raises."""
    from .notifier import LineNotifier
    from .email_notifier import EmailNotifier

    sent = False
    try:
        sent = LineNotifier(
            config.get("line", {}),
            currency_symbol=market["currency_symbol"],
            market_name=market["market_name"],
        ).send(message)
    except Exception as e:  # noqa: BLE001
        console.print(f"[red]LINE alert failed: {type(e).__name__}[/red]")
    try:
        sent = EmailNotifier(config.get("email", {})).send(subject, message) or sent
    except Exception as e:  # noqa: BLE001
        console.print(f"[red]Email alert failed: {type(e).__name__}[/red]")
    return sent


def _reconcile_cash(trader, broker, tolerance):
    """Compare ledger cash with the broker's. Returns (line to print, alert
    line or None). Never raises: the positions result must still come out.

    Printed always, alerted only when broker.reconcile_cash_tolerance is set
    and exceeded. The two are not expected to match to the yen: the ledger
    credits a dividend at its ex-date and the broker pays it weeks later, and
    an order still working is in neither figure the same way. So there is no
    default threshold; pick one after watching the printed difference.
    """
    try:
        value = broker.get_account_summary().get("TotalCashValue")
        if value is None:
            raise ValueError("no TotalCashValue in the account summary")
        broker_cash = float(value)
    except Exception as e:  # noqa: BLE001
        return f"Cash: not compared ({type(e).__name__}: {e})", None
    diff = trader.cash - broker_cash
    # The difference only, not the two balances: this output goes to the
    # cron log, which is a plain file on the server.
    line = f"Cash: ledger minus broker = {diff:+,.0f}"
    if tolerance is None:
        return line + "; no tolerance set, not alerting", None
    try:
        limit = abs(float(tolerance))
    except (TypeError, ValueError):
        return line + f"; broker.reconcile_cash_tolerance {tolerance!r} is not a number", None
    if abs(diff) <= limit:
        return line + f"; within the tolerance of {limit:,.0f}", None
    return (line + f"; OVER the tolerance of {limit:,.0f}",
            f"  cash: ledger minus broker = {diff:+,.0f} (tolerance {limit:,.0f})")


def _shares_by_ticker(rows) -> dict:
    out: dict = {}
    for p in rows or []:
        out[p["ticker"]] = out.get(p["ticker"], 0) + int(p["shares"])
    return {t: n for t, n in out.items() if n}


def _reconcile_broker_shares(broker, local: dict):
    """The broker's share counts to compare the ledger with, and a line for
    the output about the positions reads when there is something to say
    (else None).

    The default positions read is cached at IBKR: it can be stale or empty
    right after a fill and on a session's first call, and every reconcile
    run opens a new session. A difference that exists only in that read is
    not drift. So when it disagrees with the ledger:

    1. The uncached listing is read as well and each ticker gets the larger
       of the two counts. That is the rule the SELL path uses
       (PaperTrader._broker_shares): the uncached reply can be short or
       unparseable, and must not shrink what the cached read showed.
    2. A ledger position that still differs is asked for by itself
       (get_position_shares, matched on the contract id), again as the SELL
       path does. The listing names its rows from a text field; this read
       does not depend on that.
    3. A row of the uncached listing under a ticker that neither the ledger
       nor the cached read knows counts only if that listing holds more
       shares than the other tickers account for. Otherwise it is a
       position already counted, under a name that was not recognised.

    A read that fails leaves the others standing.
    """
    cached = _shares_by_ticker(broker.get_positions())
    if cached == local:
        return cached, None
    notes = []
    try:
        listed = _shares_by_ticker(broker.get_positions(fresh=True))
    except Exception as e:  # noqa: BLE001
        listed = {}
        notes.append(f"the uncached read failed ({type(e).__name__}: {e})")
    merged = {t: max(cached.get(t, 0), listed.get(t, 0), key=abs)
              for t in set(cached) | set(listed)}
    fresh = dict(listed)        # per ticker, the larger of the uncached reads

    read_one = getattr(broker, "get_position_shares", None)
    if callable(read_one):
        for t in sorted(local):
            if merged.get(t, 0) == local[t]:
                continue
            try:
                n = int(read_one(t))
            except Exception as e:  # noqa: BLE001
                notes.append(f"the uncached read of {t} failed ({type(e).__name__}: {e})")
                continue
            if abs(n) > abs(merged.get(t, 0)):
                merged[t] = n
                fresh[t] = n

    unknown = sorted(t for t in listed if t not in local and t not in cached)
    if unknown:
        accounted = sum(abs(n) for t, n in merged.items() if t not in unknown)
        if sum(abs(n) for n in listed.values()) <= accounted:
            for t in unknown:
                del merged[t]
            notes.append(
                "not counted from the uncached listing: "
                + ", ".join(f"{t} ({listed[t]})" for t in unknown)
                + ", it holds no more shares than the other tickers account for")

    differ = sorted(t for t in merged if cached.get(t, 0) != fresh.get(t, 0))
    if differ:
        notes.insert(0, "cached / uncached read differ for "
                     + ", ".join(f"{t} ({cached.get(t, 0)} / {fresh.get(t, 0)})" for t in differ)
                     + "; the larger count is used")
    return merged, ("Positions: " + "; ".join(notes)) if notes else None


def cmd_reconcile(args):
    """Diff local PaperTrader positions (and cash) against the live broker."""
    from .paper_trader import PaperTrader

    config = load_config(args.config)
    market = get_market_settings(config)
    broker_cfg = config.get("broker", {})
    if not broker_cfg.get("enabled"):
        console.print("[yellow]broker not enabled in config — nothing to reconcile[/yellow]")
        return
    name = market["market_name"]

    # A reconcile that cannot run is a check that is not happening: it used
    # to end in a traceback that only the cron log saw.
    try:
        state_dir = Path(market["state_dir"]) if market["state_dir"] else None
        trader = PaperTrader(config["backtest"], state_dir=state_dir)
        local = {t: p.shares for t, p in trader.positions.items()}
        # Orders the ledger still tracks: a difference on such a ticker is
        # most likely a fill the monitor has not booked yet. Still reported
        # (an order tracked for days must not hide drift), but said.
        working = {t: o.get("side") for t, o in trader.pending_orders.items()}

        broker = _build_live_broker(
            broker_cfg,
            client_id=broker_cfg.get("reconcile_client_id", 98),
            readonly=True,
        )
        try:
            broker.connect()
            broker_map, read_note = _reconcile_broker_shares(broker, local)
            cash_line, cash_alert = _reconcile_cash(
                trader, broker, broker_cfg.get("reconcile_cash_tolerance"))
        finally:
            broker.disconnect()
    except Exception as e:  # noqa: BLE001
        reason = f"{type(e).__name__}: {e}"
        console.print(f"[bold red]Reconcile could not run: {reason}[/bold red]", markup=False)
        _reconcile_alert(
            config, market,
            f"[kabu-trader {name}] Reconcile could NOT run",
            f"⚠️ Reconcile could NOT run [{name}]\n"
            f"\n"
            f"Ledger and broker were not compared.\n"
            f"Reason: {reason}",
        )
        sys.exit(RECONCILE_FAILED_EXIT_CODE)

    both = set(local) & set(broker_map)
    matched = {t for t in both if local[t] == broker_map[t]}
    mismatched = {t: (local[t], broker_map[t]) for t in both if local[t] != broker_map[t]}
    local_only = set(local) - set(broker_map)
    broker_only = set(broker_map) - set(local)

    name_of = _name_lookup(config)
    table = Table(title=f"Reconcile [{name}]")
    table.add_column("Ticker")
    table.add_column("Name")
    table.add_column("Local shares", justify="right")
    table.add_column("Broker shares", justify="right")
    table.add_column("Status")
    for t in sorted(matched):
        table.add_row(t, name_of(t), str(local[t]), str(broker_map[t]), "[green]match[/green]")
    for t in sorted(mismatched):
        ls, bs = mismatched[t]
        table.add_row(t, name_of(t), str(ls), str(bs), "[red]MISMATCH[/red]")
    for t in sorted(local_only):
        table.add_row(t, name_of(t), str(local[t]), "—", "[red]LOCAL ONLY[/red]")
    for t in sorted(broker_only):
        table.add_row(t, name_of(t), "—", str(broker_map[t]), "[red]BROKER ONLY[/red]")
    console.print(table)
    if read_note:
        console.print(read_note, markup=False)
    console.print(cash_line, markup=False)

    # A position only the ledger holds is drift too. It was reported without
    # an alert ("likely pre-broker"), but a live SELL for it is refused (the
    # broker has nothing to sell), so its stop cannot execute.
    if mismatched or broker_only or local_only or cash_alert:
        lines = [f"⚠️ Reconcile drift [{name}]"]
        def label(t):
            return f"{t} {name_of(t)}".strip()

        def hint(t):
            side = working.get(t)
            return (f" [a {side} order for it is still tracked: a fill may "
                    f"not be booked yet]") if side else ""

        for t, (ls, bs) in sorted(mismatched.items()):
            lines.append(f"  {label(t)}: local={ls}, broker={bs}{hint(t)}")
        for t in sorted(local_only):
            lines.append(f"  {label(t)}: local={local[t]} (not at the broker){hint(t)}")
        for t in sorted(broker_only):
            lines.append(f"  {label(t)}: broker={broker_map[t]} (not in local){hint(t)}")
        if cash_alert:
            lines.append(cash_alert)
        # What the reader needs to judge a "not at the broker": whether the
        # positions reads themselves are in doubt.
        if read_note:
            lines.append(f"  {read_note}")
        if local_only and not broker_map:
            lines.append("  The broker reported no positions at all. If the account "
                         "does hold shares, it is the read that is wrong, not the ledger.")
        sent = _reconcile_alert(
            config, market, f"[kabu-trader {name}] Reconcile drift", "\n".join(lines))
        console.print(
            "[red]Drift detected — alert sent (LINE and email).[/red]" if sent
            else "[bold red]Drift detected — and NO alert could be sent.[/bold red]"
        )
        sys.exit(RECONCILE_DRIFT_EXIT_CODE)


def _market_snapshot(config, market, fetcher):
    """Broad-market trend snapshot as the bot sees it.

    Returns a dict with the benchmark / US index / VIX levels and the SAME
    risk-off verdict the monitor acts on (computed via the strategy's
    evaluate_regime, not re-derived here, so the display can never disagree with
    trading behaviour). Returns None if nothing could be fetched — callers must
    treat None as "unavailable" and never let it break the report. Per-input
    fail-open: a missing feed just drops that line and its regime gate.
    """
    try:
        params = config.get("strategy", {}).get("params", {})
        strat = SwingCompositeStrategy(params, market["benchmark_name"])
        ma_period = int(params.get("regime_ma_period", 25) or 25)

        def _hist(ticker, days):
            try:
                df = fetcher.fetch_historical(ticker, days=days)
                if df is None or df.empty or "Close" not in df:
                    return None
                s = df["Close"].dropna()
                return df if len(s) else None
            except Exception:
                return None

        bench_df = _hist(market["benchmark_ticker"], ma_period + 20)
        us_df = _hist(params.get("regime_us_ticker", "^GSPC"), 10)
        vix_df = _hist(params.get("regime_vix_ticker", "^VIX"), 10)

        # Yields (JGB 2y/10y from MOF, US 10y). Display-only here; the
        # strategy's `rates` scorer reads the same tracker in the monitor.
        rates = {}
        try:
            from .rates import RatesTracker
            state_dir = market.get("state_dir")
            cache = Path(state_dir) / "jgb_history.csv" if state_dir else None
            tracker = RatesTracker(
                fetcher=fetcher,
                us_ticker=params.get("rates_us_ticker", "^TNX"),
                cache_path=cache,
            )
            rates = tracker.refresh()
        except Exception:
            rates = {}

        if bench_df is None and us_df is None and vix_df is None and not rates:
            return None

        # Exactly the bot's regime verdict for this data.
        strat.evaluate_regime(bench_df, us_df, vix_df)

        def _metrics(df, want_ma=False):
            if df is None:
                return None
            c = df["Close"].dropna()
            last = float(c.iloc[-1])
            prev = float(c.iloc[-2]) if len(c) >= 2 else last
            chg = (last / prev - 1) * 100 if prev else 0.0
            ma_pct = None
            if want_ma and len(c) >= ma_period:
                ma = c.rolling(ma_period).mean().iloc[-1]
                if ma == ma:  # not NaN
                    ma_pct = (last / float(ma) - 1) * 100
            return {"level": last, "chg": chg, "ma_pct": ma_pct}

        return {
            "benchmark_name": market["benchmark_name"],
            "ma_period": ma_period,
            "benchmark": _metrics(bench_df, want_ma=True),
            "us": _metrics(us_df),
            "vix": _metrics(vix_df),
            "rates": rates,
            "rates_text": RatesTracker.describe(rates) if rates else "",
            "risk_off": strat.regime_risk_off,
            "reason": strat.regime_reason,
            "regime_enabled": bool(params.get("regime_filter_enabled", False)),
        }
    except Exception as exc:
        print(f"Market snapshot unavailable: {type(exc).__name__}: {exc}")
        return None


def _benchmark_buy_hold(fetcher, benchmark_ticker: str, start_date: str,
                        end_date: str = None):
    """Buy-and-hold % return of the benchmark between two dates.

    From the first bar on-or-after start_date to the last bar on-or-before
    end_date (or the latest bar when end_date is None). Returns a float
    percentage, or None if it cannot be computed (missing start, fetch failure,
    no bars in range) — callers must treat None as "comparison unavailable" and
    never let it break the report. This is a like-for-like elapsed-period
    comparison: what simply holding the index over the same span would return.
    """
    if not start_date:
        return None
    try:
        from datetime import datetime as _dt

        start = _dt.strptime(start_date[:10], "%Y-%m-%d")
        end = _dt.strptime(end_date[:10], "%Y-%m-%d") if end_date else None
        # fetch_historical(days=N) is anchored to TODAY (the most recent N days),
        # so the window must always span start..now to include the start bar —
        # even when end is in the past, we still fetch up to now and slice down
        # to end below. Sizing to start..end would miss the start when end is old.
        span_days = (_dt.now() - start).days + 10
        hist = fetcher.fetch_historical(benchmark_ticker, days=span_days)
        if hist is None or hist.empty or "Close" not in hist:
            return None
        close = hist["Close"].dropna()
        idx = close.index.tz_localize(None)
        after = close[idx >= start]
        before = close[idx <= end] if end is not None else close
        if after.empty or before.empty:
            return None
        return (before.iloc[-1] / after.iloc[0] - 1) * 100
    except Exception as exc:  # never break the report over a benchmark fetch
        print(f"Benchmark comparison unavailable: {type(exc).__name__}: {exc}")
        return None


def _reset_ledger(config, trader, *, confirmed):
    """`report --reset`: erase a paper ledger, deliberately and recoverably.

    The command used to overwrite whatever ledger the config pointed at the
    moment it ran. Now it refuses a broker-backed ledger unless the config
    says broker.paper true, needs --yes, and keeps a copy of what it erases.
    """
    broker_cfg = config.get("broker", {})
    if broker_cfg.get("enabled", False) and broker_cfg.get("paper") is not True:
        # An emptied ledger leaves the account's real positions without
        # stops and shows the account as all cash. broker.paper must say
        # true in so many words: elsewhere a missing key reads as paper, and
        # this is not the place to guess.
        console.print(
            f"[bold red]Not reset: broker.enabled is true and broker.paper is "
            f"not true, so this config may trade a live account, and "
            f"{trader.state_dir} is the only record of its positions.[/bold red]\n"
            f"To start over on purpose, stop the monitor and move the ledger "
            f"files away by hand."
        )
        sys.exit(1)
    if not confirmed:
        console.print(
            f"[yellow]Not reset.[/yellow] This erases the ledger in "
            f"{trader.state_dir} ({len(trader.positions)} open position(s), "
            f"{len(trader.trade_log)} trade-log row(s)). "
            f"Run it again with --reset --yes to confirm."
        )
        sys.exit(1)
    copies = trader.backup_ledger("before-reset")
    trader.reset()
    console.print("[bold]Paper trading state reset.[/bold]")
    for copy in copies:
        console.print(f"Previous ledger kept as {copy}")


def cmd_report(args):
    """Show paper trading report."""
    from .paper_trader import PaperTrader

    config = load_config(args.config)
    market = get_market_settings(config)
    names = config.get("watchlist_names", {})
    state_dir = Path(market["state_dir"]) if market["state_dir"] else None
    trader = PaperTrader(config["backtest"], state_dir=state_dir)
    sym = market["currency_symbol"]

    if args.reset:
        _reset_ledger(config, trader, confirmed=args.yes)
        return

    # Fetch current prices for open positions
    fetcher = DataFetcher(benchmark_ticker=market["benchmark_ticker"])
    price_dict = {}
    if trader.positions:
        tickers = list(trader.positions.keys())
        for p in fetcher.fetch_current_prices(tickers):
            price_dict[p["ticker"]] = p["price"]

    summary = trader.get_summary(price_dict)

    # Header. Use the config's broker section to label the report as Live or
    # Paper — the cli command can be pointed at either kind of state file.
    broker_cfg = config.get("broker", {})
    is_live = broker_cfg.get("enabled", False) and not broker_cfg.get("paper", True)
    mode_label = "Live" if is_live else "Paper"
    ret = summary["total_return_pct"]
    ret_color = "green" if ret > 0 else "red"

    # Benchmark: what buying and holding the index since inception would have
    # returned over the same span. daily_snapshots[0] is stamped when the
    # strategy first ran, so its date is the inception marker.
    inception = trader.daily_snapshots[0]["date"] if trader.daily_snapshots else ""
    bench = _benchmark_buy_hold(fetcher, market["benchmark_ticker"], inception)
    bench_line = ""
    if bench is not None:
        diff = ret - bench
        bcolor = "green" if diff >= 0 else "red"
        bench_line = (
            f"\nvs {market['benchmark_name']} buy & hold: {bench:+.2f}%  "
            f"[{bcolor}](strategy {diff:+.2f} pt)[/{bcolor}]"
        )

    console.print(Panel(
        f"Initial: {sym}{summary['initial_capital']:,.2f}\n"
        f"Current: {sym}{summary['total_value']:,.2f} [{ret_color}]({ret:+.2f}%)[/{ret_color}]\n"
        f"Cash: {sym}{summary['cash']:,.2f}\n"
        f"Days running: {summary['days_running']}\n"
        f"Closed trades: {summary['total_closed_trades']} "
        f"(W: {summary['winning_trades']} / L: {summary['losing_trades']} | "
        f"Win rate: {summary['win_rate']:.0f}%)\n"
        f"Total realized P&L: {sym}{summary['total_pnl']:+,.2f}"
        f"{bench_line}",
        title=f"{mode_label} Trading Report [{market['market_name']}]",
        border_style="bold red" if is_live else "bold cyan",
    ))

    # Market snapshot: overall trend the bot sees, plus its risk-off verdict.
    snap = _market_snapshot(config, market, fetcher)
    if snap is not None:
        rows = []

        def _mv(label, m, is_vix=False):
            if not m:
                return
            c = "green" if m["chg"] >= 0 else "red"
            lvl = f"{m['level']:.1f}" if is_vix else f"{m['level']:,.0f}"
            extra = ""
            if m.get("ma_pct") is not None:
                mc = "green" if m["ma_pct"] >= 0 else "red"
                extra = f"  vs {snap['ma_period']}dMA [{mc}]{m['ma_pct']:+.1f}%[/{mc}]"
            rows.append(f"{label}: {lvl} [{c}]({m['chg']:+.1f}%)[/{c}]{extra}")

        _mv(snap["benchmark_name"], snap["benchmark"])
        _mv("S&P 500", snap["us"])
        _mv("VIX", snap["vix"], is_vix=True)
        if snap.get("rates_text"):
            rows.append(f"Rates: {snap['rates_text']}")
        if snap["regime_enabled"]:
            if snap["risk_off"]:
                rows.append(f"Regime: [red]RISK-OFF[/red] — new buys suppressed "
                            f"({snap['reason']})")
            else:
                rows.append("Regime: [green]RISK-ON[/green] — new buys allowed")
        if rows:
            console.print(Panel(
                "\n".join(rows),
                title="Market",
                border_style="dim",
            ))

    # Open positions
    if trader.positions:
        pos_table = Table(title="Open Positions", show_header=True, header_style="bold cyan")
        pos_table.add_column("Ticker", style="bold")
        pos_table.add_column("Name", style="dim")
        pos_table.add_column("Shares", justify="right")
        pos_table.add_column("Entry", justify="right")
        pos_table.add_column("Current", justify="right")
        pos_table.add_column("P&L", justify="right")
        pos_table.add_column("P&L %", justify="right")
        pos_table.add_column("Held Since")

        for ticker, pos in trader.positions.items():
            price = price_dict.get(ticker, pos.entry_price)
            pnl = pos.pnl(price)
            pnl_pct = pos.pnl_pct(price)
            color = "green" if pnl > 0 else "red"

            pos_table.add_row(
                ticker, pos.name, str(pos.shares),
                f"{sym}{pos.entry_price:,.2f}", f"{sym}{price:,.2f}",
                f"[{color}]{sym}{pnl:+,.2f}[/{color}]",
                f"[{color}]{pnl_pct:+.1f}%[/{color}]",
                pos.entry_date[:10],
            )

        console.print()
        console.print(pos_table)

    # Trade log
    if trader.trade_log:
        log_table = Table(title="Trade Log", show_header=True, header_style="bold cyan")
        log_table.add_column("Date", style="dim")
        log_table.add_column("Action", justify="center")
        log_table.add_column("Ticker", style="bold")
        log_table.add_column("Name")
        log_table.add_column("Price", justify="right")
        log_table.add_column("Shares", justify="right")
        log_table.add_column("P&L", justify="right")
        log_table.add_column("Reason")

        for trade in trader.trade_log[-20:]:  # Last 20 trades
            action = trade["action"]
            action_str = f"[green]{action}[/green]" if action == "BUY" else f"[red]{action}[/red]"
            pnl_str = ""
            reason = ""

            if action == "SELL":
                pnl = trade.get("pnl", 0)
                pnl_pct = trade.get("pnl_pct", 0)
                color = "green" if pnl > 0 else "red"
                pnl_str = f"[{color}]{sym}{pnl:+,.2f} ({pnl_pct:+.1f}%)[/{color}]"
                reason = trade.get("reason", "")
            else:
                reason = f"score: {trade.get('score', '')}"

            log_table.add_row(
                trade["timestamp"][:16], action_str,
                trade["ticker"], trade["name"],
                f"{sym}{trade['price']:,.2f}", str(trade["shares"]),
                pnl_str, reason,
            )

        console.print()
        console.print(log_table)

    # Daily equity curve
    if trader.daily_snapshots:
        console.print("\n[bold]Daily Equity:[/bold]")
        for snap in trader.daily_snapshots[-14:]:  # Last 2 weeks
            ret_val = snap["return_pct"]
            bar_len = int(abs(ret_val) * 5)
            if ret_val > 0:
                bar = f"[green]{'█' * bar_len} {ret_val:+.2f}%[/green]"
            elif ret_val < 0:
                bar = f"[red]{'█' * bar_len} {ret_val:+.2f}%[/red]"
            else:
                bar = f"{ret_val:+.2f}%"
            console.print(f"  {snap['date'][:10]} {sym}{snap['total']:>12,.2f} {bar}")


def cmd_sentiment(args):
    """Analyze news sentiment for stocks using Claude."""
    config = load_config(args.config)
    tickers = args.tickers or config["watchlist"]
    names = config.get("watchlist_names", {})
    sentiment_config = config.get("llm_sentiment", {})

    llm = LLMSentimentAnalyzer(sentiment_config)
    if not llm.enabled:
        console.print("[red]LLM sentiment not configured. Add 'llm_sentiment' section to config "
                      "with 'enabled: true' and your API key.[/red]")
        return

    console.print(Panel(
        f"Analyzing news sentiment for {len(tickers)} stocks via GPT",
        title="News Sentiment",
        border_style="bold magenta",
    ))

    results = llm.analyze_multiple(tickers, names)

    table = Table(title="News Sentiment Analysis", show_header=True, header_style="bold cyan")
    table.add_column("Ticker", style="bold")
    table.add_column("Name", style="dim")
    table.add_column("Score", justify="center")
    table.add_column("Conf", justify="right")
    table.add_column("Reasoning")
    table.add_column("Key Factors")

    for ticker in tickers:
        result = results.get(ticker)
        if not result:
            continue

        name = names.get(ticker, "")
        score = result.get("score", 0)

        if score >= 2:
            score_str = f"[bold green]{score:+d}[/bold green]"
        elif score <= -2:
            score_str = f"[bold red]{score:+d}[/bold red]"
        elif score != 0:
            score_str = f"[yellow]{score:+d}[/yellow]"
        else:
            score_str = f"[dim]{score:+d}[/dim]"

        confidence = result.get("confidence", 0)
        reasoning = result.get("reasoning", "")[:60]
        factors = ", ".join(result.get("key_factors", [])[:2])

        table.add_row(
            ticker, name, score_str,
            f"{confidence:.0%}", reasoning, factors,
        )

    console.print()
    console.print(table)


def cmd_train(args):
    """Train ML model on historical data."""
    from .ml_model import train_final_model, walk_forward_evaluate, MLPredictor

    config = load_config(args.config)
    market = get_market_settings(config)
    tickers = args.tickers or config["watchlist"]
    days = args.days or 730
    ml_config = config.get("ml", {})
    model_name = ml_config.get("model_name", "default")

    console.print(Panel(
        f"Training ML model '{model_name}' on {len(tickers)} [{market['market_name']}] stocks over {days} days",
        title="ML Training",
        border_style="bold magenta",
    ))

    fetcher = DataFetcher(benchmark_ticker=market["benchmark_ticker"])
    params = config["strategy"]["params"]

    console.print("[bold]Fetching historical data...[/bold]")
    benchmark_df = fetcher.fetch_benchmark(days=days)
    data = fetcher.fetch_multiple(tickers, days=days)

    if not data:
        console.print("[red]No data fetched.[/red]")
        return

    console.print(f"[bold]Fetched {len(data)} stocks[/bold]")

    # Walk-forward evaluation first
    console.print("\n[bold]Running walk-forward evaluation (5 folds)...[/bold]")
    eval_result = walk_forward_evaluate(
        data, params, benchmark_df,
        n_splits=5,
        forward_days=ml_config.get("forward_days", 5),
        threshold=ml_config.get("threshold", 0.03),
        ml_params=ml_config.get("model_params"),
    )

    if "error" in eval_result:
        console.print(f"[red]{eval_result['error']}[/red]")
        return

    # Display evaluation results
    eval_table = Table(title="Walk-Forward Evaluation", show_header=True, header_style="bold cyan")
    eval_table.add_column("Fold", justify="center")
    eval_table.add_column("Train", justify="right")
    eval_table.add_column("Test", justify="right")
    eval_table.add_column("Accuracy", justify="right")
    eval_table.add_column("Precision", justify="right")
    eval_table.add_column("Recall", justify="right")
    eval_table.add_column("F1", justify="right")
    eval_table.add_column("AUC-ROC", justify="right")

    for fold in eval_result["folds"]:
        eval_table.add_row(
            str(fold["fold"]),
            str(fold["train_size"]),
            str(fold["test_size"]),
            f"{fold['accuracy']:.3f}",
            f"{fold['precision']:.3f}",
            f"{fold['recall']:.3f}",
            f"{fold['f1']:.3f}",
            f"{fold['auc_roc']:.3f}",
        )

    avg = eval_result["average"]
    eval_table.add_row(
        "[bold]AVG[/bold]", "", "",
        f"[bold]{avg['accuracy']:.3f}[/bold]",
        f"[bold]{avg['precision']:.3f}[/bold]",
        f"[bold]{avg['recall']:.3f}[/bold]",
        f"[bold]{avg['f1']:.3f}[/bold]",
        f"[bold]{avg['auc_roc']:.3f}[/bold]",
    )

    console.print()
    console.print(eval_table)
    console.print(f"\n[dim]Total samples: {eval_result['total_samples']} | "
                  f"Positive rate: {eval_result['positive_rate']}[/dim]")

    # Train final model on all data
    console.print("\n[bold]Training final model on all data...[/bold]")
    model, metrics = train_final_model(
        data, params, benchmark_df,
        forward_days=ml_config.get("forward_days", 5),
        threshold=ml_config.get("threshold", 0.03),
        ml_params=ml_config.get("model_params"),
        save_name=model_name,
    )

    console.print(f"[green]Model saved to models/{model_name}.pkl[/green]")
    console.print(f"Training accuracy: {metrics['accuracy']:.3f} | "
                  f"AUC-ROC: {metrics['auc_roc']:.3f}")

    # Feature importance
    console.print("\n[bold]Top 15 Most Important Features:[/bold]")
    imp_table = Table(show_header=True, header_style="dim")
    imp_table.add_column("Feature")
    imp_table.add_column("Importance", justify="right")

    for name, importance in model.get_feature_importance(15):
        bar = "█" * int(importance * 200)
        imp_table.add_row(name, f"{importance:.4f} {bar}")

    console.print(imp_table)


def cmd_scan(args):
    """Scan watchlist for current trading signals."""
    config = load_config(args.config)
    market = get_market_settings(config)
    tickers = args.tickers or config["watchlist"]
    names = config.get("watchlist_names", {})
    model_name = config.get("ml", {}).get("model_name", "default")
    sym = market["currency_symbol"]

    console.print(Panel(
        f"Scanning {len(tickers)} [{market['market_name']}] stocks for signals",
        title="Signal Scanner",
        border_style="bold blue",
    ))

    fetcher = DataFetcher(benchmark_ticker=market["benchmark_ticker"])
    strategy = SwingCompositeStrategy(config["strategy"]["params"], market["benchmark_name"])

    # Load ML model if available
    from .ml_model import MLPredictor
    ml = MLPredictor()
    if ml.load(model_name):
        strategy.set_ml_model(ml)
        console.print(f"[bold green]ML model '{model_name}' loaded[/bold green]")

    # Load LLM sentiment if configured
    sentiment_config = config.get("llm_sentiment", {})
    llm = LLMSentimentAnalyzer(sentiment_config)
    if llm.enabled:
        console.print("[bold]Analyzing news sentiment via GPT...[/bold]")
        sentiment_data = llm.analyze_multiple(tickers, names)
        strategy.set_sentiment_data(sentiment_data)
        console.print(f"[bold green]Sentiment analyzed for {len(sentiment_data)} stocks[/bold green]")

    # Rate inputs for the `rates` sector-tilt scorer (silent unless weighted).
    try:
        from .rates import RatesTracker
        rates_cache = Path(market["state_dir"]) / "jgb_history.csv" if market.get("state_dir") else None
        rates_data = RatesTracker(
            fetcher=fetcher,
            us_ticker=config["strategy"]["params"].get("rates_us_ticker", "^TNX"),
            cache_path=rates_cache,
        ).refresh()
        strategy.set_rates_data(rates_data)
        if rates_data:
            console.print(f"[bold green]Rates: {RatesTracker.describe(rates_data)}[/bold green]")
    except Exception as e:
        console.print(f"[yellow]Rates unavailable: {e}[/yellow]")

    console.print("[bold]Fetching data...[/bold]")
    benchmark_df = fetcher.fetch_benchmark(days=60)
    strategy.set_benchmark_data(benchmark_df)
    data = fetcher.fetch_multiple(tickers, days=60)

    table = Table(title="Current Signals", show_header=True, header_style="bold cyan")
    table.add_column("Ticker", style="bold")
    table.add_column("Name", style="dim")
    table.add_column("Price", justify="right")
    table.add_column("Signal", justify="center")
    table.add_column("Score", justify="right")
    table.add_column("Reasons")

    for ticker, df in data.items():
        if len(df) < 30:
            continue
        signal = strategy.get_latest_signal(df, ticker)
        name = names.get(ticker, "")

        sig_name = signal.signal.name
        if "BUY" in sig_name:
            sig_str = f"[bold green]{sig_name}[/bold green]"
        elif "SELL" in sig_name:
            sig_str = f"[bold red]{sig_name}[/bold red]"
        else:
            sig_str = f"[dim]{sig_name}[/dim]"

        reasons_str = "; ".join(signal.reasons[:3]) if signal.reasons else "-"

        table.add_row(
            ticker, name, f"{sym}{signal.price:,.2f}",
            sig_str, str(signal.score), reasons_str,
        )

    console.print()
    console.print(table)


def cmd_notify(args):
    """Send arbitrary text (from --message or stdin) over LINE + email.

    Lets host-side scripts that are deliberately dependency-free — such as
    scripts/perf_report.py, which runs on the EC2 system python with no venv —
    reuse the configured notification channels instead of re-implementing them.
    """
    from .notifier import LineNotifier
    from .email_notifier import EmailNotifier

    config = load_config(args.config)
    market = get_market_settings(config)

    body = (args.message if args.message else sys.stdin.read()).strip()
    if not body:
        console.print("[yellow]Nothing to send (empty message).[/yellow]")
        return

    subject = args.subject or "notification"
    line = LineNotifier(
        config.get("line", {}),
        currency_symbol=market["currency_symbol"],
        market_name=market["market_name"],
    )
    email = EmailNotifier(config.get("email", {}))
    sent_line = line.send(f"{subject}\n\n{body}")
    # Piped input is preformatted by whatever produced it, so keep it monospace.
    sent_email = email.send(f"[kabu-trader] {subject}", body, monospace=True)
    console.print(f"Notification sent — LINE: {sent_line}, email: {sent_email}")


def _monthly_performance(trades_csv: Path, initial_capital: float) -> list:
    """Realized trading performance broken down by calendar month.

    The monthly return is measured against month-start *realized* equity —
    initial capital plus every P&L booked before that month. Unrealized swings
    on still-open positions deliberately do not move the base, so the number
    only moves when a trade is actually closed.
    """
    import csv

    monthly: dict = {}
    if trades_csv.exists():
        with open(trades_csv, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("action") != "SELL" or not row.get("pnl"):
                    continue
                bucket = monthly.setdefault(
                    row["timestamp"][:7], {"pnl": 0.0, "wins": 0, "losses": 0}
                )
                pnl = float(row["pnl"])
                bucket["pnl"] += pnl
                if pnl >= 0:
                    bucket["wins"] += 1
                else:
                    bucket["losses"] += 1

    rows = []
    equity = initial_capital
    for month in sorted(monthly):
        data = monthly[month]
        start = equity
        equity += data["pnl"]
        rows.append({
            "month": month,
            "start_equity": start,
            "pnl": data["pnl"],
            "return_pct": (data["pnl"] / start * 100) if start else 0.0,
            "end_equity": equity,
            "wins": data["wins"],
            "losses": data["losses"],
        })
    return rows


def cmd_monthly_report(args):
    """Report realized performance per month against the monthly return target."""
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from .notifier import LineNotifier
    from .email_notifier import EmailNotifier

    config = load_config(args.config)
    market = get_market_settings(config)
    sym = market["currency_symbol"]
    backtest_cfg = config.get("backtest", {})
    initial_capital = float(backtest_cfg.get("initial_capital", 1_000_000))
    target_pct = float(backtest_cfg.get("monthly_target_pct", 0.05)) * 100

    state_dir = Path(market["state_dir"]) if market["state_dir"] else Path(".")
    rows = _monthly_performance(state_dir / "trades.csv", initial_capital)
    if not rows:
        console.print("[yellow]No closed trades yet — nothing to report.[/yellow]")
        return

    broker_cfg = config.get("broker", {})
    is_live = broker_cfg.get("enabled", False) and not broker_cfg.get("paper", True)
    mode_label = "Live" if is_live else "Paper"

    # Default to the last *completed* month so a run on the 1st reports the
    # month that just ended rather than a one-day-old empty one.
    tz = ZoneInfo(config.get("monitor", {}).get("timezone", "Asia/Tokyo"))
    now = datetime.now(tz)
    prev_month = (now.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    target_month = args.month or prev_month

    table = Table(
        title=f"{mode_label} Monthly Performance [{market['market_name']}] "
              f"(target {target_pct:+.1f}%/month)",
        show_header=True,
        header_style="bold cyan",
    )
    for col, just in (("Month", "left"), ("Start equity", "right"),
                      ("Realized P&L", "right"), ("Return", "right"),
                      ("Target", "center"), ("W/L", "right")):
        table.add_column(col, justify=just)
    for row in rows:
        hit = row["return_pct"] >= target_pct
        color = "green" if row["pnl"] >= 0 else "red"
        table.add_row(
            row["month"],
            f"{sym}{row['start_equity']:,.0f}",
            f"[{color}]{row['pnl']:+,.0f}[/{color}]",
            f"[{color}]{row['return_pct']:+.1f}%[/{color}]",
            "[green]HIT[/green]" if hit else "[red]MISS[/red]",
            f"{row['wins']}/{row['losses']}",
        )
    console.print(table)

    total_pnl = rows[-1]["end_equity"] - initial_capital
    console.print(
        f"Cumulative realized: {sym}{total_pnl:+,.0f} "
        f"({total_pnl / initial_capital * 100:+.1f}% since inception)"
    )

    if not args.notify:
        return

    match = next((r for r in rows if r["month"] == target_month), None)
    if match is None:
        console.print(
            f"[yellow]No closed trades in {target_month}; skipping notification.[/yellow]"
        )
        return

    shortfall = match["start_equity"] * target_pct / 100 - match["pnl"]
    verdict = "HIT" if match["return_pct"] >= target_pct else "MISS"
    lines = [
        f"[{market['market_name']}] {mode_label} monthly report {target_month}",
        f"Realized P&L: {sym}{match['pnl']:+,.0f} ({match['return_pct']:+.1f}%)",
        f"Target {target_pct:+.1f}% -> {verdict}"
        + (f" (short by {sym}{shortfall:,.0f})" if verdict == "MISS" else ""),
        f"Month-start equity: {sym}{match['start_equity']:,.0f}",
        f"Closed trades: {match['wins'] + match['losses']} "
        f"(W{match['wins']}/L{match['losses']})",
        f"Cumulative realized: {sym}{total_pnl:+,.0f} "
        f"({total_pnl / initial_capital * 100:+.1f}%)",
    ]

    # Benchmark: index buy-and-hold over the reported month, so the operator can
    # always see whether the strategy beat simply holding the index. Fail-open —
    # a benchmark fetch failure just drops the line, never the report.
    from datetime import date as _date
    import calendar as _cal
    yr, mo = int(target_month[:4]), int(target_month[5:7])
    m_start = f"{target_month}-01"
    m_end = f"{target_month}-{_cal.monthrange(yr, mo)[1]:02d}"
    fetcher = DataFetcher(benchmark_ticker=market["benchmark_ticker"])
    bench = _benchmark_buy_hold(fetcher, market["benchmark_ticker"], m_start, m_end)
    if bench is not None:
        diff = match["return_pct"] - bench
        lines.append(
            f"vs {market['benchmark_name']} buy&hold {target_month}: "
            f"{bench:+.1f}% (strategy {diff:+.1f} pt)"
        )

    # Current market trend + regime, so the email shows where things stand now
    # (distinct from the reported month's result above — hence "Market now").
    snap = _market_snapshot(config, market, fetcher)
    if snap is not None:
        parts = []
        if snap["benchmark"]:
            b = snap["benchmark"]
            ma = f" ({snap['ma_period']}dMA {b['ma_pct']:+.1f}%)" if b.get("ma_pct") is not None else ""
            parts.append(f"{snap['benchmark_name']} {b['level']:,.0f} {b['chg']:+.1f}%{ma}")
        if snap["vix"]:
            parts.append(f"VIX {snap['vix']['level']:.1f}")
        if snap.get("rates_text"):
            parts.append(snap["rates_text"])
        if snap["regime_enabled"]:
            parts.append("RISK-OFF" if snap["risk_off"] else "RISK-ON")
        if parts:
            lines.append("Market now: " + " | ".join(parts))

    # Compact history. Deliberately not the rich table — LINE and most mail
    # clients render in a proportional font, which turns box-drawing borders
    # into noise, so this stays to short one-line-per-month entries.
    lines.append("")
    lines.append("History:")
    for row in rows:
        lines.append(
            f"  {row['month']}  {row['return_pct']:+6.1f}%  "
            f"{'HIT' if row['return_pct'] >= target_pct else 'MISS'}"
        )
    message = "\n".join(lines)

    # The notifiers are only enabled in the live config — paper deliberately
    # stays silent so day-to-day paper fills don't spend the LINE quota. Reading
    # the channel config from a different file lets the paper ledger still be
    # reported without turning paper notifications on wholesale.
    notify_cfg = load_config(args.notify_config) if args.notify_config else config
    line = LineNotifier(
        notify_cfg.get("line", {}),
        currency_symbol=sym,
        market_name=market["market_name"],
    )
    email = EmailNotifier(notify_cfg.get("email", {}))
    sent_line = line.send(message)
    sent_email = email.send(
        f"[kabu-trader] {mode_label} monthly report {target_month} ({verdict})",
        message,
    )
    console.print(
        f"Notification sent — LINE: {sent_line}, email: {sent_email}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Kabu Trader - Japanese Stock Swing Trading System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s monitor --paper              Start monitor with paper trading
  %(prog)s monitor --paper --once      Run single cycle with paper trading
  %(prog)s report                      Show paper trading results
  %(prog)s report --reset --yes        Reset paper trading state (keeps a copy)
  %(prog)s sentiment                    Analyze news sentiment via LLM
  %(prog)s sentiment -t 7203.T         Analyze specific stocks
  %(prog)s train                       Train ML model on all watchlist stocks
  %(prog)s train -d 1000               Train with more history
  %(prog)s backtest                    Backtest all watchlist stocks
  %(prog)s backtest -t 7203.T 6758.T   Backtest specific stocks
  %(prog)s backtest -d 730 -v          Backtest 2 years with trade details
  %(prog)s scan                        Scan for current signals
  %(prog)s monitor                     Start real-time monitor
  %(prog)s monitor --once              Run single monitoring cycle
        """,
    )
    parser.add_argument("-c", "--config", help="Path to config file")

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Sentiment
    se = subparsers.add_parser("sentiment", help="Analyze news sentiment via LLM")
    se.add_argument("-t", "--tickers", nargs="+", help="Tickers to analyze")
    se.set_defaults(func=cmd_sentiment)

    # Train
    tr = subparsers.add_parser("train", help="Train ML model on historical data")
    tr.add_argument("-t", "--tickers", nargs="+", help="Tickers to train on")
    tr.add_argument("-d", "--days", type=int, help="Days of history (default: 730)")
    tr.set_defaults(func=cmd_train)

    # Backtest
    bt = subparsers.add_parser("backtest", help="Run backtest on historical data")
    bt.add_argument("-t", "--tickers", nargs="+", help="Tickers to backtest")
    bt.add_argument("-d", "--days", type=int, help="Days of history")
    bt.add_argument("-v", "--verbose", action="store_true", help="Show trade details")
    bt.set_defaults(func=cmd_backtest)

    # Scan — already defined above, remove duplicate
    sc = subparsers.add_parser("scan", help="Scan for current trading signals")
    sc.add_argument("-t", "--tickers", nargs="+", help="Tickers to scan")
    sc.set_defaults(func=cmd_scan)

    # Monitor
    mo = subparsers.add_parser("monitor", help="Real-time price monitor")
    mo.add_argument("--once", action="store_true", help="Run single cycle")
    mo.add_argument("--paper", action="store_true", help="Enable paper trading (dry run)")
    mo.set_defaults(func=cmd_monitor)

    # Report
    rp = subparsers.add_parser("report", help="Show paper trading report")
    rp.add_argument("--reset", action="store_true",
                    help="Reset paper trading state (needs --yes; with broker.enabled, needs broker.paper true)")
    rp.add_argument("--yes", action="store_true",
                    help="Confirm --reset; a copy of the erased ledger is kept")
    rp.set_defaults(func=cmd_report)

    # Notify
    nt = subparsers.add_parser(
        "notify",
        help="Send text (--message or stdin) via LINE + email",
    )
    nt.add_argument("--message", help="Text to send; read from stdin when omitted")
    nt.add_argument("--subject", help="Subject line / message header")
    nt.set_defaults(func=cmd_notify)

    # Monthly report
    mr = subparsers.add_parser(
        "monthly-report",
        help="Realized performance per month vs the monthly return target",
    )
    mr.add_argument("--month", help="Month to notify about (YYYY-MM); default: last month")
    mr.add_argument("--notify", action="store_true", help="Send the report via LINE + email")
    mr.add_argument(
        "--notify-config",
        help="Read line/email channel settings from this config instead "
             "(paper ledgers deliver through the live config)",
    )
    mr.set_defaults(func=cmd_monthly_report)

    # Reconcile
    rc = subparsers.add_parser(
        "reconcile",
        help="Diff local positions vs broker; LINE-alert on drift",
    )
    rc.set_defaults(func=cmd_reconcile)

    # Broker status
    br = subparsers.add_parser(
        "broker",
        help="Show live broker account state (positions, orders, fills, cash)",
    )
    br.set_defaults(func=cmd_broker)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
