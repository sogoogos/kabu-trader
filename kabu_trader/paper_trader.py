"""Paper trading engine for forward-testing strategies with simulated money.

Persists all state to disk so it survives restarts. Tracks:
- Virtual cash balance
- Open and closed positions
- Every trade with entry/exit prices and P&L
- Daily portfolio snapshots
"""

from __future__ import annotations

import csv
import io
import json
import os
import stat
import tempfile
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

from .brokers import OrderOutcomeUnknown


PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "paper_trading"

STATE_FILE = "state.json"
# The ledger as it was before the last save. Not "state.json.bak": that is
# the name a hand-made backup is most likely to have, and this file is
# overwritten on every save.
PREVIOUS_STATE_FILE = "state.json.prev"


class LedgerError(RuntimeError):
    """The ledger on disk is unusable and no usable previous copy exists.

    Raised instead of starting an empty ledger: with open positions at the
    broker, "no positions, all cash" is the most expensive wrong answer.
    """


def _fsync_dir(directory: Path) -> None:
    """Make a rename inside `directory` durable. Best effort: not every
    platform or filesystem lets a directory be opened and synced."""
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write(path: Path, data: bytes, like: Optional[Path] = None) -> None:
    """Replace `path` with `data`; a crash at any point leaves the old file
    or the new one, never a part of either.

    Writing in place truncates first: a kill, a full disk or a power cut
    between the truncate and the last byte left a ledger that no longer
    parsed. Here the bytes go to a temp file in the same directory, are
    synced to disk, and only then renamed over the target. Mode and owner of
    the file being replaced are kept, so whoever could read it before (host
    cron jobs, the operator) still can. A symlink is followed, as a plain
    write did: the file it points at is replaced, not the link.

    `like` names the file whose mode and owner the result should have, for
    copies of the ledger: they hold the same positions and must not be
    readable by anyone the ledger itself is closed to.
    """
    path = Path(os.path.realpath(path))
    mode = owner = None
    for source in (like, path):
        if source is None:
            continue
        try:
            st = os.stat(source)
        except OSError:
            continue
        mode, owner = stat.S_IMODE(st.st_mode), (st.st_uid, st.st_gid)
        break
    if mode is None:  # new file: what open(path, "w") would have given it
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        if owner is not None:
            st = os.stat(tmp)
            if (st.st_uid, st.st_gid) != owner:
                try:
                    os.chown(tmp, *owner)
                except OSError:
                    pass  # not root: the new file belongs to this process
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _fsync_dir(path.parent)


def _file_signature(path: Path) -> Optional[tuple]:
    """Identity of the file at `path` right now, or None if it is not there."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_ino, st.st_size, st.st_mtime_ns)


class Position:
    """An open position."""

    def __init__(self, ticker: str, name: str, entry_price: float, shares: int,
                 entry_date: str, signal_score: int, reasons: List[str],
                 high_water_mark: Optional[float] = None,
                 last_adjusted_at: Optional[str] = None,
                 entry_atr: Optional[float] = None):
        self.ticker = ticker
        self.name = name
        self.entry_price = entry_price
        self.shares = shares
        self.entry_date = entry_date
        self.signal_score = signal_score
        self.reasons = reasons
        # ATR (absolute price units) at entry, frozen for the life of the
        # position. Drives a volatility-scaled stop instead of a flat %. None
        # for positions opened before ATR stops shipped — those fall back to
        # the fixed stop_loss_pct (see PaperTrader._effective_stop_pct).
        self.entry_atr = entry_atr
        # Highest price seen since entry — used for trailing stop.
        self.high_water_mark = high_water_mark if high_water_mark is not None else entry_price
        # Most recent date a corporate-action adjustment has been applied for
        # this position. Defaults to entry_date so the first check looks
        # backward to entry. After each adjustment, this is bumped to the
        # action's date so subsequent weekly checks don't re-apply the same
        # split or dividend (which used to compound entry_price every week
        # the bug went undetected — see kabu_trader/monitor.py:365).
        self.last_adjusted_at = last_adjusted_at or entry_date
        # Date a loss beyond five times the stop was first seen, while it
        # lasts (PaperTrader._resolve_extreme_loss). Not saved, and on the
        # position rather than keyed by ticker: a restart, or selling and
        # buying the ticker again, starts the first day again, which is the
        # side that does not sell.
        self.extreme_loss_first_seen: Optional[str] = None

    def current_value(self, price: float) -> float:
        return price * self.shares

    def pnl(self, price: float) -> float:
        return (price - self.entry_price) * self.shares

    def pnl_pct(self, price: float) -> float:
        if self.entry_price == 0:
            return 0.0
        return (price - self.entry_price) / self.entry_price * 100

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "name": self.name,
            "entry_price": self.entry_price,
            "shares": self.shares,
            "entry_date": self.entry_date,
            "signal_score": self.signal_score,
            "reasons": self.reasons,
            "high_water_mark": self.high_water_mark,
            "last_adjusted_at": self.last_adjusted_at,
            "entry_atr": self.entry_atr,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Position":
        return cls(
            ticker=d["ticker"], name=d["name"],
            entry_price=d["entry_price"], shares=d["shares"],
            entry_date=d["entry_date"], signal_score=d["signal_score"],
            reasons=d.get("reasons", []),
            high_water_mark=d.get("high_water_mark"),
            last_adjusted_at=d.get("last_adjusted_at"),
            entry_atr=d.get("entry_atr"),
        )


_BROKER_OK_STATUSES = {"filled", "submitted", "presubmitted", "pendingsubmit"}
# Accepted by the broker but not (fully) filled yet — still reserving cash.
_BROKER_WORKING_STATUSES = {"submitted", "presubmitted", "pendingsubmit", "apipending"}
# Statuses that end an order's life at the broker. Anything else (Submitted,
# PreSubmitted, PendingCancel, an unrecognised value) may still fill, so a
# tracked order stays tracked until it reaches one of these.
_BROKER_TERMINAL_STATUSES = {"filled", "cancelled", "apicancelled", "inactive", "rejected"}
# After cancelling the rest of a working BUY so a position can be sold, poll
# this many times (this far apart, seconds) for the cancel to land before
# leaving the SELL to a later cycle.
_CANCEL_CONFIRM_POLLS = 6
_CANCEL_CONFIRM_INTERVAL = 0.5
# The broker's reply to a cancel says that the request was taken, not that
# the order was cancelled. If the order has still not ended this many seconds
# after the cancel was asked, it is asked once more and an alert goes out;
# after each request the wait doubles (1, 2, 4, 8 ... minutes after the
# request before, so 1, 3, 7, 15 ... minutes after the first one while an
# exit stays due), so a cancel that never takes is not asked every cycle.
_CANCEL_AGAIN_AFTER_S = 60
# A tracked order from an earlier trading day that the broker does not report
# as ended is checked against the broker's order list; after this many polls
# in a row where neither the status nor the list can be read, tracking stops.
_PAST_DAY_CHECK_LIMIT = 3
# ... and one that the list does not show is given up only after this many
# lists without it, in the session, at least _UNCONFIRMED_LOOK_GAP_S apart:
# an order that reached the broker after the close is held and works in the
# next session, and the first list a session gives may not have it yet.
_PAST_DAY_LOOKS = 2
# An order whose reply was lost is looked for in the broker's order list. A
# look that does not show it counts only this long after the order was sent
# or after the look before it: the list may not show a new order at once,
# and two looks a few seconds apart (a full cycle polls twice) say little
# more than one.
_UNCONFIRMED_LOOK_GAP_S = 30
# After the broker has said that an order's client order id is taken, this
# many looks at least have to show it neither working nor filled before a
# new SELL is sent under a new id, whatever unconfirmed_order_checks says.
_TAKEN_ID_MIN_LOOKS = 2
# The next SELL for a ticker replaces a SELL whose reply was lost and that
# was given up (_resend): it goes out under that order's client order id, so
# that the broker refuses it if the first order is there after all. That
# holds through the first trading day after its own, because an order that
# reached the broker after the close is held and works in the next session,
# and no longer (_resend_holds). In no case for more than this many days,
# whatever the calendar says: no DAY order is held that long, over a weekend
# and holidays included.
_RESEND_KEEP_DAYS = 10
# An order whose reply was lost and that can still not be looked for this
# many minutes later (the order list cannot be read) gets one more alert:
# nothing is sent for its ticker meanwhile, a stop included.
_UNCONFIRMED_ALERT_MIN = 15
# A SELL that fails again more than this many minutes (or the alert repeat
# interval, if longer) after its previous failure counts as a new failure
# (see _alert_sell_failure). Exit checks run about once a minute.
_SELL_FAILURE_STREAK_GAP_MIN = 15
# While saving keeps failing, the "ledger could not be saved" alert goes out
# at most this often (seconds).
_SAVE_ALERT_REPEAT_S = 3600


# What became of a BUY signal that reached the ledger, as (code, label), in
# the order the monitor prints them once per cycle. PaperTrader.buy_outcome
# holds the code of the last BUY signal processed. Several of these paths
# return without a log line (already held, no free slot, cooldown, cash), so
# a BUY that was not bought used to leave no trace of why. "lunch_break" and
# "no_price" are set by the monitor: those signals never reach the ledger.
BUY_OUTCOMES = (
    ("bought", "bought"),
    ("order_working", "order working"),
    ("unconfirmed", "no answer from the broker"),
    ("refused", "refused by the broker"),
    ("lunch_break", "lunch break"),
    ("no_price", "no price"),
    ("held", "already held"),
    ("order_tracked", "order already tracked"),
    ("no_slot", "no free slot"),
    ("ledger_not_ready", "ledger not ready"),
    ("cooldown", "re-entry cooldown"),
    ("refused_today", "refused earlier today"),
    ("position_cap", "over the position cap"),
    ("cash", "not enough cash"),
    ("cash_buffer", "not enough cash with the price buffer"),
    ("not_sent", "not sent"),
    ("other", "other"),
)


def _broker_status_ok(status: str) -> bool:
    """True when the broker considers the order live or filled.

    We whitelist rather than blacklist because IBKR uses several "failure"
    statuses (Cancelled, ApiCancelled, Rejected, Inactive, plus undocumented
    ones), and a missed one silently desyncs local paper state from the broker.
    """
    return (status or "").lower() in _BROKER_OK_STATUSES


class PaperTrader:
    """Simulates trading with virtual money. Persists state to disk."""

    def __init__(self, config: dict, state_dir: Optional[Path] = None,
                 live_broker: Optional["object"] = None,
                 notify: Optional["object"] = None,
                 order_gate: Optional["object"] = None,
                 corp_action_lookup: Optional["object"] = None,
                 trading_day: Optional["object"] = None):
        # notify(subject, message, force_email=...) — set by the monitor to
        # alert (LINE + email) when a live broker order fails/rejects, so a
        # blocked stop/exit can't go unnoticed.
        self._notify_cb = notify
        # order_gate(side) -> reason or None — set by the monitor and asked
        # immediately before every live order. A reason means the session is
        # not open for that order (holiday, after the close, lunch-break BUY):
        # nothing is sent and the ledger is untouched. The cycle-start check
        # alone let a cycle that started before the close trade after it.
        self._order_gate = order_gate
        # trading_day(date) -> bool — set by the monitor (its exchange
        # calendar). Without it every weekday counts as a trading day. Used
        # to tell when a whole session has passed (_resend_holds).
        self._trading_day = trading_day
        # corp_action_lookup(ticker, since_date) -> {"splits": [...],
        # "dividends": [...]} from data that is minutes old, or None when it
        # cannot be had. Set by the monitor and asked when a position shows a
        # loss beyond five times its stop: an unapplied split looks exactly
        # like that (see _resolve_extreme_loss).
        self._corp_action_lookup = corp_action_lookup
        self.initial_capital = config.get("initial_capital", 1000000)
        self.commission_rate = config.get("commission_rate", 0.001)
        # Per-order commission floor (account currency). IBKR Japan charges
        # 0.08% with a ¥80 minimum, plus 10% consumption tax → rate 0.00088,
        # min 88. Checked against broker cash flows: within ~¥2/order, where
        # the old flat 0.05% under-booked by ~45%.
        self.commission_min = config.get("commission_min", 0.0)
        # Withholding on dividends credited at the ex-date. JP residents pay
        # 20.315% on JP dividends and IBKR accrues the net amount, so
        # crediting gross overstated cash.
        self.dividend_tax_rate = config.get("dividend_tax_rate", 0.0)
        self.position_size_pct = config.get("position_size_pct", 0.1)
        # Hard ceiling on one position's cost, as a fraction of
        # initial_capital (the same base position_size_pct uses). Without it
        # the lot floor buys one lot whatever it costs: at position_size_pct
        # 0.1 a ¥4,500 name takes 45% of ¥1M. A candidate whose single lot
        # costs more than the cap is skipped, and a budget above the cap is
        # trimmed to it. None / 0 (default) disables the cap.
        self.max_position_pct = config.get("max_position_pct")
        self.max_positions = config.get("max_positions", 5)
        self.stop_loss_pct = config.get("stop_loss_pct", 0.05)
        self.take_profit_pct = config.get("take_profit_pct", 0.15)

        # ATR-scaled stop loss: place the stop atr_stop_multiple × (entry ATR)
        # below entry instead of a flat stop_loss_pct. A flat 5% sits at only
        # 0.6–1.25× ATR for our universe — inside daily noise — so swing
        # positions were repeatedly whipsawed out and re-entered higher (9 JP
        # stops in May–Jun, 6 recovered above entry within 10 trading days,
        # ~¥142k of avoidable realized loss). The per-name stop is clamped to
        # [atr_stop_min_pct, atr_stop_max_pct] so a quiet name still gets a
        # real stop and a wild one can't risk more than the ceiling. Positions
        # without a stored entry_atr (opened pre-feature, or ATR was NaN) fall
        # back to the flat stop_loss_pct. take_profit / trailing stay flat.
        self.atr_stop_enabled = config.get("atr_stop_enabled", True)
        self.atr_stop_multiple = config.get("atr_stop_multiple", 2.0)
        self.atr_stop_min_pct = config.get("atr_stop_min_pct", 0.04)
        self.atr_stop_max_pct = config.get("atr_stop_max_pct", 0.10)
        self.shares_per_lot = config.get("shares_per_lot", 100)
        # Trailing stop: once a position is up trailing_stop_activate_pct from
        # entry, exit if price falls trailing_stop_distance_pct below the high.
        self.trailing_stop_enabled = config.get("trailing_stop_enabled", True)
        self.trailing_stop_activate_pct = config.get("trailing_stop_activate_pct", 0.05)
        self.trailing_stop_distance_pct = config.get("trailing_stop_distance_pct", 0.03)
        # Time-based exit: force-close positions held longer than this many days.
        # 0 = disabled.
        self.max_hold_days = config.get("max_hold_days", 30)
        # Position rotation: when portfolio is full and a new STRONG_BUY arrives,
        # rotate out the worst-performing held position. Only fires for positions
        # that have been held long enough to develop AND are clearly losing —
        # otherwise rotation churns through every new STRONG_BUY signal at trivial
        # negative P&L (the active US trading universe generates many candidates).
        self.rotation_enabled = config.get("rotation_enabled", True)
        self.rotation_max_pnl_pct = config.get("rotation_max_pnl_pct", -0.02)
        self.rotation_min_hold_hours = config.get("rotation_min_hold_hours", 24)
        # Score-margin guard: only rotate when the incoming STRONG_BUY is clearly
        # stronger than what it replaces. Rotation ALWAYS realizes a loss (it only
        # fires on positions already past rotation_max_pnl_pct), so the swap must
        # buy a meaningfully better edge to be worth locking that loss in. Without
        # this, any STRONG_BUY churns out the worst loser regardless of whether the
        # replacement actually beats it — observed bleeding -107k across 9 JP-paper
        # rotations (all losers) in the June downturn. Require the new score to beat
        # the rotated-out position's entry score by at least this many points.
        self.rotation_min_score_margin = config.get("rotation_min_score_margin", 2)
        # Re-entry cooldown: don't re-buy the same ticker for N days after any exit.
        # Without this, a take-profit / trailing-stop exit immediately re-opens
        # the position because the composite score is still bullish.
        self.reentry_cooldown_days = config.get("reentry_cooldown_days", 1)
        # Live-order price buffer: the broker checks a MKT buy against the
        # live quote plus its own price-cap margin, not our signal-time price.
        # A buy that fits self.cash at the signal price can still bounce at
        # the broker ("Cash needed ... > Available"), and since the signal
        # re-fires every cycle the same reject + alert email repeats until
        # cash or the price moves (observed 8× on 3697.T, Aug 2026, gap ~5%).
        # Before submitting, require the order to still fit if it filled this
        # fraction above the signal price; downsize (US, lot=1) or skip (JP,
        # lot=100) otherwise.
        self.live_buy_price_buffer_pct = config.get("live_buy_price_buffer_pct", 0.05)
        # ticker -> date (YYYY-MM-DD) of a live BUY the broker rejected. The
        # signal re-fires every ~6 min cycle and a cash shortfall rarely clears
        # intraday, so a reject used to repeat — with a LINE+email alert each
        # time — until the close (2317.T, 2026-12-01). Skip that ticker for the
        # rest of the day instead; in-memory only, so a restart allows one retry.
        self._buy_rejected_on: Dict[str, str] = {}
        # ticker -> {"coid", "day", "first"}: the next SELL for it replaces
        # an order whose reply was lost and that the broker's order list did
        # not show. That first order may still exist, so the replacement
        # reads the position uncached and carries the same client order id
        # (_sell). "first" is what that order was ({shares, signal_price}),
        # kept while the id has been used for it alone: if the broker
        # refuses the replacement as a twin, it is that order that is at
        # the broker, and it is tracked again as itself. "coid" is empty
        # once an order under the id is known to have ended: the id stays
        # taken at the broker, so the next SELL gets a new one.
        # Saved with the ledger, and an entry with an id is kept through
        # the first trading day after its own (_resend_holds): the first
        # order may have reached the broker after the close, where it is
        # held for the next session, and a SELL under a new id would be
        # taken beside it.
        self._resend: Dict[str, dict] = {}
        # ticker -> when the order list was last read for a tracked order
        # whose status could not be read by its id (_listed_row).
        self._listed_at: Dict[str, str] = {}
        # ticker -> the status the last poll of its tracked order read ("" if
        # none could be read). For _cancel_working_buy, which asks for a
        # cancel again only of an order the broker does not report as being
        # cancelled. In memory only.
        self._status_seen: Dict[str, str] = {}
        # ticker -> when the executions were last read for its lost-reply
        # order while the order list could not be (_executions_due).
        self._executions_at: Dict[str, str] = {}
        # ticker -> the day on which it was last said that its order of an
        # earlier day is kept while the market is closed (_resolve_past_day):
        # once a day, not on every poll of the night.
        self._kept_said: Dict[str, str] = {}
        # ticker -> when the order list was last read for its order of an
        # earlier day (_resolve_past_day). In memory only.
        self._past_read_at: Dict[str, str] = {}
        # A live order still working this many minutes after submission gets
        # one alert. Orders are never cancelled automatically: a MKT SELL sent
        # in the TSE lunch break legitimately waits up to an hour for the
        # afternoon auction. 0 disables the alert.
        self.pending_order_alert_minutes = config.get("pending_order_alert_minutes", 60)
        # A live order whose reply was lost (OrderOutcomeUnknown) is tracked
        # and looked for in the broker's order list on every check. After
        # this many looks that do not show it, it counts as never placed: a
        # SELL is sent again, a BUY is not retried that day. One look can
        # miss an order the list does not show yet; each look delays a
        # re-sent exit by about a minute.
        try:
            self.unconfirmed_order_checks = max(
                1, int(config.get("unconfirmed_order_checks", 2)))
        except (TypeError, ValueError):
            self.unconfirmed_order_checks = 2
        # While a live SELL keeps failing it is retried on every exit check
        # (about once a minute) and each failure used to raise an alert on
        # LINE and email: a stop the broker refused for an hour was 60 alerts,
        # a third of LINE's monthly quota. Now the first failure alerts and
        # the alert repeats this many minutes apart while it goes on. 0 alerts
        # on every failure, as before.
        try:
            self.sell_failure_alert_repeat_minutes = max(0.0, float(
                config.get("sell_failure_alert_repeat_minutes", 30)))
        except (TypeError, ValueError):
            # null or text in the config: the default, not "every failure".
            self.sell_failure_alert_repeat_minutes = 30.0
        # ticker -> {"since", "alerted_at", "last_at", "failures",
        # "unreported", "kinds"} for a live SELL that keeps failing (see
        # _alert_sell_failure). In memory: a restart alerts once more.
        self._sell_failing: Dict[str, dict] = {}
        # ticker -> date of the last "SELL blocked: not held at broker" alert
        # (one per ticker per day; in-memory, so a restart may repeat it once).
        self._not_held_alerted: Dict[str, str] = {}
        # Same, for "ledger and broker share counts differ" on a SELL.
        self._qty_mismatch_alerted: Dict[str, str] = {}

        if state_dir:
            state_path = Path(state_dir)
            # Relative paths resolve relative to the project root
            if not state_path.is_absolute():
                state_path = PROJECT_ROOT / state_path
            self.state_dir = state_path
        else:
            self.state_dir = DEFAULT_DATA_DIR

        self.cash: float = self.initial_capital
        self.positions: Dict[str, Position] = {}
        self.trade_log: List[dict] = []
        self.daily_snapshots: List[dict] = []
        # ticker -> ISO timestamp of last exit (for re-entry cooldown).
        self.last_exit: Dict[str, str] = {}
        # What became of the BUY signal process_signal handled last: a code
        # of BUY_OUTCOMES, None for any other signal. For the log only; no
        # decision reads it.
        self.buy_outcome: Optional[str] = None
        # The SELL a rotation booked while the last signal was processed, or
        # None. process_signal returns one action, the BUY; this is how the
        # monitor learns of the sale that made room for it (or that was made
        # and not followed by a BUY after all).
        self.rotated_out: Optional[dict] = None
        # ticker -> live order the broker accepted but has not (fully) filled.
        # Only the filled part of an order is booked; the rest is polled on
        # later cycles (poll_pending_orders) and booked when it fills. While an
        # entry exists no new order is sent for that ticker — re-sending a
        # SELL every cycle until the first one fills would oversell. Persisted
        # in state.json so a restart keeps tracking it.
        self.pending_orders: Dict[str, dict] = {}

        # Live-trading bridge. When set, _buy and _sell submit real orders
        # via this adapter (e.g. IBKRBroker). Local state still gets updated
        # so the trade log, summary, and notification flows work the same.
        self.live_broker = live_broker

        # What _save last put on disk (or _load found there), and the file it
        # became: lets _save skip a write that would change nothing.
        self._saved_state: Optional[bytes] = None
        self._saved_signature: Optional[tuple] = None
        self._saved_csv: Optional[bytes] = None
        # True from a save that failed (disk full, read-only filesystem, a
        # value that cannot be written) until the next one that works. The
        # monitor loop now survives such
        # a failure, so the ledger in memory runs ahead of the one on disk
        # and a restart would lose what happened since. While this is set no
        # new position is opened; exits go on.
        self.save_failing: bool = False
        # For the alert about it (see _save_soft): failed saves in the
        # current spell and since when, time of the last alert, and whether
        # this spell was alerted (then its end is announced too).
        self._save_failures = 0
        self._save_failing_since = ""
        self._save_alert_at: Optional[float] = None
        self._save_spell_alerted = False
        # Set by _load when state.json was missing or unusable and the
        # previous copy was loaded instead: the text of the warning.
        self.ledger_recovery: Optional[str] = None
        # ticker -> date of the last "SELL not sent: ledger on hold" alert.
        self._hold_alerted: Dict[str, str] = {}
        # Losses beyond five times the stop (see _resolve_extreme_loss).
        # ticker -> (date, outcomes alerted that day): one alert per ticker,
        # day and outcome, however often the outcome comes and goes.
        self._extreme_alerted: Dict[str, tuple] = {}

        self._load()

    def _alert_order_failure(self, action: str, ticker: str, detail: str) -> None:
        """Alert (LINE + email) when a live broker order fails/rejects.

        A blocked stop/exit or entry must not go unnoticed, so this is sent on
        both channels (force_email=True), like the broker watchdog. No-op when
        no notifier is wired (e.g. pure paper mode).
        """
        if self._notify_cb is None:
            return
        subject = f"[kabu-trader] Live {action} order FAILED: {ticker}"
        message = f"⚠️ Live {action} order failed for {ticker}: {detail}"
        try:
            self._notify_cb(subject, message, force_email=True)
        except Exception as e:
            print(f"Order-failure alert could not be sent: {e}")

    def _report_sell_error(self, ticker: str, reason: str, exc: BaseException,
                           timestamp: str) -> None:
        """An exit for `ticker` raised. Log it with its traceback and alert,
        limited like any other failing SELL. Never raises."""
        try:
            print(f"SELL {ticker} ({reason}) raised {type(exc).__name__}: {exc}")
            print("".join(traceback.format_exception(
                type(exc), exc, exc.__traceback__)).rstrip())
            tracked = self.pending_orders.get(ticker)
            tracked = tracked if tracked and tracked.get("side") == "SELL" else None
            if tracked:
                where = (f"The order is at the broker and tracked (id "
                         f"{tracked.get('order_id') or 'not known yet'}): it is "
                         f"not sent again, and its fills are booked when its "
                         f"status can be read")
            else:
                where = ("If an order was sent before the error it is not "
                         "tracked: check the broker's orders")
            self._alert_sell_failure(
                ticker, reason, "error",
                f"an unexpected error ({type(exc).__name__}: {exc}). {where}. "
                f"The traceback is in the container log",
                timestamp, retried=not tracked)
        except Exception as e:  # noqa: BLE001
            print(f"SELL {ticker}: the error could not be reported ({e})")

    def _alert_sell_failure(self, ticker: str, reason: str, kind: str,
                            detail: str, timestamp: str,
                            subject: Optional[str] = None,
                            retried: bool = True,
                            kind_subject: Optional[str] = None) -> None:
        """A live SELL for `ticker` did not go through. `kind` says how:
        "positions" (the broker's positions could not be read, nothing
        sent), "order" (the broker did not confirm the order, or refused
        it), "ended" (accepted, then ended without filling) or "error" (the
        exit raised). Alert on the first failure and then
        every sell_failure_alert_repeat_minutes while it keeps failing.

        Only the repetition of one kind is held back. A kind that is new in
        the streak alerts at once: "positions unreadable" for five minutes
        and then "no trading permission" are two things to know about, and
        the second must not wait for the first one's interval.

        The exit itself is not slowed down: it is retried on every check.
        The streak ends when shares of the ticker are sold (_book_sell).
        `subject` replaces the subject of a first alert, `kind_subject`
        that of an alert for a new kind of failure. `retried=False`
        for a failure after which the exit is not sent again at once (an
        order that is tracked): the alert then does not promise a retry.
        """
        what = f"{reason} SELL for {ticker}" if reason else f"SELL for {ticker}"
        print(f"Live {what} failed: {detail}")
        now = self._parse_timestamp(timestamp)
        repeat = self.sell_failure_alert_repeat_minutes
        streak = self._sell_failing.get(ticker)
        if streak is not None and now is not None and streak["last_at"] is not None:
            # The exit stopped being due for a while (the price came back, a
            # night passed): what fails now is a new failure, not attempt
            # number N of the old one.
            idle = (now - streak["last_at"]).total_seconds() / 60
            if idle > max(repeat, _SELL_FAILURE_STREAK_GAP_MIN):
                streak = None
        if streak is None:
            streak = self._sell_failing[ticker] = {
                "since": timestamp, "alerted_at": None, "last_at": None,
                "failures": 0, "unreported": 0, "kinds": set()}
        streak["failures"] += 1
        streak["unreported"] += 1
        streak["last_at"] = now
        new_kind = kind not in streak["kinds"]
        streak["kinds"].add(kind)
        last = streak["alerted_at"]
        if not new_kind and last is not None and now is not None:
            minutes = (now - last).total_seconds() / 60
            # A clock that went backwards (minutes < 0) alerts: silence must
            # never be the result of a time we cannot make sense of.
            if 0 <= minutes < repeat:
                return
        first = streak["failures"] == 1
        if first:
            subject = subject or f"Live SELL FAILED: {ticker}"
            body = f"{what} failed: {detail}"
        elif new_kind:
            subject = kind_subject or f"Live SELL failing for a new reason: {ticker}"
            body = (f"{what} is still failing, now for a different reason: "
                    f"{detail}\n{streak['failures']} failed attempts since "
                    f"{streak['since']}.")
        else:
            subject = (f"Live SELL still failing: {ticker} "
                       f"({streak['failures']} attempts)")
            body = (f"{what} is still failing: {streak['failures']} failed "
                    f"attempts since {streak['since']}, {streak['unreported']} "
                    f"since the last alert. Latest: {detail}")
        body += ("\nThe position is kept; an exit that is still due is "
                 "retried on every check (about once a minute)." if retried
                 else "\nThe position is kept.")
        if repeat > 0:
            body += f" Next alert in {repeat:g} min if it is still failing."
        streak["alerted_at"] = now
        streak["unreported"] = 0
        self._alert_live(subject, body, echo=False)

    @property
    def broker_readonly(self) -> bool:
        """True when the live broker is configured read-only.

        `is True` so that a mock's attribute, or a broker without the flag,
        does not count.
        """
        return getattr(self.live_broker, "readonly", False) is True

    def _order_blocked(self, side: str, ticker: str, asking: bool = False) -> bool:
        """True (and log why) if the order must not be sent now. `asking`:
        no order is being tried (a rotation asks before it sells), and the
        line says so."""
        verb = "would not be sent" if asking else "not sent"
        # A read-only broker is a configured state, not a failure. Skip here
        # with a log line: sending the order into the adapter's refusal would
        # raise an order-failure alert on every attempt, and a due stop is
        # retried on every fast-stop tick. The monitor announces read-only
        # mode once at start.
        if self.broker_readonly:
            print(f"Live {side} {ticker} {verb}: broker.readonly is true")
            return True
        if self._order_gate is None:
            return False
        try:
            reason = self._order_gate(side)
        except Exception as e:
            # A broken check must not silently disable every stop: fall back
            # to the cycle-start check (the behaviour before this gate).
            print(f"Live {side} {ticker}: session check failed ({e}); sending anyway")
            return False
        if reason:
            print(f"Live {side} {ticker} {verb}: {reason}")
            return True
        return False

    def _alert_live(self, subject: str, message: str, echo: bool = True) -> None:
        """LINE + email alert about a live order that needs a human look."""
        if echo:
            print(message)
        if self._notify_cb is None:
            return
        try:
            self._notify_cb(f"[kabu-trader] {subject}", f"⚠️ {message}", force_email=True)
        except Exception as e:
            print(f"Live-order alert could not be sent: {e}")

    @property
    def orders_on_hold(self) -> bool:
        """True while a live ledger that was loaded from its previous copy has
        not been confirmed by a human.

        That copy is one save older, and the save that is missing may be the
        one that recorded an order: a working SELL would be sent a second
        time (the broker still holds the shares, so the quantity clamp does
        not stop it), a filled BUY would be bought again and its first lot
        left without a stop. So nothing is sent, and nothing is saved either:
        writing the unconfirmed ledger to state.json would make the next
        start look clean. Putting a checked state.json in place and
        restarting ends the hold.
        """
        return self.ledger_recovery is not None and self.live_broker is not None

    def _held_back(self, side: str, ticker: str, reason: str = "",
                   timestamp: str = "") -> bool:
        """True (and say why) if the order must wait for the ledger to be
        confirmed. A held-back exit alerts once per ticker per day."""
        if not self.orders_on_hold:
            return False
        what = f"{side} {ticker}" + (f" ({reason})" if reason else "")
        print(f"Live {what} not sent: the ledger was loaded from its previous "
              f"copy and is not confirmed yet")
        if side == "SELL":
            today = timestamp[:10]
            if self._hold_alerted.get(ticker) != today:
                self._hold_alerted[ticker] = today
                self._alert_live(
                    f"Live SELL held back, ledger not confirmed: {ticker}",
                    f"{reason} SELL for {ticker} was NOT sent: {STATE_FILE} was "
                    f"missing or damaged at start and the ledger in use is its "
                    f"previous copy. No order goes out until a checked "
                    f"{STATE_FILE} is in place and the monitor is restarted. "
                    f"(No repeat of this alert for {ticker} today.)")
        return True

    def _state_path(self) -> Path:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        return self.state_dir / STATE_FILE

    def _previous_path(self) -> Path:
        return self.state_dir / PREVIOUS_STATE_FILE

    @staticmethod
    def _parse_state(raw: bytes) -> dict:
        """Ledger fields from the bytes of a state file. Raises if the bytes
        are not a ledger this code can run on (truncated, not JSON, not an
        object, a position without its required fields)."""
        state = json.loads(raw.decode("utf-8"))
        if not isinstance(state, dict):
            raise ValueError(f"top level is {type(state).__name__}, not an object")
        return {
            "initial_capital": state.get("initial_capital"),
            "cash": state.get("cash"),
            "positions": {
                k: Position.from_dict(v) for k, v in state.get("positions", {}).items()
            },
            "trade_log": state.get("trade_log", []),
            "daily_snapshots": state.get("daily_snapshots", []),
            "last_exit": state.get("last_exit", {}),
            # Absent from ledgers written before working orders were tracked.
            "pending_orders": state.get("pending_orders") or {},
            # Written only while there is one (see _write_ledger).
            "resend": PaperTrader._clean_resend(state.get("resend")),
        }

    @staticmethod
    def _clean_resend(raw) -> Dict[str, dict]:
        """The saved _resend entries that can be used: {"coid", "day",
        "first"} per ticker. Anything else in their place is left out, and
        with it the entry: the next SELL for that ticker is then an
        ordinary one. A ledger is not refused for it."""
        out: Dict[str, dict] = {}
        if not isinstance(raw, dict):
            return out
        for ticker, entry in raw.items():
            if not (isinstance(ticker, str) and isinstance(entry, dict)
                    and isinstance(entry.get("coid"), str)
                    and isinstance(entry.get("day"), str)):
                continue
            first = entry.get("first")
            if first is not None:
                try:
                    first = {"shares": int(first["shares"]),
                             "signal_price": float(first["signal_price"])}
                except (TypeError, KeyError, ValueError, OverflowError):
                    continue
                if first["shares"] <= 0:
                    continue
            out[ticker] = {"coid": entry["coid"], "day": entry["day"], "first": first}
        return out

    def _read_state(self, path: Path):
        """(fields, raw bytes, problem) for a state file. fields is None when
        the file is missing (problem None) or unusable (problem says why)."""
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return None, None, None
        except OSError as e:
            return None, None, f"cannot be read ({e})"
        try:
            return self._parse_state(raw), raw, None
        except Exception as e:  # noqa: BLE001 - any failure means "not a ledger"
            return None, raw, f"is not a usable ledger ({type(e).__name__}: {e})"

    def _apply_state(self, fields: dict) -> None:
        if fields["initial_capital"] is not None:
            self.initial_capital = fields["initial_capital"]
        self.cash = fields["cash"] if fields["cash"] is not None else self.initial_capital
        self.positions = fields["positions"]
        self.trade_log = fields["trade_log"]
        self.daily_snapshots = fields["daily_snapshots"]
        self.last_exit = fields["last_exit"]
        self.pending_orders = fields["pending_orders"]
        # Only for a position that is held: there is no SELL to replace
        # for any other.
        self._resend = {t: e for t, e in fields.get("resend", {}).items()
                        if t in self.positions}

    def _load(self):
        """Load state from disk.

        state.json missing with no previous copy is a new ledger. Anything
        else that is not a clean load either falls back to the previous copy
        (and says so, loudly: that copy is one save older) or raises
        LedgerError. It never starts empty over an existing ledger.
        """
        path = self._state_path()
        fields, raw, problem = self._read_state(path)
        if fields is not None:
            self._apply_state(fields)
            self._saved_state = raw
            self._saved_signature = _file_signature(path)
            return

        prev = self._previous_path()
        prev_fields, _, prev_problem = self._read_state(prev)
        if problem is None and prev_fields is None and prev_problem is None:
            return  # no ledger yet

        what = f"{path} {problem or 'is missing'}"
        if prev_fields is None:
            raise LedgerError(
                f"{what} and its previous copy {prev.name} "
                f"{prev_problem or 'does not exist'}. Not starting with an empty "
                f"ledger. Restore {path.name} from a backup, or move both files "
                f"away to start a new ledger."
            )
        self._apply_state(prev_fields)
        self.ledger_recovery = (
            f"{what}. Loaded the previous copy {prev.name} instead: it is one "
            f"save older, so the last trade, working order or high-water mark "
            f"may be missing."
        )
        if self.live_broker is not None:
            self.ledger_recovery += (
                f" NO ORDERS ARE SENT, stops included, and nothing is saved "
                f"until this is resolved: compare positions and working orders "
                f"with the broker (cli commands `reconcile` and `broker`), put "
                f"the checked ledger in place as {path.name} (the previous "
                f"copy, if it matches) and restart the monitor.")
        if problem is None:
            self.ledger_recovery += (
                f" If a new, empty ledger was intended, remove {prev.name} too.")
        self._alert_live("Ledger loaded from its previous copy", self.ledger_recovery)

    def _keep_previous(self, path: Path) -> None:
        """Before state.json is replaced, keep what it holds now.

        A file that loads becomes state.json.prev. One that does not (edited
        by hand into something invalid, damaged on disk) must not overwrite
        the last good copy: it is set aside under its own name instead. A
        failure here is reported and does not stop the save.
        """
        fields, raw, problem = self._read_state(path)
        if raw is None:
            if problem:
                print(f"Ledger: {path} {problem}; previous copy not updated")
            return
        try:
            if fields is not None:
                _atomic_write(self._previous_path(), raw, like=path)
            else:
                aside = path.with_name(
                    f"{path.name}.corrupt-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
                _atomic_write(aside, raw, like=path)
                print(f"Ledger: {path} {problem}; kept as {aside.name}, "
                      f"{PREVIOUS_STATE_FILE} left as it was")
        except OSError as e:
            print(f"Ledger: could not keep the previous copy of {path}: {e}")

    def _save(self):
        """Save state to disk, if it differs from what is there.

        Called after every step that may have changed the ledger, which is
        far more often than it changes (once per non-HOLD signal, dozens of
        times a cycle), so an unchanged ledger is not rewritten. "Unchanged"
        is decided on the serialized state, not on what the caller did: a
        high-water mark moved by an exit check is saved by whichever call
        comes next. A file someone else replaced since our last write is
        overwritten, as before.

        Nothing is written while orders are on hold (see orders_on_hold).
        """
        if self.orders_on_hold:
            return
        try:
            self._write_ledger()
        except Exception:
            # Not only OSError: a ledger that cannot be serialized fails
            # every save from here on just the same.
            if not self.save_failing:
                self._save_failing_since = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self._save_failures = 0
            self.save_failing = True
            self._save_failures += 1
            raise
        if self.save_failing:
            self.save_failing = False
            print(f"Ledger: saved again after {self._save_failures} failed "
                  f"save(s) since {self._save_failing_since}")
            if self._save_spell_alerted:
                self._save_spell_alerted = False
                self._alert_live(
                    "Ledger saved again",
                    f"The ledger is on disk again, after {self._save_failures} "
                    f"failed save(s) since {self._save_failing_since}. New "
                    f"positions are allowed again.", echo=False)

    def _save_soft(self) -> bool:
        """Save where a failed save must not interrupt what is going on: an
        order was just sent, a fill was booked, other exits are still to be
        checked. True if the ledger is on disk.

        A failure is not raised. It used to be, and the exception ended the
        process; now that the monitor loop survives, raising here would only
        cut the exit check short (three stops due and a full disk meant one
        SELL a minute, none of them announced). Instead save_failing stays
        set, which holds new BUYs, and an alert goes out: at once, and then
        at most once an hour while saving keeps failing.
        """
        try:
            self._save()
            return True
        except Exception as e:  # noqa: BLE001 - see above
            why = f"{type(e).__name__}: {e}"
            print(f"Ledger: save failed ({why}); kept in memory, the next save retries")
            now = time.time()
            last = self._save_alert_at
            if last is None or not (0 <= now - last < _SAVE_ALERT_REPEAT_S):
                self._save_alert_at = now
                self._save_spell_alerted = True
                self._alert_live(
                    "Ledger could NOT be saved",
                    f"The ledger could not be saved ({why}); {self._save_failures} "
                    f"failed save(s) since {self._save_failing_since}. It is "
                    f"complete in memory and the next save that works writes "
                    f"it. Until then no new position is opened; exits go on. "
                    f"Do NOT restart the monitor before the cause is fixed "
                    f"(disk full? read-only filesystem?): a restart loads the "
                    f"last saved ledger and loses every trade and working "
                    f"order since. (At most one of these alerts an hour.)",
                    echo=False)
            return False

    def _write_ledger(self):
        state = {
            "initial_capital": self.initial_capital,
            "cash": self.cash,
            "positions": {k: v.to_dict() for k, v in self.positions.items()},
            "trade_log": self.trade_log,
            "daily_snapshots": self.daily_snapshots,
            "last_exit": self.last_exit,
            "pending_orders": self.pending_orders,
        }
        # What the next SELL of a held ticker replaces (_resend). It used to
        # live in memory only: after a restart that SELL was an ordinary
        # one, under a new client order id. Written only while there is
        # such an entry, so a ledger without one reads as it always did.
        resend = {t: e for t, e in self._resend.items() if t in self.positions}
        if resend:
            state["resend"] = resend
        data = json.dumps(state, indent=2, ensure_ascii=False).encode("utf-8")

        path = self._state_path()
        if data != self._saved_state or _file_signature(path) != self._saved_signature:
            self._keep_previous(path)
            _atomic_write(path, data)
            self._saved_state = data
            self._saved_signature = _file_signature(path)

        self._save_trades_csv()

    def _save_trades_csv(self):
        """Mirror trade_log to a CSV next to state.json for easy spreadsheet review."""
        if not self.trade_log:
            return
        fieldnames = [
            "timestamp", "action", "ticker", "name", "price", "shares",
            "cost", "proceeds", "entry_price", "pnl", "pnl_pct",
            "score", "reason", "reasons", "held_since",
        ]
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for trade in self.trade_log:
            row = dict(trade)
            if isinstance(row.get("reasons"), list):
                row["reasons"] = " | ".join(row["reasons"])
            writer.writerow(row)
        data = buf.getvalue().encode("utf-8")

        path = self.state_dir / "trades.csv"
        if self._saved_csv is None:
            try:
                self._saved_csv = path.read_bytes()
            except OSError:
                pass
        if data == self._saved_csv and path.exists():
            return
        _atomic_write(path, data)
        self._saved_csv = data

    def process_signal(
        self,
        ticker: str,
        name: str,
        signal: str,
        score: int,
        price: float,
        reasons: List[str],
        timestamp: str,
        current_prices: Optional[Dict[str, float]] = None,
        atr: Optional[float] = None,
    ) -> Optional[dict]:
        """Process a trading signal. Returns trade action taken, or None.

        Args:
            ticker: Stock ticker
            name: Company name
            signal: Signal name (STRONG_BUY, BUY, SELL, STRONG_SELL, HOLD)
            score: Composite score
            price: Current price
            reasons: Signal reasons
            timestamp: Current timestamp string

        Returns:
            Dict describing action taken, or None
        """
        action = None
        self.buy_outcome = None
        self.rotated_out = None

        # BUY signals. A ticker whose BUY is already working gets nothing
        # more: going on to the slot check could rotate a loser out for a BUY
        # that _buy then refuses.
        if (signal in ("STRONG_BUY", "BUY") and ticker not in self.positions
                and ticker not in self.pending_orders):
            if self._slots_used() < self.max_positions:
                action = self._buy(ticker, name, price, score, reasons, timestamp, atr)
            elif (self.rotation_enabled and signal == "STRONG_BUY"
                  and current_prices is not None):
                rotated = self._try_rotate(
                    new_ticker=ticker, name=name, price=price, score=score,
                    reasons=reasons, timestamp=timestamp,
                    current_prices=current_prices, atr=atr,
                )
                if rotated:
                    action = rotated
                elif self.buy_outcome is None:
                    # Nothing to rotate out, or its SELL has not filled.
                    self.buy_outcome = "no_slot"
            else:
                self.buy_outcome = "no_slot"

        # SELL signals
        elif signal in ("STRONG_SELL", "SELL") and ticker in self.positions:
            action = self._sell(ticker, price, "signal", timestamp)

        elif signal in ("STRONG_BUY", "BUY"):
            self.buy_outcome = "held" if ticker in self.positions else "order_tracked"

        self._save_soft()
        return action

    def _slots_used(self) -> int:
        """Open positions plus live BUYs still working for tickers not held
        yet — each becomes a position when it fills, so it takes a slot now
        (an unfilled BUY used to be booked as a position straight away)."""
        working_buys = {t for t, o in self.pending_orders.items()
                        if o.get("side") == "BUY" and t not in self.positions}
        return len(self.positions) + len(working_buys)

    @staticmethod
    def _parse_timestamp(ts: str) -> Optional[datetime]:
        """Parse the trader's timestamp strings. Tolerant of seconds being absent."""
        if not ts:
            return None
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                return datetime.strptime(ts, fmt)
            except ValueError:
                continue
        return None

    def _position_cap(self) -> Optional[float]:
        """Most one position may cost (max_position_pct), or None if off."""
        if not self.max_position_pct or self.max_position_pct <= 0:
            return None
        return self.initial_capital * self.max_position_pct

    def _lot_over_cap(self, price: float) -> bool:
        """True if a single lot at `price` costs more than the position cap."""
        cap = self._position_cap()
        return cap is not None and price * self.shares_per_lot > cap

    def _try_rotate(self, new_ticker, name, price, score, reasons, timestamp,
                    current_prices, atr=None):
        """Find the worst-performing held position and swap it out for a stronger one.

        Three guards prevent churn:
        - `rotation_max_pnl_pct` — only rotate clear losers (default -2%, not just
          any red position).
        - `rotation_min_hold_hours` — don't rotate positions just opened; they
          need time to develop (default 24h).
        - `rotation_min_score_margin` — only swap when the new STRONG_BUY beats the
          rotated-out position's entry score by this margin (default 2 points), so
          the realized loss buys a genuinely stronger edge.
        """
        # Don't sell a position to make room for a candidate the position cap
        # will refuse to buy, or while _buy refuses everything (save_failing).
        if self._lot_over_cap(price) or self.save_failing:
            self.buy_outcome = ("position_cap" if self._lot_over_cap(price)
                                else "ledger_not_ready")
            return None
        now_dt = self._parse_timestamp(timestamp)
        worst = None
        worst_pnl_pct = None
        for held_ticker, pos in self.positions.items():
            if held_ticker in self.pending_orders:
                continue  # its order is still working; it can't be sold now
            held_price = current_prices.get(held_ticker)
            if held_price is None:
                continue
            # Min-hold check: skip positions opened recently.
            if self.rotation_min_hold_hours > 0 and now_dt is not None:
                entry_dt = self._parse_timestamp(pos.entry_date)
                if entry_dt is not None:
                    held_hours = (now_dt - entry_dt).total_seconds() / 3600
                    if held_hours < self.rotation_min_hold_hours:
                        continue
            held_pnl_pct = pos.pnl_pct(held_price) / 100.0  # back to fraction
            if held_pnl_pct >= self.rotation_max_pnl_pct:
                continue
            if worst_pnl_pct is None or held_pnl_pct < worst_pnl_pct:
                worst = (held_ticker, held_price)
                worst_pnl_pct = held_pnl_pct
        if not worst:
            return None
        old_ticker, old_price = worst
        # Score-margin guard: the new signal must be clearly stronger than the
        # position it evicts. Rotation locks in a loss, so a marginal upgrade isn't
        # worth it — require the incoming score to beat the held position's entry
        # score by at least rotation_min_score_margin points.
        # None (config null) disables the guard; guard against it to avoid a
        # TypeError from `None > 0` when a rotation candidate exists.
        if self.rotation_min_score_margin and self.rotation_min_score_margin > 0:
            held_score = self.positions[old_ticker].signal_score
            if score < held_score + self.rotation_min_score_margin:
                return None
        # Would the newcomer be bought once the loser is sold? Asked before
        # the sale: selling first left a realized loss and an empty slot
        # whenever _buy then turned the newcomer down (cooldown, a lot the
        # cash does not pay for even with the proceeds, a BUY refused
        # earlier today, orders not being sent).
        value = old_price * self.positions[old_ticker].shares
        refusal = self._buy_refusal_after_sale(
            new_ticker, price, timestamp, value - self._commission(value))
        if refusal:
            print(f"Rotation {old_ticker} -> {new_ticker} not started: the BUY would "
                  f"be turned down after the sale "
                  f"({dict(BUY_OUTCOMES).get(refusal, refusal)})")
            self.buy_outcome = refusal
            return None
        self.rotated_out = self._sell(old_ticker, old_price, "rotated_out", timestamp)
        if old_ticker in self.positions or old_ticker in self.pending_orders:
            # The SELL has not fully executed (still working, partly filled or
            # failed). Buying now would hold max_positions + 1; the slot frees
            # when the SELL fills and a later STRONG_BUY can use it then.
            print(f"Rotation {old_ticker} -> {new_ticker}: BUY not sent, "
                  f"the {old_ticker} SELL has not filled")
            return None
        return self._buy(new_ticker, name, price, score, reasons, timestamp, atr)

    def _buy_refusal_after_sale(self, ticker: str, price: float, timestamp: str,
                                proceeds: float) -> Optional[str]:
        """The code (see BUY_OUTCOMES) of the reason a BUY of `ticker` would
        not be sent once `proceeds` have come in from a sale, or None if it
        would be. Sends nothing and leaves the ledger as it is.

        The checks are _buy's own (_buy_plan), on the cash as it will be
        after the sale. Paper: the sale is booked at the price used here, so
        a None is certain. Live: the proceeds are an estimate (the SELL
        fills at the market), minutes can pass between this and the BUY
        (the gate can close in between), and the broker can still refuse
        the order, so a None means "nothing known now stands in the way".

        A ledger on hold answers here, before any SELL: the SELL of a
        rotation used to be tried, held back, and reported by the alert
        that is meant for a protective exit that could not be sent.
        """
        if self.orders_on_hold:
            return "ledger_not_ready"
        plan = self._buy_plan(ticker, price, timestamp, extra_cash=proceeds,
                              quiet=True, read_orders=False)
        if isinstance(plan, str):
            return plan
        if self.live_broker is not None and self._order_blocked("BUY", ticker, asking=True):
            return "not_sent"
        return None

    def _effective_stop_pct(self, pos: "Position") -> float:
        """Stop-loss distance (as a positive fraction) for one position.

        ATR-scaled when enabled and the position carries an entry ATR, clamped
        to [atr_stop_min_pct, atr_stop_max_pct]; otherwise the flat
        stop_loss_pct. Keeps old positions (no entry_atr) on their original
        behavior so migration is seamless.
        """
        if (self.atr_stop_enabled and pos.entry_atr
                and pos.entry_price > 0):
            raw = self.atr_stop_multiple * pos.entry_atr / pos.entry_price
            return max(self.atr_stop_min_pct, min(self.atr_stop_max_pct, raw))
        return self.stop_loss_pct

    def _extreme_loss_floor_pct(self, pos: "Position") -> float:
        """P&L (in %) at or below which a loss is too large to be taken at
        face value: five times the position's stop."""
        return -self._effective_stop_pct(pos) * 100 * 5

    def _extreme_alert(self, ticker: str, timestamp: str, outcome: str,
                       subject: str, message: str) -> None:
        """Alert once per ticker, day and outcome; print every time.

        The outcomes of a day are remembered as a set, not as the last one:
        the data can be readable on one check and not on the next for hours,
        and each flip would otherwise alert again on both channels.
        """
        today = timestamp[:10]
        day, seen = self._extreme_alerted.get(ticker, ("", set()))
        if day != today:
            seen = set()
        if outcome in seen:
            print(f"{ticker}: loss beyond five times the stop, {outcome} "
                  f"(alerted earlier today)")
            return
        seen.add(outcome)
        self._extreme_alerted[ticker] = (today, seen)
        self._alert_live(subject, message + " (No repeat of this alert today.)")

    def _resolve_extreme_loss(self, ticker: str, pos: "Position", price: float,
                              timestamp: str) -> str:
        """Decide what a loss beyond five times the stop is.

        Returns "adjusted" (a corporate action was found and applied, and the
        loss is ordinary again), "exit" (a real loss: the stop applies) or
        "hold" (it may be a split, or nobody can tell right now: no exit of
        any kind for this position on this check).

        Two sources, and a real loss needs both to say so:
        - the corporate-actions data, asked fresh. It is where the ratio to
          apply comes from. It can lag on the day itself, and it is the same
          provider whose adjusted prices may have caused the question;
        - with a live broker, the share count there. A different count means
          the ledger and the broker disagree about the position, a split
          being the usual reason. The same count proves less: on the ex-date
          of a TSE split the price is already divided, while the new shares
          are credited on the effective date, two business days later, and
          when a broker starts to show them is up to the broker.
        So "no split in the data, same share count" is also what a split looks
        like on its first day when the data is late. On the day such a loss is
        first seen the answer is therefore always "hold": the alert says that
        it is probably real and can be sold by hand. From the next trading day
        on, the same two answers mean "exit".
        Without a broker the data alone decides, by the same first-day rule,
        so that a paper ledger behaves as the live one would.

        "hold" alerts, once per ticker, day and reason, and is asked again on
        the next check. It is the answer whenever something is missing,
        because the two mistakes are not equal: an exit on a split sells real
        shares at half price and leaves the shares credited later in no
        ledger; a hold on a real loss is known to a human within the minute.
        """
        if self.orders_on_hold:
            # Nothing is sent while the ledger is unconfirmed, and nothing is
            # asked of the broker either. _sell says why, once a day.
            return "exit"

        today = timestamp[:10]
        if pos.extreme_loss_first_seen is None:
            pos.extreme_loss_first_seen = today
        first_day = pos.extreme_loss_first_seen == today
        loss = f"{pos.pnl_pct(price):.1f}%"
        floor = f"{self._extreme_loss_floor_pct(pos):.0f}%"
        found = None            # None: not known. dict: the data answered.
        if self._corp_action_lookup is not None:
            try:
                found = self._corp_action_lookup(ticker, pos.last_adjusted_at)
            except Exception as e:
                print(f"Corporate-actions lookup for {ticker} failed: {e}")
        if found and (found.get("splits") or found.get("dividends")):
            applied = self.apply_corporate_actions({ticker: found})
            if applied and pos.pnl_pct(price) > self._extreme_loss_floor_pct(pos):
                what = "; ".join(f"{a['reason']} on {a['timestamp'][:10]}" for a in applied)
                self._extreme_alert(
                    ticker, timestamp, "adjusted",
                    f"Corporate action applied: {ticker}",
                    f"{ticker} looked like a {loss} loss (beyond {floor}, five "
                    f"times its stop). The corporate-actions data explains it: "
                    f"{what}. The ledger is adjusted: entry {pos.entry_price:.2f}, "
                    f"{pos.shares} shares, now at {pos.pnl_pct(price):+.1f}%. "
                    f"No exit was triggered by it.")
                pos.extreme_loss_first_seen = None
                return "adjusted"
            loss = f"{pos.pnl_pct(price):.1f}%"     # still beyond the floor

        if found is None:
            data_says = "the corporate-actions data could not be read"
        else:
            data_says = "the corporate-actions data shows no split to apply"

        held = pos.shares
        broker_says = ""
        if self.live_broker is not None:
            try:
                held = self._broker_shares(ticker, want=pos.shares)
            except Exception as e:
                held = None
                broker_says = f"the broker's share count could not be read ({e})"
            else:
                if held == pos.shares:
                    broker_says = f"the broker holds {held} shares, as the ledger does"
                else:
                    broker_says = (f"the broker holds {held} shares, the ledger "
                                   f"{pos.shares}")

        evidence = data_says + (f"; {broker_says}" if broker_says else "")
        looks_real = found is not None and held == pos.shares
        if looks_real and not first_day:
            self._extreme_alert(
                ticker, timestamp, "exit",
                f"Gap through the stop: {ticker}",
                f"{ticker} is at {loss}, beyond {floor} (five times its stop of "
                f"{self._effective_stop_pct(pos) * 100:.1f}%). It is a real loss: "
                f"{evidence}, on a later day than the one it was first seen. A "
                f"stop-loss exit is due; the order goes out as soon as orders "
                f"can be sent.")
            return "exit"

        if looks_real:
            self._extreme_alert(
                ticker, timestamp, "hold:first-day",
                f"Exit WITHHELD today, probably a real loss: {ticker}",
                f"{ticker} is at {loss}, beyond {floor} (five times its stop). "
                f"It is probably a real loss: {evidence}. But on the first day "
                f"that is also what a split looks like while its data is late, "
                f"so no exit of any kind is sent for it today. Sell by hand if "
                f"it is real. From the next trading day on it is sold "
                f"automatically if the data still shows no split.")
            return "hold"

        reason = ("unreadable" if found is None else "no-split") + (
            "" if self.live_broker is None else
            "|broker-unreadable" if held is None else
            "|count-differs" if held != pos.shares else "|count-same")
        self._extreme_alert(
            ticker, timestamp, f"hold:{reason}",
            f"Exit WITHHELD, possible split: {ticker}",
            f"{ticker} is at {loss}, beyond {floor} (five times its stop). No "
            f"exit of any kind is sent for it, because this cannot be told "
            f"apart from a split the ledger does not know yet: {evidence}. If "
            f"it is a real loss, sell by hand. If it is a split, the ledger "
            f"adjusts itself once the data shows it; this is checked again on "
            f"every pass.")
        return "hold"

    def check_stop_loss_take_profit(
        self, prices: Dict[str, float], timestamp: str
    ) -> List[dict]:
        """Check all open positions for stop loss / take profit triggers.

        Args:
            prices: Dict of ticker -> current price
            timestamp: Current timestamp string

        Returns:
            List of actions taken
        """
        actions = []
        tickers_to_close = []
        now = self._parse_timestamp(timestamp)

        for ticker, pos in self.positions.items():
            price = prices.get(ticker)
            if price is None:
                continue

            # Update high-water mark for trailing stop.
            if price > pos.high_water_mark:
                pos.high_water_mark = price

            pnl_pct = pos.pnl_pct(price)

            # A loss beyond five times the stop is either a split the ledger
            # does not know yet (2:1 shows as -50% until entry_price is
            # divided by the ratio) or a real gap through the stop. Selling
            # on the first is a fake stop-out at post-split prices and share
            # counts; not selling on the second leaves the position without
            # any exit. This used to skip the position on every check, with
            # a log line only, time exit included, for as long as the loss
            # stayed beyond the floor. Now it finds out which one it is.
            stop_pct = self._effective_stop_pct(pos)
            if pnl_pct > self._extreme_loss_floor_pct(pos):
                pos.extreme_loss_first_seen = None
            else:
                verdict = self._resolve_extreme_loss(ticker, pos, price, timestamp)
                if verdict == "hold":
                    continue
                # "adjusted": a corporate action was applied and the loss is
                # ordinary again. "exit": it is real. Either way the normal
                # checks decide, on the numbers as they are now.
                if price > pos.high_water_mark:
                    pos.high_water_mark = price
                pnl_pct = pos.pnl_pct(price)
                stop_pct = self._effective_stop_pct(pos)

            if pnl_pct <= -stop_pct * 100:
                tickers_to_close.append((ticker, price, "stop_loss"))
            elif pnl_pct >= self.take_profit_pct * 100:
                tickers_to_close.append((ticker, price, "take_profit"))
            elif self.trailing_stop_enabled and pos.high_water_mark >= (
                pos.entry_price * (1 + self.trailing_stop_activate_pct)
            ):
                # Arming latches off the high-water mark, not the current P&L.
                # Gating on the current P&L meant the position had to STILL be
                # up activate_pct at the moment it was already distance_pct
                # below its high — so the trailing stop could only ever fire
                # once the peak passed (1+activate)/(1-distance), ~+8.2% at the
                # 5%/3% defaults. Anything that peaked between +5% and +8.2%
                # was never protected and rode the whole gain back down.
                trailing_floor = pos.high_water_mark * (1 - self.trailing_stop_distance_pct)
                if price < trailing_floor:
                    tickers_to_close.append((ticker, price, "trailing_stop"))
                    continue
            if self.max_hold_days > 0 and now is not None:
                entry_dt = self._parse_timestamp(pos.entry_date)
                if entry_dt is not None:
                    held_days = (now - entry_dt).days
                    if held_days >= self.max_hold_days:
                        # Avoid duplicate close entries.
                        if not any(t[0] == ticker for t in tickers_to_close):
                            tickers_to_close.append(
                                (ticker, price, f"time_exit_{held_days}d")
                            )

        for ticker, price, reason in tickers_to_close:
            try:
                action = self._sell(ticker, price, reason, timestamp)
            except Exception as e:  # noqa: BLE001
                # One position's failure must not keep the exits behind it
                # from going out, nor the ones already made from being
                # announced: the caller gets `actions` only on return.
                self._report_sell_error(ticker, reason, e, timestamp)
                continue
            if action:
                actions.append(action)

        # Not only when something was sold: a high-water mark raised above is
        # ledger state too. It used to reach the disk only with the next
        # signal or snapshot, so a restart in between armed the trailing stop
        # from a stale, lower high. _save skips the write when nothing moved.
        # A failed save is not raised (see _save_soft): the sales above
        # happened, and the caller has to announce them.
        self._save_soft()

        return actions

    def _commission(self, value: float) -> float:
        """Commission for one order of `value` (rate with a per-order floor)."""
        if value <= 0:
            return 0.0
        return max(value * self.commission_rate, self.commission_min)

    def _live_buy_budget(self, read_orders: bool = True, extra_cash: float = 0.0) -> float:
        """Cash a new live BUY can use: the lower of local cash and what the
        broker will actually let us spend.

        Local cash can sit above the broker's spendable cash. It credits JP
        dividends at the ex-date while IBKR pays them ~2-3 months later, and
        an order still working at the broker (e.g. queued over the TSE lunch
        break) is booked locally at the signal price while IBKR reserves it at
        its market-order price cap (~+5%). Either gap let a BUY pass the local
        check and then bounce at the broker (2317.T, 2026-12-01). Fail-open to
        local cash if the broker can't be queried.

        Local cash is not debited for a BUY until it fills, so the unfilled
        remainder of every working BUY is held back from it here.

        For the check a rotation makes before it sells:
        - `extra_cash`, the proceeds the sale is expected to bring, is added
          to the ledger's cash and NOT to the broker's figure. Whether the
          broker's available funds show the proceeds of a sale at once has
          not been observed on the account; if they lag, the BUY after the
          sale is measured against funds without them. So the broker's
          funds must cover the BUY as they stand.
        - read_orders=False leaves the broker's order list unread and holds
          the tracked BUYs back from the broker's figure instead: the order
          list allows one request per 5 s, and _buy reads it seconds later.
        """
        buffer = 1 + self.live_buy_price_buffer_pct
        held_back = sum(
            (o["shares"] - o.get("filled", 0)) * o.get("signal_price", 0) * buffer
            for o in self.pending_orders.values() if o.get("side") == "BUY")
        cash = (self.cash + extra_cash if extra_cash else self.cash) - held_back
        try:
            available = self.live_broker.get_account_summary().get("AvailableFunds")
            available = float(available)
        except Exception as e:
            print(f"Live BUY budget: broker AvailableFunds unavailable ({e}); using local cash")
            return cash
        if not read_orders:
            return min(cash, available - held_back)
        try:
            orders = self.live_broker.get_orders() or []
        except Exception as e:
            print(f"Live BUY budget: broker orders unavailable ({e}); ignoring working orders")
            orders = []
        reserved = 0.0
        for o in orders:
            if (o.get("side") or "").upper() != "BUY":
                continue
            if (o.get("status") or "").lower() not in _BROKER_WORKING_STATUSES:
                continue
            ticker = o.get("ticker", "")
            pos = self.positions.get(ticker)
            # A BUY with no fill yet has no position; price it off the signal.
            ref_price = pos.entry_price if pos is not None else (
                self.pending_orders.get(ticker) or {}).get("signal_price")
            remaining = int(o.get("remaining") or 0)
            if not ref_price or remaining <= 0:
                continue  # not ours / nothing left — can't price it
            reserved += remaining * ref_price * buffer
        if reserved > 0:
            # Whether the broker's available funds already have a working
            # order taken off is not known (issue #81): this line is there
            # to tell, the first time a BUY works while another is sized.
            print(f"Live BUY budget: ¥{reserved:,.0f} held back from the broker's "
                  f"available funds ¥{available:,.0f} for BUY order(s) working there; "
                  f"ledger side ¥{cash:,.0f}")
        return min(cash, available - reserved)

    def _buy_plan(self, ticker: str, price: float, timestamp: str,
                  extra_cash: float = 0.0, quiet: bool = False,
                  read_orders: bool = True):
        """What a BUY of `ticker` at `price` would be: (shares, cost,
        commission), or the code (see BUY_OUTCOMES) of the reason it would
        not be sent. Sends nothing and leaves the ledger as it is.

        _buy sends what this returns. A rotation asks it first with
        `extra_cash`, the proceeds of the sale it is about to make (counted
        on top of the ledger's cash; see _live_buy_budget for the broker's
        side), `quiet` (no log line: no BUY is being skipped yet) and
        `read_orders=False`.
        """
        if self.reentry_cooldown_days > 0:
            last = self.last_exit.get(ticker)
            if last:
                last_dt = self._parse_timestamp(last)
                now_dt = self._parse_timestamp(timestamp)
                if last_dt and now_dt:
                    days_since = (now_dt - last_dt).total_seconds() / 86400
                    if days_since < self.reentry_cooldown_days:
                        return "cooldown"

        today = timestamp[:10]
        if self._buy_rejected_on.get(ticker) == today:
            return "refused_today"

        cash = self.cash + extra_cash if extra_cash else self.cash
        position_value = min(
            self.initial_capital * self.position_size_pct,
            cash,
        )

        lot = self.shares_per_lot
        shares = max(lot, int(position_value / price / lot) * lot)
        cap = self._position_cap()
        if cap is not None:
            if price * lot > cap:
                if not quiet:
                    print(f"BUY {ticker} skipped: one lot ({lot} @ {price:,.2f} = "
                          f"{price * lot:,.0f}) exceeds max_position_pct "
                          f"{self.max_position_pct:.0%} of capital ({cap:,.0f})")
                return "position_cap"
            # Whole lots that fit the cap; at least one (checked above). The
            # epsilon keeps a lot costing exactly the cap from rounding to 0.
            max_lots = max(1, int(cap / (price * lot) + 1e-9))
            shares = min(shares, max_lots * lot)
        cost = price * shares
        commission = self._commission(cost)

        if cost + commission > cash:
            return "cash"

        # Only submit live orders that survive the price buffer (see
        # live_buy_price_buffer_pct in __init__). Shrink to what fits at the
        # padded price; below one lot there is nothing valid to submit
        # (TSE trades in 100-share units — the broker's "suggestedSize: 99"
        # is not actionable), so skip quietly and wait for more cash or a
        # cheaper candidate. No alert: nothing was sent to the broker.
        if self.live_broker is not None:
            budget = self._live_buy_budget(read_orders, extra_cash)
            padded_price = price * (1 + self.live_buy_price_buffer_pct)
            affordable = int(
                budget / (padded_price * (1 + self.commission_rate)) / lot
            ) * lot
            if affordable < shares:
                if affordable < lot:
                    if not quiet:
                        print(f"Live BUY {ticker}: skipped — {shares} shares @¥{price:,.2f} "
                              f"won't fit cash ¥{budget:,.2f} with "
                              f"{self.live_buy_price_buffer_pct:.0%} price buffer")
                    return "cash_buffer"
                if not quiet:
                    print(f"Live BUY {ticker}: downsized {shares} → {affordable} shares "
                          f"to fit cash ¥{budget:,.2f} with "
                          f"{self.live_buy_price_buffer_pct:.0%} price buffer")
                shares = affordable
                cost = price * shares
                commission = self._commission(cost)
        return shares, cost, commission

    def _buy(self, ticker: str, name: str, price: float, score: int,
             reasons: List[str], timestamp: str,
             atr: Optional[float] = None) -> Optional[dict]:
        """Execute a virtual buy.

        Position size = initial_capital * position_size_pct (not remaining cash),
        so each of `max_positions` slots gets the same intended budget regardless
        of how many other slots are already filled. Falls back to remaining cash
        as a hard ceiling if commissions have eaten too much.

        Refuses to re-buy a ticker within `reentry_cooldown_days` of its last
        exit, to prevent take-profit / trailing-stop exits from immediately
        re-opening the same position.

        Live: only the shares the broker reports filled are booked; an
        unfilled remainder is tracked in pending_orders and booked by
        poll_pending_orders when it fills.
        """
        if self._held_back("BUY", ticker):
            self.buy_outcome = "ledger_not_ready"
            return None
        if self.save_failing:
            # Try again first, so that buying resumes with the first signal
            # after the disk works again.
            try:
                self._save()
            except Exception as e:  # noqa: BLE001 - whatever keeps it from saving
                print(f"BUY {ticker} not sent: the ledger cannot be saved "
                      f"({type(e).__name__}: {e}), and a position that is not "
                      f"on disk is lost on a restart")
                self.buy_outcome = "ledger_not_ready"
                return None
        if ticker in self.pending_orders:
            order = self.pending_orders[ticker]
            print(f"BUY {ticker} not sent: {order.get('side')} order "
                  f"{order.get('order_id')} still working at the broker")
            self.buy_outcome = "order_tracked"
            return None

        plan = self._buy_plan(ticker, price, timestamp)
        if isinstance(plan, str):
            self.buy_outcome = plan
            return None
        shares, cost, commission = plan
        today = timestamp[:10]

        # Live order routing — submit before mutating local state. If the
        # broker rejects, we abort the local update so paper state stays
        # consistent with the broker.
        if self.live_broker is not None:
            if self._order_blocked("BUY", ticker):
                self.buy_outcome = "not_sent"
                return None
            try:
                order_result = self.live_broker.place_order(
                    ticker=ticker, side="BUY", shares=shares, order_type="MKT",
                )
            except OrderOutcomeUnknown as e:
                # Not "rejected": the order may be at the broker. Untracked,
                # its fill would be shares the ledger does not know, without
                # a stop.
                self._track_unconfirmed(
                    "BUY", ticker, shares, price, e, timestamp,
                    {"name": name, "score": score, "reasons": reasons, "atr": atr})
                print(f"Live BUY not confirmed for {ticker}: {e}")
                self._alert_live(
                    f"Live BUY not confirmed: {ticker}",
                    f"BUY {shares} {ticker}: the broker did not answer, so the "
                    f"order may or may not be there ({e}). {self._looking_note(ticker)}",
                    echo=False)
                self.buy_outcome = "unconfirmed"
                return None
            except Exception as e:
                print(f"Live BUY rejected for {ticker}: {e} — not retrying today")
                self._buy_rejected_on[ticker] = today
                self._alert_order_failure(
                    "BUY", ticker, f"{e}\n(no further {ticker} BUY attempts today)")
                self.buy_outcome = "refused"
                return None
            meta = {"name": name, "score": score, "reasons": reasons, "atr": atr}
            if not _broker_status_ok(order_result.get("status", "")):
                status = order_result.get("status")
                print(f"Live BUY {status} for {ticker} — local state not updated; "
                      f"not retrying today")
                self._buy_rejected_on[ticker] = today
                # A reject normally has no fills; book any that are reported
                # so the ledger never misses shares the broker holds.
                self._apply_live_order_result(
                    "BUY", ticker, shares, price, order_result, timestamp, meta)
                self._alert_order_failure(
                    "BUY", ticker,
                    f"status={status}\n(no further {ticker} BUY attempts today)")
                self.buy_outcome = "refused"
                return None
            trade = self._apply_live_order_result(
                "BUY", ticker, shares, price, order_result, timestamp, meta)
            # No trade: the broker accepted the order and nothing has filled.
            self.buy_outcome = "bought" if trade else "order_working"
            return trade

        trade = self._book_buy(ticker, name, price, shares, score, reasons, atr,
                               timestamp, commission)
        self.buy_outcome = "bought"
        return trade

    def _book_buy(self, ticker: str, name: str, price: float, shares: int,
                  score: int, reasons: List[str], atr: Optional[float],
                  timestamp: str, commission: float,
                  live: bool = False) -> dict:
        """Book `shares` bought at `price`: debit cash, open the position or
        add to it (a later fill of a partially filled live BUY), log it."""
        cost = price * shares
        if live and cost + commission > self.cash:
            # Slippage above the signal price can push the actual cost above
            # the pre-check budget. Going slightly negative is harmless
            # arithmetically but breaks the invariant that cash >= 0, which
            # downstream reporting and reconcile rely on.
            print(f"Live BUY {ticker}: fill cost ¥{cost + commission:,.2f} "
                  f"exceeds cash ¥{self.cash:,.2f} after slippage — "
                  f"recording position but cash will go negative; reconcile to true up")
        self.cash -= cost + commission
        pos = self.positions.get(ticker)
        if pos is None:
            self.positions[ticker] = Position(
                ticker=ticker, name=name, entry_price=price,
                shares=shares, entry_date=timestamp,
                signal_score=score, reasons=reasons,
                entry_atr=atr,
            )
        else:
            total = pos.shares + shares
            pos.entry_price = (pos.entry_price * pos.shares + price * shares) / total
            pos.shares = total
            pos.high_water_mark = max(pos.high_water_mark, pos.entry_price)

        trade = {
            "action": "BUY",
            "ticker": ticker,
            "name": name,
            "price": price,
            "shares": shares,
            "cost": cost + commission,
            "score": score,
            "reasons": reasons,
            "timestamp": timestamp,
        }
        self.trade_log.append(trade)
        return trade

    def _sell(self, ticker: str, price: float, reason: str,
              timestamp: str) -> Optional[dict]:
        """Execute a virtual sell.

        Live: only the shares the broker reports filled are booked; an
        unfilled remainder stays an open position, its order is tracked in
        pending_orders, and no new SELL is sent for the ticker until that
        order is filled or ends (see poll_pending_orders).
        """
        pos = self.positions.get(ticker)
        if not pos:
            return None
        if self._held_back("SELL", ticker, reason, timestamp):
            return None
        order = self.pending_orders.get(ticker)
        if order is not None:
            if order.get("side") != "BUY" or self.live_broker is None:
                print(f"SELL {ticker} ({reason}) not sent: {order.get('side')} order "
                      f"{order.get('order_id') or '(not confirmed yet)'} still "
                      f"working at the broker")
                return None
            # The rest of a partly filled BUY is still working: an exit wins
            # over finishing the entry, so cancel it and sell once it has ended.
            if not self._cancel_working_buy(ticker, order, reason, timestamp):
                return None
            pos = self.positions.get(ticker)
            if not pos:
                return None

        # Live order routing — same pattern as _buy.
        if self.live_broker is not None:
            # Fail closed when the broker does not report the position: keep
            # it and alert. This used to delete it locally without sending an
            # order ("local-only close", meant for positions opened before
            # the broker was wired in) — on a stale or empty positions reply
            # a stop-loss became a bookkeeping-only close and the shares
            # stayed at the broker, untracked and unprotected.
            resend = self._resend.get(ticker)
            if resend and not self._resend_holds(resend, timestamp):
                del self._resend[ticker]        # too old: an order of its own
                resend = None
            try:
                held = (self._uncached_shares(ticker) if resend
                        else self._broker_shares(ticker, want=pos.shares))
            except Exception as e:
                # An order that would not be sent anyway (read-only broker,
                # market closed) has not failed: no alert for it.
                if self._order_blocked("SELL", ticker):
                    return None
                # Not sent, and this used to be a log line only: a stop that
                # was due stayed open for as long as the positions endpoint
                # failed, and nobody was told.
                self._alert_sell_failure(
                    ticker, reason, "positions",
                    f"the broker's positions could not be read, so no order "
                    f"was sent ({type(e).__name__}: {e})", timestamp)
                return None
            if held <= 0:
                self._alert_not_held(ticker, pos.shares, reason, timestamp,
                                     replacement=bool(resend))
                return None
            # Never sell more than the broker holds: the excess would be
            # rejected (and re-alerted every cycle) or, with the precautionary
            # prompt auto-confirmed, open a short. Ledger and broker disagree
            # after partial fills, manual trades and unapplied corporate
            # actions (e.g. a share consolidation).
            qty = min(pos.shares, held)
            if held != pos.shares:
                self._alert_qty_mismatch(ticker, pos.shares, held, qty, reason, timestamp)
            if self._order_blocked("SELL", ticker):
                return None
            # Sent again under the client order id of the order it replaces:
            # if that one is at the broker after all, the broker refuses a
            # second order with its id instead of working both.
            again = {"coid": resend["coid"]} if resend and resend.get("coid") else {}
            # What the tracked order keeps. Under a reused client order id
            # its executions cannot be told from the first order's by that
            # id (_book_unseen_fills).
            kept = {"reason": reason, "coid_shared": True} if again else {"reason": reason}
            try:
                order_result = self.live_broker.place_order(
                    ticker=ticker, side="SELL", shares=qty, order_type="MKT",
                    **again,
                )
            except OrderOutcomeUnknown as e:
                self._resend.pop(ticker, None)
                # The broker refused a second order under the id of the one
                # this replaces: the id is taken, so that order reached it.
                twin = bool(again) and getattr(e, "exists", False)
                first = (resend or {}).get("first") if twin else None
                if first:
                    # The id has been used for that one order only, so it is
                    # that order that is tracked from here on, with its own
                    # size: its row and its executions are then read against
                    # the right numbers (the replacement was sized for what
                    # the broker held when it was sent, which is less once
                    # the first order has filled in part).
                    self._track_unconfirmed(
                        "SELL", ticker, first["shares"], first["signal_price"],
                        e, timestamp, {"reason": reason})
                else:
                    # Not "not sent": the order may be at the broker, and
                    # sending it again on the next check put a second SELL
                    # beside it.
                    self._track_unconfirmed(
                        "SELL", ticker, qty, price, e, timestamp, kept)
                if twin:
                    # A taken id does not say the order is working: the
                    # broker keeps an id taken after its order has ended
                    # (seen 2026-12-22). What became of it is read from the
                    # order list and the executions (_resolve_unconfirmed).
                    title = f"Live SELL reached the broker, looking for it: {ticker}"
                    self._alert_sell_failure(
                        ticker, reason, "exists",
                        f"the broker refused a second order under the client "
                        f"order id of the SELL whose reply was lost: that id is "
                        f"taken, so the first order reached the broker ({e}). "
                        f"It may be working, filled or ended. It is looked for "
                        f"in the order list and the executions on the next "
                        f"checks; if "
                        f"{max(_TAKEN_ID_MIN_LOOKS, self.unconfirmed_order_checks)} "
                        f"look(s) show it neither working nor filled, it has "
                        f"ended, and a new SELL is sent under a new id",
                        timestamp, subject=title, kind_subject=title, retried=False)
                    return None
                self._alert_sell_failure(
                    ticker, reason, "unconfirmed",
                    f"the broker did not answer, so the order may or may not "
                    f"be there ({e}). {self._looking_note(ticker)}",
                    timestamp, subject=f"Live SELL not confirmed: {ticker}",
                    retried=False)
                return None
            except Exception as e:
                self._replacement_refused(resend)
                self._alert_sell_failure(
                    ticker, reason, "order",
                    f"the broker did not confirm the order "
                    f"({type(e).__name__}: {e})",
                    timestamp)
                return None
            if not _broker_status_ok(order_result.get("status", "")):
                self._replacement_refused(resend)
                status = order_result.get("status")
                self._apply_live_order_result(
                    "SELL", ticker, qty, price, order_result, timestamp, kept)
                self._alert_sell_failure(
                    ticker, reason, "order",
                    f"the broker answered status={status}", timestamp)
                return None
            self._resend.pop(ticker, None)       # the broker took this one
            return self._apply_live_order_result(
                "SELL", ticker, qty, price, order_result, timestamp, kept)

        return self._book_sell(ticker, price, pos.shares, reason, timestamp,
                               self._commission(price * pos.shares))

    def _broker_shares(self, ticker: str, want: int = 1) -> int:
        """Shares of `ticker` the broker reports. Raises if it can't be read.

        The default positions read is cached at IBKR (stale or empty right
        after a fill), so when it shows fewer than `want` shares the ticker
        is re-read uncached (get_position_shares) and the larger of the two
        counts is used — a short or unparseable uncached reply can then
        never shrink what the cached read already showed.
        """
        rows = self.live_broker.get_positions() or []
        held = sum(int(p.get("shares") or 0) for p in rows if p.get("ticker") == ticker)
        if held >= want:
            return held
        fresh = getattr(self.live_broker, "get_position_shares", None)
        if callable(fresh):
            try:
                return max(held, int(fresh(ticker)))
            except Exception as e:
                print(f"Uncached broker position read for {ticker} failed: {e}")
        return held

    def _resend_holds(self, resend: dict, timestamp: str) -> bool:
        """Whether the next SELL is still the replacement this entry
        describes. On the day it was made, always. After that only an
        entry with a client order id, and only until a whole trading day
        has passed since its own: the order it stands for may have reached
        the broker after the close and be held for the next session, and
        only a SELL under its id is refused by the broker if so. Once that
        session is over, so is the order (every order is sent with TIF
        DAY), and a SELL under its id would only risk a refusal for an id
        that is still taken: minutes lost on a stop, for nothing.

        An entry without an id says that the order under it has ended; the
        day after, nothing of it is left to mind. Never more than
        _RESEND_KEEP_DAYS, and not when a date cannot be read."""
        day, today = resend.get("day"), timestamp[:10]
        if day == today:
            return True
        if not resend.get("coid"):
            return False
        try:
            made = datetime.strptime(str(day), "%Y-%m-%d").date()
            now = datetime.strptime(today, "%Y-%m-%d").date()
        except ValueError:
            return False
        age = (now - made).days
        if not 0 <= age <= _RESEND_KEEP_DAYS:
            return False
        return not any(self._is_trading_day(made + timedelta(days=n))
                       for n in range(1, age))

    def _is_trading_day(self, day) -> bool:
        """Whether the exchange is open on `day` (a date): the monitor's
        calendar if it gave one and it answers, a weekday otherwise."""
        if self._trading_day is not None:
            try:
                return bool(self._trading_day(day))
            except Exception as e:  # noqa: BLE001 - a calendar must not stop a SELL
                print(f"Trading calendar failed for {day} ({e}); weekdays assumed")
        return day.weekday() < 5

    def _market_closed(self) -> bool:
        """True while the monitor's order gate holds every order back: at
        night, on a weekend or a holiday. False without a gate, and when
        the gate cannot say (it raises): orders are sent then too
        (_order_blocked)."""
        if self._order_gate is None:
            return False
        try:
            return bool(self._order_gate("SELL"))
        except Exception:  # noqa: BLE001
            return False

    def _replace_with_next_sell(self, ticker: str, order: dict, timestamp: str) -> bool:
        """A SELL is given up without a fill and without having been seen
        to end: make the next SELL for the ticker its replacement
        (_resend). True if that was done. For a SELL whose reply was lost
        (`unconfirmed`), and for one that was answered and has a client
        order id to send the replacement under: given up because the
        order list could not be read, it may be working all the same.

        `first` is what the order was, for the case that the broker
        refuses the replacement as a twin: then it is this order that is
        at the broker. Not when it was itself sent under the id of
        another: the refusal would not say which of the two is there."""
        if (order.get("side") != "SELL" or order.get("filled")
                or not (order.get("unconfirmed") or order.get("coid"))):
            return False
        first = None
        if order.get("coid") and not order.get("coid_shared"):
            first = {"shares": order["shares"], "signal_price": order["signal_price"]}
        self._resend[ticker] = {"coid": order.get("coid") or "", "day": timestamp[:10],
                                "first": first}
        return True

    @staticmethod
    def _replacement_refused(resend: Optional[dict]) -> None:
        """The broker refused a replacement SELL for a reason of its own.
        The next attempt is still a replacement (the position is read
        uncached), but under a new client order id: a refused id may stay
        registered, and every later attempt under it would be refused as a
        twin."""
        if resend:
            resend["coid"] = ""
            resend["first"] = None

    def _uncached_shares(self, ticker: str) -> int:
        """Shares of `ticker` at the broker by the uncached read only.
        Raises if it cannot be made.

        For a SELL that replaces an order whose reply was lost. _broker_shares
        is built not to sell too little (the larger of the cached and the
        uncached count); here the question is whether the first order filled
        unseen, and the cached read can still show the shares minutes after
        they were sold. An adapter without an uncached read has no such
        cache to distrust.
        """
        fresh = getattr(self.live_broker, "get_position_shares", None)
        if not callable(fresh):
            return self._broker_shares(ticker)
        return int(fresh(ticker))

    def _alert_qty_mismatch(self, ticker: str, local: int, held: int, qty: int,
                            reason: str, timestamp: str) -> None:
        """Alert (once per ticker per day) that ledger and broker share
        counts differ for a position being sold."""
        today = timestamp[:10]
        if held < local:
            effect = (f"selling {qty} (all the broker holds); the ledger keeps "
                      f"{local - qty} the broker does not report")
        else:
            effect = (f"selling the ledger's {qty}; {held - qty} more stay at "
                      f"the broker, untracked")
        print(f"Live SELL {ticker} ({reason}): ledger {local} vs broker {held} — {effect}")
        if self._qty_mismatch_alerted.get(ticker) == today:
            return
        self._qty_mismatch_alerted[ticker] = today
        self._alert_live(
            f"Live SELL share mismatch: {ticker}",
            f"{reason} SELL for {ticker}: ledger holds {local} shares, broker "
            f"reports {held} — {effect}. Check reconcile. "
            f"(No repeat of this alert today.)")

    def _alert_not_held(self, ticker: str, shares: int, reason: str,
                        timestamp: str, replacement: bool = False) -> None:
        """Alert (once per ticker per day) that a SELL was not sent because
        the broker does not report the position the ledger holds.
        `replacement`: the SELL would have replaced one whose reply was
        lost, which is then the likely reason the shares are gone."""
        today = timestamp[:10]
        print(f"Live SELL {ticker} ({reason}) not sent: broker reports no position "
              f"(ledger holds {shares}); local position kept")
        if self._not_held_alerted.get(ticker) == today:
            return
        self._not_held_alerted[ticker] = today
        if replacement:
            self._alert_live(
                f"Live SELL blocked, not held at broker: {ticker}",
                f"{reason} SELL for {ticker} was NOT sent again: the ledger holds "
                f"{shares} shares but the broker reports none (uncached read). "
                f"This SELL was to replace one whose reply was lost and that "
                f"the broker's order list did not show: that first order has "
                f"most likely filled. Check today's orders and the position at "
                f"the broker; if the shares are sold, remove {ticker} from the "
                f"ledger by hand. (No repeat of this alert today.)")
            return
        self._alert_live(
            f"Live SELL blocked, not held at broker: {ticker}",
            f"{reason} SELL for {ticker} was NOT sent: the ledger holds {shares} "
            f"shares but the broker reports none (cached and uncached reads). "
            f"The local position is kept and re-checked every cycle. If the "
            f"shares are really gone, remove {ticker} from the ledger by hand; "
            f"if they are at the broker, check the position feed. "
            f"(No repeat of this alert today.)")

    def _book_sell(self, ticker: str, price: float, shares: int, reason: str,
                   timestamp: str, commission: float) -> Optional[dict]:
        """Book `shares` sold at `price`: credit cash, log realized P&L, and
        shrink or close the position."""
        pos = self.positions.get(ticker)
        if pos is None:
            return None
        shares = min(shares, pos.shares)
        proceeds = price * shares
        self.cash += proceeds - commission
        # Shares were sold: whatever kept the SELL from going through is over.
        self._resend.pop(ticker, None)
        streak = self._sell_failing.pop(ticker, None)
        if streak:
            print(f"Live SELL {ticker}: filled after {streak['failures']} "
                  f"failed attempt(s) since {streak['since']}")

        pnl = (price - pos.entry_price) * shares
        pnl_pct = pos.pnl_pct(price)

        trade = {
            "action": "SELL",
            "ticker": ticker,
            "name": pos.name,
            "price": price,
            "shares": shares,
            "proceeds": proceeds - commission,
            "entry_price": pos.entry_price,
            "pnl": pnl,
            "pnl_pct": pnl_pct,
            "reason": reason,
            "held_since": pos.entry_date,
            "timestamp": timestamp,
        }
        self.trade_log.append(trade)
        if shares >= pos.shares:
            del self.positions[ticker]
            self.last_exit[ticker] = timestamp
        else:
            pos.shares -= shares
        return trade

    # --- live working orders ---

    def _apply_live_order_result(self, side: str, ticker: str, ordered: int,
                                 signal_price: float, result: dict,
                                 timestamp: str, meta: dict) -> Optional[dict]:
        """Book what a just-placed live order has filled and track the rest.

        The broker accepting an order (Submitted / PreSubmitted) is not a
        fill: a MKT order sent in the lunch break, after the close or into a
        limit-down book sits unfilled. Booking it in full used to drop a SELL
        position the broker still held (no more stops on it) and credit cash
        that never arrived. Now only filled shares are booked, at the fill
        price; a remainder that is still working is kept in pending_orders.
        """
        order = {
            "order_id": str(result.get("order_id") or ""),
            "side": side,
            "shares": int(ordered),
            "filled": 0,
            "filled_value": 0.0,
            "signal_price": float(signal_price),
            "submitted_at": timestamp,
        }
        if result.get("coid"):
            # What its executions carry: the way to tell them if the order
            # can no longer be followed by its id (_executed).
            order["coid"] = str(result["coid"])
        order.update(meta)
        try:
            return self._book_order_reply(side, ticker, ordered, signal_price,
                                          result, timestamp, order)
        except Exception:
            self._keep_unbooked_order(side, ticker, ordered, result, order)
            raise

    def _keep_unbooked_order(self, side: str, ticker: str, ordered: int,
                             result: dict, order: dict) -> None:
        """Booking the broker's reply to a just-placed order raised. The
        order is at the broker, so it is tracked: the next check then asks
        for its status instead of sending it again. _book_fill advances the
        order's filled count before it books, so a later poll does not book
        the same fill twice. Never raises (the caller re-raises the error
        that brought it here)."""
        try:
            status = str(result.get("status") or "").lower()
            exists = order["order_id"] or status in _BROKER_WORKING_STATUSES
            if (exists and status not in _BROKER_TERMINAL_STATUSES
                    and order["filled"] < int(ordered)
                    and ticker not in self.pending_orders):
                self.pending_orders[ticker] = order
                print(f"Live {side} {ticker}: the broker's reply could not be "
                      f"booked; order {order['order_id'] or '(no id)'} is tracked "
                      f"so that it is not sent again")
            self._save_soft()
        except Exception as e:  # noqa: BLE001
            print(f"Live {side} {ticker}: the unbooked order could not be tracked ({e})")

    def _book_order_reply(self, side: str, ticker: str, ordered: int,
                          signal_price: float, result: dict, timestamp: str,
                          order: dict) -> Optional[dict]:
        """_apply_live_order_result without the safety net: read the reply,
        book what filled, track what is still working."""
        status = result.get("status") or ""
        filled = max(0, min(int(float(result.get("filled_shares") or 0)), int(ordered)))
        if status.lower() == "filled" and filled == 0:
            filled = int(ordered)  # Filled means fully filled (as in place_order)
        avg = float(result.get("avg_fill_price") or 0)
        if filled > 0 and avg <= 0:
            # Quantity known but no price (e.g. a Filled status whose reply
            # lacked average_price): never book a ¥0 price — that would zero
            # the stop/trailing math. Fall back to the signal.
            print(f"Live {side} {ticker}: fill price missing (status={status}); "
                  f"recording signal price ¥{signal_price:,.2f} — reconcile will reveal drift")
            avg = signal_price
        elif filled > 0 and abs(avg - signal_price) > 1e-9:
            print(f"Live {side} fill drift {ticker}: signal ¥{signal_price:,.2f} → "
                  f"fill ¥{avg:,.2f}")
        trade = self._book_fill(ticker, order, filled, avg * filled, timestamp)
        if filled < ordered:
            status_l = status.lower()
            # Track it if the broker gave any sign the order exists: an order
            # id, or an accepted status even without one. Untracked, the same
            # order would be sent again next cycle.
            still_working = (status_l not in _BROKER_TERMINAL_STATUSES
                             and (order["order_id"] or status_l in _BROKER_WORKING_STATUSES))
            if still_working:
                self.pending_orders[ticker] = order
                print(f"Live {side} {ticker}: {filled}/{ordered} filled (status={status}); "
                      f"order {order['order_id'] or '(no id)'} still working — the rest "
                      f"is booked when it fills, no new {ticker} order until then")
                if not order["order_id"]:
                    self._alert_live(
                        f"Live {side} order accepted without an order id: {ticker}",
                        f"Live {side} for {ticker} was accepted (status={status}, "
                        f"{filled}/{ordered} filled) but the reply carried no order "
                        f"id. It is tracked as working so it is not sent again, and "
                        f"its id is looked up in the broker's order list each cycle. "
                        f"Check the order at the broker.")
            elif filled > 0:
                print(f"Live {side} {ticker}: PARTIAL fill {filled}/{ordered} and the "
                      f"order ended (status={status}); booked the filled part only")
        # Save now: callers save only when a fill was booked, so a working
        # order left in memory was lost on a restart and the SELL re-sent.
        # Not raised if it fails: the order is at the broker either way, and
        # the trade has to reach the caller.
        self._save_soft()
        return trade

    def _book_fill(self, ticker: str, order: dict, cum_filled: int,
                   cum_value: float, timestamp: str) -> Optional[dict]:
        """Book the part of `order` filled since it was last booked.

        `cum_filled` / `cum_value` are the order's cumulative filled shares
        and their total value. Commission is charged per order, so each
        booking takes the increase of the order's commission.
        """
        new = cum_filled - order["filled"]
        if new <= 0:
            return None
        inc_value = cum_value - order["filled_value"]
        price = inc_value / new
        commission = (self._commission(cum_value)
                      - self._commission(order["filled_value"]))
        order["filled"] = cum_filled
        order["filled_value"] = cum_value
        if order["side"] == "BUY":
            return self._book_buy(
                ticker, order.get("name", ticker), price, new,
                order.get("score", 0), order.get("reasons", []), order.get("atr"),
                timestamp, commission, live=True)
        trade = self._book_sell(ticker, price, new, order.get("reason", ""),
                                timestamp, commission)
        if trade is None:
            self._alert_live(
                f"Live SELL fill for untracked position: {ticker}",
                f"Live SELL order {order['order_id']} for {ticker} filled {new} "
                f"shares but the ledger no longer holds {ticker}; nothing booked. "
                f"Check reconcile.")
        return trade

    def poll_pending_orders(self, timestamp: str) -> List[dict]:
        """Check working live orders and book any new fills.

        Returns the trades booked (BUY / SELL dicts, same shape as _buy /
        _sell). An order that ends (filled, cancelled, expired, rejected) is
        dropped from pending_orders; one that ends short of a full fill, or
        whose status cannot be read after its trading day, raises an alert.
        Orders are only cancelled by _cancel_working_buy (an exit on a
        position whose BUY is still working), never here.
        """
        if not self.pending_orders or self.live_broker is None:
            return []
        trades: List[dict] = []
        changed = False
        for ticker, order in list(self.pending_orders.items()):
            try:
                booked, order_changed = self._poll_order(ticker, order, timestamp)
            except Exception as e:  # noqa: BLE001
                # One order must not keep the others from being followed,
                # nor the exit check that runs after this poll from running.
                booked, order_changed = [], self._report_poll_error(ticker, order, e)
            trades.extend(booked)
            changed |= order_changed
        if changed:
            self._save_soft()
        return trades

    def _poll_order(self, ticker: str, order: dict, timestamp: str):
        """Poll one tracked order: book new fills, drop it once it has ended.
        Returns (trades booked, whether the ledger changed).

        An order ends when every share is booked (whatever the status string
        says — IBKR can lag behind its own fills), when the broker reports a
        terminal status, or — once its trading day is over — when the
        broker's order list no longer shows it working (_resolve_past_day).
        A single failed status read never ends it.

        While the status cannot be read, the order list is asked instead:
        an order that ended in another session has no status any more
        (the read answers "not found"), but a later session was seen to
        list one that had been cancelled (2026-12-22). A row that says the
        order ended without being filled in full (cancelled, rejected,
        inactive) ends it, with what the executions and the row say was
        filled. A filled order is left to the executions, which carry its
        price (_book_unseen_fills).
        """
        changed = False
        early: List[dict] = []           # booked from the broker's executions
        past_day = order["submitted_at"][:10] < timestamp[:10]   # read from the list below
        if not order.get("order_id"):
            # The list is read for it now: not once more in this poll, nor
            # within the gap (_listed_row).
            self._listed_at[ticker] = timestamp
            if order.get("unconfirmed"):
                if past_day and order.get("late") != timestamp[:10]:
                    # The first poll on a day after its own. It may have
                    # reached the broker after the close and be working
                    # now: it is looked for as on its own day, from the
                    # first look (_resolve_unconfirmed), before it is given
                    # up (_resolve_past_day).
                    order["late"] = timestamp[:10]
                    order["absent_checks"] = 0
                if self._resolve_unconfirmed(ticker, order, timestamp, early):
                    return [], True      # not at the broker: no longer tracked
                changed = True           # found, or one more look counted
            else:
                changed |= self._adopt_order_id(ticker, order)
        label = f"Live {order['side']} order {order.get('order_id') or '(no id)'} for {ticker}"
        st, err = {}, None
        if order.get("order_id"):
            try:
                st = self.live_broker.get_order_status(order["order_id"]) or {}
            except Exception as e:
                err = e
        else:
            err = "no order id"
        status = st.get("status") or ""
        listed = order.pop("listed", None)   # the row it was just found by, if so

        trade = None
        if status:
            try:
                cum = max(0, min(int(float(st.get("filled_shares") or 0)), order["shares"]))
                avg = float(st.get("avg_fill_price") or 0)
            except (TypeError, ValueError, OverflowError) as e:
                # Numbers that cannot be read are a failed read, not a reason
                # to stop following the order (or the orders after it).
                err, status = e, ""
        if (not status and order.get("order_id") and not order.get("unconfirmed")
                and (listed is not None or not past_day)):
            row = listed if listed is not None else self._listed_row(ticker, order, timestamp)
            row_status = (row or {}).get("status") or ""
            # (`exists`: such an order never gets its id from a reply. One
            # that was found by the code before this one has no `adopted`.)
            if (row_status.lower() == "inactive"
                    and (order.get("exists")
                         or (order.get("adopted") and order.get("coid_shared")))
                    and not order["filled"] and not self._row_filled(row)):
                # An Inactive row under an id that reads "not found" is
                # what a refused request leaves in the list. This one was
                # taken for the order while it showed another status, and
                # a request under its client order id may have been
                # refused. Not the order's end: it is looked for again,
                # with everything a look asks for. Only a row without a
                # fill, though: what a refusal leaves has none, so a fill
                # (booked through this id, or on the row) says that the
                # row is the order, and Inactive is then its end.
                print(f"{label}: the row it was found by is Inactive and its id cannot "
                      f"be read; it may be the row a refused request left. Looking for "
                      f"the order again")
                for key in ("adopted", "looked_at", "absent_alerted"):
                    order.pop(key, None)
                order.update(order_id="", unconfirmed=True, absent_checks=0)
                return early, True
            if row_status.lower() in _BROKER_TERMINAL_STATUSES - {"filled"}:
                # Its fills first from the executions, which carry the
                # price; the row then adds what they did not show.
                seen = self._book_unseen_fills(ticker, order, label, err, timestamp)
                if seen:
                    early.append(seen)
                    changed = True
                try:
                    cum = max(0, min(int(float(row.get("filled") or 0)), order["shares"]))
                    avg = float(row.get("avg_fill_price") or 0)
                except (TypeError, ValueError, OverflowError):
                    cum, avg = order["filled"], 0.0
                cum = max(cum, order["filled"])
                status = row_status
                print(f"{label}: status unavailable ({err or 'empty reply'}); the "
                      f"broker's order list shows it {status}")
        self._status_seen[ticker] = status
        if status:
            if status.lower() == "filled" and cum == 0:
                cum = order["shares"]  # Filled means fully filled (see place_order)
            before = order["filled"]
            trade = self._book_cumulative(ticker, order, cum, avg,
                                          status, label, timestamp)
            changed |= order["filled"] != before
        elif not order.get("unconfirmed") and self._executions_due(ticker, order, timestamp):
            # The status cannot be read (or the order has no id to ask by).
            # If it has filled, the executions show it, whichever session
            # it ended in. An order whose reply was lost has had its own
            # look above (_resolve_unconfirmed).
            before = order["filled"]
            trade = self._book_unseen_fills(ticker, order, label, err, timestamp)
            changed |= order["filled"] != before

        booked = early + ([trade] if trade else [])
        if order["filled"] >= order["shares"]:
            del self.pending_orders[ticker]
            return booked, True
        if status.lower() in _BROKER_TERMINAL_STATUSES:
            del self.pending_orders[ticker]
            self._alert_ended_short(ticker, order, label, status, timestamp)
            return booked, True
        if past_day:
            if not order.get("order_id") and self._market_closed():
                # No order can be sent now, and nothing is given up at
                # night, when the date changes (_resolve_past_day). An
                # order without an id has no row to be ended by either, and
                # the list was read for it above: not read a second time.
                return booked, changed
            listed_trade, _ = self._resolve_past_day(ticker, order, label, status,
                                                     err, timestamp)
            return booked + ([listed_trade] if listed_trade else []), True
        if not status:
            print(f"{label}: status unavailable ({err or 'empty reply'}); will retry")
        return booked, changed | self._alert_if_stale(ticker, order, label, timestamp)

    def _listed_row(self, ticker: str, order: dict, timestamp: str) -> Optional[dict]:
        """The row of the broker's order list for a tracked order whose
        status cannot be read by its id, or None. Asked at most every
        _UNCONFIRMED_LOOK_GAP_S per ticker (a full cycle polls twice within
        seconds, and the list allows one request per five). Kept in memory
        only. Never raises."""
        oid = str(order.get("order_id") or "")
        now = self._parse_timestamp(timestamp)
        last = self._parse_timestamp(self._listed_at.get(ticker, ""))
        if (not oid or (now is not None and last is not None
                        and 0 <= (now - last).total_seconds() < _UNCONFIRMED_LOOK_GAP_S)):
            return None
        self._listed_at[ticker] = timestamp
        try:
            rows = self.live_broker.get_orders() or []
        except Exception as e:  # noqa: BLE001
            print(f"Live {order['side']} {ticker}: order list unavailable ({e})")
            return None
        return next((o for o in rows if str(o.get("order_id") or "") == oid), None)

    def _book_cumulative(self, ticker: str, order: dict, cum: int, avg: float,
                         status: str, label: str, timestamp: str) -> Optional[dict]:
        """Book the order's fills up to cumulative `cum` shares at cumulative
        average `avg` (signal price when the broker gives none)."""
        if cum <= order["filled"]:
            return None
        if avg > 0:
            cum_value = avg * cum
        else:
            print(f"{label}: fill price missing (status={status}); "
                  f"recording signal price ¥{order['signal_price']:,.2f}")
            cum_value = (order["filled_value"]
                         + order["signal_price"] * (cum - order["filled"]))
        return self._book_fill(ticker, order, cum, cum_value, timestamp)

    def _alert_ended_short(self, ticker: str, order: dict, label: str,
                           status: str, timestamp: str) -> None:
        if order["filled"] >= order["shares"]:
            return
        if order.get("cancel_requested_at"):
            print(f"{label} ended {status} after our cancel with "
                  f"{order['filled']}/{order['shares']} filled")
            return
        detail = (f"{label} ended {status} with {order['filled']}/"
                  f"{order['shares']} shares filled; the rest did not "
                  f"execute. The ledger holds what the broker filled.")
        if order["side"] == "SELL":
            # A SELL the broker accepts and then ends is sent again on the
            # next check: the same once-a-minute alert as a refused one.
            self._alert_sell_failure(
                ticker, order.get("reason", ""), "ended", detail, timestamp,
                subject=f"Live SELL order ended unfilled: {ticker}")
            return
        if order["filled"] == 0:
            # A BUY (a SELL returned above) that the broker took and ended:
            # the next signal would send the same order again, every cycle,
            # with an alert each.
            day = order["submitted_at"][:10]
            self._buy_rejected_on[ticker] = day
            detail += f" No further {ticker} BUY is sent on {day}."
        self._alert_live(f"Live {order['side']} order ended unfilled: {ticker}",
                         detail)

    def _resolve_past_day(self, ticker: str, order: dict, label: str,
                          status: str, err, timestamp: str):
        """A tracked order from an earlier trading day that the broker has
        not reported as ended. TIF is DAY, so it should be over; confirm it
        with the broker's order list instead of trusting a status string
        that may never change (which used to block the ticker's stops
        forever) or a single failed read (which used to drop it at once).
        Before it is given up, what the broker's executions show of it is
        booked (_book_unseen_fills).

        "Should be over" does not hold for an order that reached the
        broker after the close: it is held and works in the next session.
        Giving such an order up makes the next SELL a second order beside
        it. So an order is given up only in the session, where it would be
        seen working: while the market is closed (the date changes at
        midnight, and the monitor polls all night) it is ended by a row
        that says it has ended and by nothing else, not by a list that
        does not show it and not by one that cannot be read. And in the
        session not by one list without it but by _PAST_DAY_LOOKS of them,
        at least _UNCONFIRMED_LOOK_GAP_S apart: the first list a session
        gives may not have every order yet. (An order whose reply was lost
        has its looks in _resolve_unconfirmed.) Three checks in a row
        without a list still give an order up in the session, so that a
        status that never changes cannot hold a stop for ever; the SELL
        after such a SELL is then its replacement, under its client order
        id (_replacement_note).

        The list is read for an order at most every
        _UNCONFIRMED_LOOK_GAP_S. An exit that cancels a working BUY polls
        it six times within three seconds, and each poll used to end here
        with a list read: the broker allows one in five seconds, the reads
        after the first could fail, and three failed reads in a row give
        the order up. They are now at least a minute's work, not a
        second's.
        Returns (trade booked or None, True) — the ledger always changes."""
        closed = self._market_closed()
        now = self._parse_timestamp(timestamp)
        last = self._parse_timestamp(self._past_read_at.get(ticker, ""))
        if (now is not None and last is not None
                and 0 <= (now - last).total_seconds() < _UNCONFIRMED_LOOK_GAP_S):
            return None, True       # read a moment ago: nothing new to go by
        self._past_read_at[ticker] = timestamp
        try:
            rows = self.live_broker.get_orders() or []
        except Exception as e:
            if closed:
                self._say_kept(ticker, timestamp,
                               f"{label}: from {order['submitted_at'][:10]}, status "
                               f"{status or 'unavailable'} and the order list failed ({e}); "
                               f"kept while the market is closed")
                return None, True
            order["check_failures"] = order.get("check_failures", 0) + 1
            if order["check_failures"] < _PAST_DAY_CHECK_LIMIT:
                print(f"{label}: from {order['submitted_at'][:10]}, status "
                      f"{status or 'unavailable'} and the order list failed ({e}) "
                      f"— check {order['check_failures']}/{_PAST_DAY_CHECK_LIMIT}; will retry")
                return None, True
            # Given up. What the executions show of it is booked first; if
            # that is the whole order there is nothing left to be unsure of.
            trade = self._book_unseen_fills(ticker, order, label, err, timestamp)
            del self.pending_orders[ticker]
            if order["filled"] >= order["shares"]:
                return trade, True
            self._alert_live(
                f"Live {order['side']} order status unknown: {ticker}",
                f"{label} (sent {order['submitted_at']}) could not be confirmed "
                f"in {_PAST_DAY_CHECK_LIMIT} checks (status "
                f"{status or 'unavailable: ' + str(err or 'empty reply')}, order "
                f"list: {e}); {order['filled']}/{order['shares']} shares booked. "
                f"No longer tracked; ledger left as is — run reconcile."
                + self._replacement_note(ticker, order, timestamp))
            return trade, True
        order["check_failures"] = 0
        if (order.get("unconfirmed") and not order.get("order_id")
                and order.get("late") == timestamp[:10]
                and order.get("absent_checks", 0) < self._looks_needed(order)):
            # Its reply was lost, and it has not had its looks today
            # (_resolve_unconfirmed, which also says so): not given up on
            # one list that does not show it.
            return None, True
        # An order tracked without an id must not match a row that has none.
        row = next((o for o in rows if order["order_id"]
                    and str(o.get("order_id") or "") == order["order_id"]), None)
        row_status = (row or {}).get("status") or ""
        if row is not None and row_status.lower() not in _BROKER_TERMINAL_STATUSES:
            print(f"{label}: from {order['submitted_at'][:10]} but still listed as "
                  f"{row_status or 'working'} at the broker; tracking continues")
            if order.get("absent_checks"):
                order["absent_checks"] = 0      # seen: the lists without it count from here
            return None, True
        if row is not None:
            cum = max(0, min(int(float(row.get("filled") or 0)), order["shares"]))
            if row_status.lower() == "filled" and cum == 0:
                cum = order["shares"]
            trade = self._book_cumulative(ticker, order, cum,
                                          float(row.get("avg_fill_price") or 0),
                                          row_status, label, timestamp)
            del self.pending_orders[ticker]
            self._alert_ended_short(ticker, order, label, row_status, timestamp)
            return trade, True
        # Not in the list: the list of a later session never shows an order
        # that ended before it. The executions do (seven days).
        if closed:
            self._say_kept(ticker, timestamp,
                           f"{label}: from {order['submitted_at'][:10]}, status "
                           f"{status or 'unavailable'} and not in the broker's order "
                           f"list; kept while the market is closed, looked for again "
                           f"in the session")
            return None, True
        # Whatever the order: with or without an order id (one that was
        # answered without is looked for by its client order id on every
        # poll, _adopt_order_id: the second list is its second chance to
        # be found). An order whose reply was lost comes here with the
        # looks of today already counted (_resolve_unconfirmed).
        today = timestamp[:10]
        if order.get("late") != today:
            order["late"], order["absent_checks"] = today, 0
        if self._look_counts(order, timestamp):
            order["absent_checks"] = order.get("absent_checks", 0) + 1
            if order["absent_checks"] < _PAST_DAY_LOOKS:
                print(f"{label}: from {order['submitted_at'][:10]} and not in the "
                      f"broker's order list (look {order['absent_checks']}/"
                      f"{_PAST_DAY_LOOKS}); status {status or 'unavailable'}")
        if order.get("absent_checks", 0) < _PAST_DAY_LOOKS:
            return None, True
        trade = self._book_unseen_fills(ticker, order, label, err, timestamp)
        del self.pending_orders[ticker]
        if order["filled"] >= order["shares"]:
            return trade, True
        self._alert_live(
            f"Live {order['side']} order status unknown: {ticker}",
            f"{label} (sent {order['submitted_at']}) is no longer in the broker's "
            f"order list and its last status was {status or 'unavailable'}; "
            f"{order['filled']}/{order['shares']} shares booked. No longer "
            f"tracked; ledger left as is — run reconcile.")
        return trade, True

    def _say_kept(self, ticker: str, timestamp: str, line: str) -> None:
        """Print `line` once a day per ticker (in memory: once more after a
        restart)."""
        if self._kept_said.get(ticker) != timestamp[:10]:
            self._kept_said[ticker] = timestamp[:10]
            print(line)

    def _replacement_note(self, ticker: str, order: dict, timestamp: str) -> str:
        """For the alert that gives up an order of an earlier day because
        the order list could not be read. If it is a SELL without a fill
        (one whose reply was lost, or one with a client order id), the
        next SELL for the ticker is made its replacement
        (_replace_with_next_sell) and the sentence that says so is
        returned; "" for any other order. (An order given up on lists
        that were read and did not show it gets none: a SELL whose reply
        was lost is dropped by _resolve_unconfirmed after its looks, with
        its replacement, and one that was answered has been looked for
        twice.)"""
        if not self._replace_with_next_sell(ticker, order, timestamp):
            return ""
        return (f" The next SELL for {ticker} is sent as its replacement: for "
                f"what an uncached read shows the broker holds and under the "
                f"same client order id, so the broker refuses it if this order "
                f"is there after all.")

    def _find_order_row(self, ticker: str, order: dict):
        """Look for a tracked order that has no id in the broker's order
        list. Returns (row or None, whether the list could be read, what
        keeps the list from showing that an order under the client order
        id has ended). That last is None when the list shows the id and
        nothing alive: rows under the id that are all Inactive, and no
        order of that side for the ticker under any other id or none that
        has not ended. Otherwise it says which of these is missing, in
        words for the person who is told.

        An order sent under a client order id is only ever a row under
        that id (_row_under_coid says which, if any): the rows of our
        orders carry it (seen on the live account, 2026-12-21 and
        2026-12-22), so a row with another id or with none is somebody
        else's order, placed by hand say, and is never taken for it.

        An order without a client order id (an adapter that sends none) is
        looked for by ticker and side: a single working match, else a
        single match of any status.

        For an order whose reply was lost (`unconfirmed`) that last step is
        too generous: an order of the same day that has ended would be taken
        for it, and its fill booked a second time or its end taken for this
        order's. Without a client order id such an order is only a single
        working row of the same size, or failing that a single filled row
        of the same size on a day without a booked fill of that side for
        the ticker; anything else is "not there".
        """
        try:
            rows = self.live_broker.get_orders() or []
        except Exception as e:
            print(f"Live {order['side']} {ticker}: order list unavailable ({e})")
            return None, False, "the broker's order list cannot be read"
        rows = [o for o in rows if o.get("order_id")]
        coid = order.get("coid") or ""
        if coid:
            mine = [o for o in rows if o.get("coid") == coid]
            row = self._row_under_coid(mine, order) if mine else None
            if (row is not None and order.get("exists") and not order.get("coid_shared")
                    and self._row_shares(row) not in (0, order["shares"])):
                # Tracked as the one order that ever had the id, with the
                # size it was sent for: a row of another size is not it
                # (the row a refusal left, showing a status it does not
                # keep, has the size of the refused request). Nothing to
                # go by, and no look.
                row = None
            # Anything that has not ended may still fill: working,
            # PendingCancel, a status we do not know.
            beside = any(o.get("ticker") == ticker
                         and (o.get("side") or "").upper() == order["side"]
                         and (o.get("status") or "").lower() not in _BROKER_TERMINAL_STATUSES
                         for o in rows if o.get("coid") != coid)
            side = order["side"]
            if row is not None:
                short = "the order is on the broker's order list"
            elif not mine:
                short = ("the broker's order list shows nothing under its client order "
                         "id, not even the row a refusal leaves")
            elif not all((o.get("status") or "").lower() == "inactive" for o in mine):
                short = ("the broker's order list shows row(s) under its client order id "
                         "that cannot be taken for the order: another size, or more than "
                         "one that has not ended")
            elif beside:
                short = (f"the broker's order list shows another {side} for {ticker} that "
                         f"has not ended, under another client order id or none (placed "
                         f"by hand, say): no {side} is sent beside it")
            else:
                short = None
            return row, True, short
        cands = [o for o in rows
                 if o.get("ticker") == ticker
                 and (o.get("side") or "").upper() == order["side"]]
        working = [o for o in cands
                   if (o.get("status") or "").lower() in _BROKER_WORKING_STATUSES]
        if order.get("unconfirmed"):
            size = int(order["shares"])
            pick = [o for o in working if self._row_shares(o) == size]
            if not pick:
                # A market order has usually filled by the first look. A
                # filled row of its size is taken for it (if it is the only
                # one, as below), unless the ledger booked a fill of that
                # side for the ticker that day: then the row may be the
                # order behind that fill.
                day = order["submitted_at"][:10]
                if not self._booked_on(ticker, order["side"], day):
                    pick = [o for o in cands
                            if (o.get("status") or "").lower() == "filled"
                            and self._row_shares(o) == size]
        else:
            pick = working or cands
        return (pick[0] if len(pick) == 1 else None), True, "the order has no client order id"

    @staticmethod
    def _row_under_coid(rows: list, order: dict) -> Optional[dict]:
        """Which of the order-list rows under an order's client order id is
        the order, or None when none can be taken for it.

        One id can stand on several rows. A request the broker refuses
        because the id is taken leaves a row of its own in the session's
        order list: status Inactive, the same id, nothing filled, under an
        order id that answers "not found" (seen 2026-12-22). The order such
        a row was a twin of is on the list beside it, or not on it at all.

        So: a working row is the order. Failing that, a row that has ended
        some other way than Inactive (or shows a status we do not know) is
        the order. An Inactive row is the order only when it is alone and
        no request under the id can have been refused: the order was not
        sent again under it (`coid_shared`), and the broker has not said
        the id is taken (`exists`). Then the broker took the order and
        turned it down. Two candidates are no answer. (The caller drops a
        row whose size is not the order's, where that size is known.)
        """
        def status(row):
            return (row.get("status") or "").lower()

        working = [o for o in rows if status(o) in _BROKER_WORKING_STATUSES]
        if working:
            return working[0] if len(working) == 1 else None
        other = [o for o in rows if status(o) != "inactive"]
        if other:
            return other[0] if len(other) == 1 else None
        if order.get("exists") or order.get("coid_shared"):
            return None
        return rows[0] if len(rows) == 1 else None

    def _booked_on(self, ticker: str, side: str, day: str) -> bool:
        """True if the ledger booked a fill of `side` for `ticker` on `day`."""
        return any(tr.get("ticker") == ticker and tr.get("action") == side
                   and str(tr.get("timestamp") or "")[:10] == day
                   for tr in self.trade_log)

    @staticmethod
    def _row_shares(row: dict) -> int:
        try:
            return int(float(row.get("shares") or 0))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _row_filled(row: dict) -> bool:
        """Whether an order-list row shows a fill. A count that cannot be
        read counts as one: it is not "no fill"."""
        try:
            return float(row.get("filled") or 0) > 0
        except (TypeError, ValueError):
            return True

    def _adopt_order_id(self, ticker: str, order: dict) -> bool:
        """Find the id of a tracked order that was accepted without one, in
        the broker's order list (see _find_order_row). True if adopted."""
        row, _, _ = self._find_order_row(ticker, order)
        if row is None:
            return False
        order["order_id"] = str(row["order_id"])
        order["adopted"] = True         # its id is from the list, not from a reply
        order["listed"] = dict(row)     # for the status read that follows (_poll_order)
        print(f"Live {order['side']} {ticker}: found order id {order['order_id']} "
              f"in the broker's order list")
        return True

    def _looking_note(self, ticker: str) -> str:
        return (f"It is looked for in the broker's order list on the next "
                f"checks. No other {ticker} order is sent until it is found "
                f"there, or {self.unconfirmed_order_checks} look(s) have not "
                f"shown it.")

    def _track_unconfirmed(self, side: str, ticker: str, shares: int,
                           signal_price: float, exc: BaseException,
                           timestamp: str, meta: dict) -> None:
        """Track an order whose place_order call ended without an answer
        (OrderOutcomeUnknown). It may be at the broker. While it is tracked
        no other order for the ticker is sent; poll_pending_orders looks for
        it in the broker's order list (_resolve_unconfirmed)."""
        order = {
            "order_id": "",
            "side": side,
            "shares": int(shares),
            "filled": 0,
            "filled_value": 0.0,
            "signal_price": float(signal_price),
            "submitted_at": timestamp,
            "unconfirmed": True,
            "coid": getattr(exc, "coid", "") or "",
            "absent_checks": 0,
        }
        if getattr(exc, "exists", False):
            order["exists"] = True      # the broker named its id as known
        order.update(meta)
        self.pending_orders[ticker] = order
        self._save_soft()

    def _resolve_unconfirmed(self, ticker: str, order: dict, timestamp: str,
                             booked: Optional[list] = None) -> bool:
        """One look for an order whose reply was lost. True when it has been
        dropped as not placed.

        Found in the broker's order list: it gets its id and is followed
        like any working order (a fill it already had is booked by the
        status read that follows). Not found: one more look is counted, and
        after unconfirmed_order_checks of them, each at least
        _UNCONFIRMED_LOOK_GAP_S after the one before, the order counts as
        not placed. A list that cannot be read counts as no look at all.

        Before a look counts, the broker's executions are read: the order
        list does not show every order that has filled, the executions do
        (_book_from_executions). A fill found there is booked and its trade
        appended to `booked`. The whole order found: it is done. A part
        found: the look counts like any other. They are also read, without
        anything being counted, while the list cannot be.

        A SELL is then dropped and sent again by the next exit check, which
        reads the position uncached and re-uses the client order id (_sell):
        a first order that filled unseen leaves nothing to sell, and one
        that reached the broker is refused a twin by it.

        That refusal (`exists`) says the id is taken, and the broker keeps
        an id taken after its order has ended (seen 2026-12-22). So the
        order is looked for again: a working row under its id is followed,
        a fill among the executions is booked. When the looks show neither,
        it has ended without a fill. It is dropped, and the next exit check
        sends a new SELL under a new id, again for what an uncached read
        says the broker holds.

        Such a look counts only when the list shows rows under the id and
        every one of them is Inactive. A refusal leaves such a row in the
        list of the session that was refused (seen 2026-12-22), so a list
        without any row under the id is not the list of that session, or
        has not been given yet, and a working order missing from it proves
        nothing: then the order stays tracked as it did before, to the end
        of the trading day. With such a row, the list is known to show this
        id, and a working order under it would be there too (a session
        started after an order listed it on its first call, the same day).
        Rows under the id that are not Inactive and cannot be told apart
        are no ground either, and nor is a list that shows an order of that
        side for the ticker under another id or without one that has not
        ended: no SELL is sent beside an order the list shows alive,
        whoever placed it.

        The executions have to be read at such a look and show nothing
        under the id. The id stays taken, so whatever stands under it is a
        fill of the one order that ever had it, also where that cannot be
        booked (an order sent again under the id: its size is not known).
        And there are never fewer than two such looks, whatever
        unconfirmed_order_checks says: the first list a new session gives
        may hold its own rows before the account's other orders arrive.

        A BUY is not dropped. It is not sent again that day anyway, so
        giving up early would only free its slot; kept, a fill that shows up
        later is still booked instead of leaving shares without a stop. It
        ends with the trading day (_resolve_past_day).

        Nor is a SELL of which the executions have shown a part. It exists,
        so the broker would refuse the second order as a twin; and if it
        did not, the fills of both would stand under one client order id
        and the part already booked would be booked again with them. It
        stays tracked like a BUY, an alert says that the rest has to be
        looked at, and it ends with the trading day.

        While the market is closed (the monitor's order gate holds every
        order back) no look counts and nothing is given up, on its own day
        after the close as on any night after it: the order is found if
        the list shows it, a fill among the executions is booked, and
        everything else waits for the session.

        On a day after its own (`late`, set by _poll_order) the order is
        looked for from the first look again, and never with fewer than
        two: it may have reached the broker after the close, where it is
        held and works the next morning, and the first list a session gives
        may not have it yet. What the broker said of its client order id
        the day before decides nothing now: the rows its refusals left are
        not in today's list. A SELL that the looks do not show is dropped
        and sent again under the same id, as on its own day; a BUY, or a
        SELL of which a part is booked, is then given up by
        _resolve_past_day.
        """
        side = order["side"]
        late = bool(order.get("late"))
        taken = bool(order.get("exists")) and not late
        row, readable, short = self._find_order_row(ticker, order)
        if row is not None:
            order["order_id"] = str(row["order_id"])
            size = self._row_shares(row)
            if (order.get("exists") or order.get("coid_shared")) and 0 < size != order["shares"]:
                # Tracked in the place of the order it was a twin of, with
                # the size it was sent for itself. The row is that first
                # order: its fills are counted against its own size, or a
                # part of it would read as the whole and end the tracking
                # while the rest still works.
                print(f"Live {side} {ticker}: the order found at the broker is for "
                      f"{size} share(s), not the {order['shares']} it was tracked "
                      f"with; followed with its own size")
                order["shares"] = size
            # What the list has just shown of it, for the status read that
            # follows (_poll_order): an order that ended in another session
            # cannot be read by its id.
            order["listed"] = dict(row)
            order["adopted"] = True     # its id is from the list, not from a reply
            for key in ("unconfirmed", "absent_checks", "looked_at", "absent_alerted"):
                order.pop(key, None)
            found = (f"The {side} for {ticker} whose reply was lost is at the "
                     f"broker as order {order['order_id']} (status "
                     f"{row.get('status') or 'not given'}). It is followed like "
                     f"any working order; nothing was sent twice.")
            print(found)
            if not order.get("found_alerted"):
                # Once per order: a row that is taken for it and given back
                # (_poll_order) may be taken again.
                order["found_alerted"] = True
                self._alert_live(f"Live {side} order found at the broker: {ticker}",
                                 found, echo=False)
            return False
        closed = self._market_closed()
        if not readable or closed:
            # No look, and nothing is counted. But the executions may show
            # the order all the same.
            #
            # While the market is closed no order can be sent, so nothing
            # is gained by giving one up, and much may be lost: the monitor
            # goes on polling at night, the date changes at midnight, and
            # the looks of "the day after" would be spent hours (after a
            # Friday, two days) before the session in which a held order
            # works. The order is still found if the list shows it.
            if (self._executions_due(ticker, order, timestamp)
                    and self._book_from_executions(ticker, order, timestamp,
                                                   booked) == "done"):
                return False
            if not closed:
                self._alert_if_unresolved(ticker, order, timestamp)
            return False
        if taken and short is not None:
            # The id is taken at the broker, and this list does not show
            # the row a refusal leaves under it (or shows rows under it
            # that cannot be told apart, or another order of that side for
            # the ticker that is alive): no look.
            if (self._executions_due(ticker, order, timestamp)
                    and self._book_from_executions(ticker, order, timestamp,
                                                   booked) == "done"):
                return False
            self._alert_if_unresolved(
                ticker, order, timestamp,
                why=f"the broker said its client order id is taken, and {short}")
            return False
        if not self._look_counts(order, timestamp):
            return False
        seen = self._book_from_executions(ticker, order, timestamp, booked)
        if seen == "done":
            return False
        if taken and not order["filled"]:
            # Asked again where the booking above found nothing to book: it
            # passes over a row whose size or side it cannot use. (The
            # adapter answers from its copy within the gap: no request.)
            under = "unread" if seen == "unread" else self._fills_under(order)
            if under == "rows":
                # Rows under the id that are not booked for this order: its
                # size is not known (more than one request went out under
                # the id), or the rows cannot be read. They say that an
                # order under the id filled, in part at least. Kept for the
                # day, like an order of which a part is known.
                if not order.get("absent_alerted"):
                    order["absent_alerted"] = True
                    kept = (f"The broker's executions show row(s) under the client "
                            f"order id of the SELL for {ticker} that the broker refused a "
                            f"second order under, and they cannot be booked: more than "
                            f"one request went out under that id, so the size of the "
                            f"order they belong to is not known, or a row gives no size "
                            f"or side that can be read. It stays tracked until the "
                            f"end of the trading day; no other {ticker} order is sent "
                            f"meanwhile, its stop included. Compare the position at the "
                            f"broker with the ledger and sell the rest there if it is "
                            f"still held.")
                    print(kept)
                    self._alert_live(f"Live SELL has fills that cannot be booked: {ticker}",
                                     kept, echo=False)
                return False
            if under != "none":
                self._alert_if_unresolved(
                    ticker, order, timestamp,
                    why="the broker's executions cannot be read, and a new SELL is "
                        "not sent on the order list alone")
                return False
        # What the verdict below rests on, for the person reading it.
        also = {"none": "The executions do not show it either",
                "unread": "The executions could not be read, so this rests on "
                          "the order list alone"}.get(seen, "")
        order["absent_checks"] = order.get("absent_checks", 0) + 1
        need = self._looks_needed(order)
        if order["absent_checks"] < need:
            print(f"Live {side} {ticker}: the order whose reply was lost is not in "
                  f"the broker's order list (look {order['absent_checks']}/{need})")
            return False
        if side == "BUY" or order["filled"]:
            if late:
                return False        # its day is over: _resolve_past_day gives it up
            if not order.get("absent_alerted"):
                order["absent_alerted"] = True
                if order["filled"]:     # a part was found among the executions
                    subject = f"Live {side} part filled, its rest not found: {ticker}"
                    what = (f"The {side} for {ticker} whose reply was lost has "
                            f"{order['filled']} of {order['shares']} share(s) filled, "
                            f"and its rest is not in the broker's order list after "
                            f"{need} look(s). The rest has probably ended.")
                else:
                    subject = f"Live BUY still not confirmed: {ticker}"
                    what = (f"The BUY for {ticker} whose reply was lost is not in the "
                            f"broker's order list after {need} look(s)."
                            + (f" {also}." if also else "")
                            + (" It reached the broker (its client order id is taken "
                               "there) and is not working: it has probably ended."
                               if order.get("exists") else " It probably was not placed."))
                kept = (f"{what} It stays tracked until the end of the "
                        f"trading day, so that a fill that shows up after all is "
                        f"booked; no other {ticker} order is sent meanwhile"
                        + (", its stop included. Check the position at the broker "
                           "and sell the rest there if it is still held."
                           if side == "SELL" else "."))
                print(kept)
                self._alert_live(subject, kept, echo=False)
            return False
        del self.pending_orders[ticker]
        if taken:
            # It reached the broker (a second order under its id was
            # refused) and is neither working nor filled: it has ended. Its
            # id stays taken, so the next SELL gets a new one.
            self._resend[ticker] = {"coid": "", "day": timestamp[:10], "first": None}
            title = f"Live SELL ended unfilled at the broker, sending a new one: {ticker}"
            self._alert_sell_failure(
                ticker, order.get("reason", ""), "ended",
                f"the SELL whose reply was lost reached the broker (it refused "
                f"a second order under its client order id) and is not working "
                f"there: {need} look(s) at the order list since then show only "
                f"Inactive rows under that id and no other SELL for {ticker} "
                f"that has not ended, and the executions show no fill under "
                f"the id. It has ended without a fill. A new SELL is sent on the "
                  "next check under a new client order id, for what an "
                  "uncached read shows the broker holds",
                timestamp, subject=title, kind_subject=title)
            return True
        self._replace_with_next_sell(ticker, order, timestamp)
        which = f"the SELL sent {order['submitted_at']}" if late else "the SELL"
        self._alert_sell_failure(
            ticker, order.get("reason", ""), "absent",
            f"{which} whose reply was lost is not in the broker's order list "
            f"({need} look(s)), so it counts as not placed. It is sent again on "
            f"the next check, for what an uncached read shows the broker "
            f"holds and under the same client order id"
            + (f". {also}" if also else ""),
            timestamp, subject=f"Live SELL was not placed, sending again: {ticker}",
            kind_subject=f"Live SELL was not placed, sending again: {ticker}")
        return True

    def _looks_needed(self, order: dict) -> int:
        """How many looks that do not show an order whose reply was lost it
        takes before it counts as not there: unconfirmed_order_checks, and
        never fewer than _TAKEN_ID_MIN_LOOKS once the broker has said that
        its client order id is taken, or on a day after its own."""
        need = self.unconfirmed_order_checks
        if order.get("exists") or order.get("late"):
            need = max(_TAKEN_ID_MIN_LOOKS, need)
        return need

    def _book_from_executions(self, ticker: str, order: dict, timestamp: str,
                              booked: Optional[list] = None) -> str:
        """Look for an order whose reply was lost among the broker's
        executions, by its client order id, and book what they show filled
        (the trade is appended to `booked`). Returns what they said:

            "done"    the whole order: it is booked and has ended
            "part"    a part of it (booked, once)
            "none"    nothing under its client order id
            "unread"  they could not be read
            ""        not asked: the order has no client order id, or the
                      adapter has no executions

        The order list is not enough for this. It shows an order that has
        ended only to the brokerage session that placed it: on the live
        account, 2026-12-18, a session opened after an order had filled listed
        no order at all. A market order has usually filled by the first
        look, and the session is likely to have been started again when a
        reply was lost. Such an order was then never found: a SELL ended in
        an alert asking to remove the position by hand, and a BUY was
        dropped at the end of the day as "probably not placed" while its
        shares sat at the broker without a stop. The executions are shown to
        every session and carry the client order id.

        Rows are matched by the client order id alone, which is unique to
        the order, with one exception: the SELL sent again under it. That
        one is not looked for here at all (see _executed): it stays an
        order without an answer, or one the broker said exists, as before
        there was this look. Fills are booked cumulatively and never past
        the order's size; a row given twice counts once.

        A part-filled order is not followed by the order id its executions
        give. It is not in this session's order list, and for such an order
        the status read answers "not found" (seen 2026-12-18 for an order
        that had filled in another session). Its rest is either still to
        appear in the list or has ended; the looks that follow tell which,
        and no second order is sent for it (_resolve_unconfirmed).
        """
        side = order["side"]
        state, rows = self._executed(ticker, order)
        if state != "rows":
            return "part" if state == "none" and order["filled"] else state
        total = sum(shares for shares, _, _ in rows)
        if total > order["shares"]:
            # Two orders under one client order id, or rows given twice in
            # a way the check above does not see: either needs a person.
            over = (f"The broker's executions show {total} share(s) under the "
                    f"client order id of the {side} for {ticker} whose reply was "
                    f"lost; the order was for {order['shares']}. Booking "
                    f"{order['shares']}. Compare the position at the broker with "
                    f"the ledger.")
            print(over)
            self._alert_live(f"Live {side} executions exceed the order: {ticker}",
                             over, echo=False)
        cum = min(total, order["shares"])
        priced = all(price > 0 for _, price, _ in rows)
        value = sum(shares * (price if price > 0 else order["signal_price"])
                    for shares, price, _ in rows)
        # The broker's order id, for the person reading the alert only.
        ids = {oid for _, _, oid in rows} - {""}
        oid = ids.pop() if len(ids) == 1 else ""
        label = f"Live {side} order {oid or '(no id)'} for {ticker}"
        before = order["filled"]
        trade = self._book_cumulative(ticker, order, cum, value / total,
                                      "found among the executions", label, timestamp)
        if order["filled"] == before:
            return "part"       # nothing that an earlier look has not booked
        if trade and booked is not None:
            booked.append(trade)
        full = order["filled"] >= order["shares"]
        found = (f"The {side} for {ticker} whose reply was lost has "
                 f"{'filled' if full else 'filled in part'}: the broker's "
                 f"executions show {cum} of {order['shares']} share(s) under its "
                 f"client order id (order {oid or 'id not given'}). "
                 + ("Not booked: the ledger no longer holds the position." if trade is None
                    else "Booked at the fill price." if priced
                    else "Booked at the signal price where the executions gave no price.")
                 + ("" if full else
                    " The rest is still looked for in the broker's order list."))
        print(found)
        self._alert_live(f"Live {side} order found among the executions: {ticker}",
                         found, echo=False)
        return "done" if full else "part"

    def _executed(self, ticker: str, order: dict):
        """The rows of the broker's executions that belong to `order`, each
        as (shares, price, order id). Returns (state, rows):

            "rows"    there are some
            "none"    the executions were read and show nothing of it
            "unread"  they could not be read
            ""        not asked: nothing to tell the order by, or the
                      adapter has no executions

        An order is told by its order id; if no row carries that id, or the
        order has none, by its client order id. The first is exact. The
        second is what the broker was seen to keep (2026-12-18: `order_ref`
        on the execution row is the id the order was sent under), and it is
        all there is for an order whose reply was lost. Rows of the order
        that carry no order id are told by the client order id as well.
        Rows of the other side are not taken, and a row given twice counts
        once.

        An order sent under the client order id of another (`coid_shared`:
        the SELL sent again after one that counted as not placed) is told
        by its order id only, and not at all while it has none. The rows
        under the shared id may be the first order's, the replacement's,
        or those of a replacement before it, and a count of them that
        reaches this order's size says nothing about what is still working
        under that id: taken for this order they ended it as filled, and
        the next stop put a second SELL beside one that was working. That
        holds also when the broker has refused this order as a twin: the
        order it is a twin of may be the working one.
        """
        coid = order.get("coid") or ""
        if order.get("coid_shared"):
            coid = ""
        oid = str(order.get("order_id") or "")
        read = getattr(self.live_broker, "get_executions", None)
        if not (coid or oid) or read is None:
            return "", []
        side = order["side"]
        try:
            by_id, by_coid, seen = [], [], set()
            for r in read() or []:
                if not isinstance(r, dict):
                    continue
                row_oid = str(r.get("order_id") or "")
                if oid and row_oid == oid:
                    how, rows = "order id", by_id
                elif coid and (r.get("coid") or "") == coid:
                    how, rows = "client order id", by_coid
                else:
                    continue
                if (r.get("side") or side) != side:
                    print(f"Live {side} {ticker}: an execution under its {how} "
                          f"is a {r.get('side')}; not taken for it")
                    continue
                shares, price = int(r.get("shares") or 0), float(r.get("price") or 0)
                if shares <= 0:
                    continue
                # Without an execution id a row is told from another by what
                # it says: two that say the same count once.
                key = r.get("execution_id") or (row_oid, shares, price,
                                                str(r.get("time") or ""))
                if key in seen:
                    continue
                seen.add(key)
                rows.append((shares, price, row_oid))
        except Exception as e:  # noqa: BLE001
            print(f"Live {side} {ticker}: executions unavailable "
                  f"({type(e).__name__}: {e})")
            return "unread", []
        rows = by_id + [r for r in by_coid if not r[2]] if by_id else by_coid
        return ("rows" if rows else "none"), rows

    def _book_unseen_fills(self, ticker: str, order: dict, label: str, err,
                           timestamp: str) -> Optional[dict]:
        """The status of a tracked order cannot be read: book what the
        broker's executions show of it. Returns the trade booked, if any.

        The status endpoint answers for the orders the brokerage session
        knows. For an order that ended in another session it answers "not
        found" (seen 2026-12-18), and it goes on doing so: a working order
        that filled while nobody looked and whose session was then started
        again was never booked. A BUY left shares at the broker without a
        stop; a SELL left the position in the ledger. The executions are
        shown to every session.

        Only fills are taken from them. Whether an order that is not
        filled in full has ended is not decided here: it stays tracked as
        before, and no order is sent because of what this found.

        An order sent under the client order id of another one is told by
        its order id alone (see _executed).
        """
        state, rows = self._executed(ticker, order)
        if state != "rows":
            return None
        total = sum(shares for shares, _, _ in rows)
        if total > order["shares"]:
            over = (f"The broker's executions show {total} share(s) for {label}; "
                    f"the order was for {order['shares']}. Booking "
                    f"{order['shares']}. Compare the position at the broker with "
                    f"the ledger.")
            print(over)
            self._alert_live(f"Live {order['side']} executions exceed the order: "
                             f"{ticker}", over, echo=False)
        cum = min(total, order["shares"])
        if cum <= order["filled"]:
            return None
        priced = all(price > 0 for _, price, _ in rows)
        value = sum(shares * (price if price > 0 else order["signal_price"])
                    for shares, price, _ in rows)
        trade = self._book_cumulative(ticker, order, cum, value / total,
                                      "read from the executions", label, timestamp)
        print(f"{label}: status unavailable ({err or 'empty reply'}); "
              f"{order['filled']}/{order['shares']} filled according to the "
              f"broker's executions"
              + ("" if priced else ", booked at the signal price where they gave none"))
        return trade

    def _fills_under(self, order: dict) -> str:
        """Whether the broker's executions show any row under the order's
        client order id. Nothing is booked. "rows", "none", "unread" (they
        could not be read) or "" (not asked: no client order id, or the
        adapter has no executions).

        Any row counts, whatever its side or size says: a size the adapter
        could not read comes as 0, and this is asked only to hold a new
        SELL back, for which a row that cannot be booked is reason enough.
        """
        coid = order.get("coid") or ""
        read = getattr(self.live_broker, "get_executions", None)
        if not coid or read is None:
            return ""
        try:
            for r in read() or []:
                if isinstance(r, dict) and (r.get("coid") or "") == coid:
                    return "rows"
        except Exception as e:  # noqa: BLE001
            print(f"Live {order['side']} order under a taken id: executions unavailable "
                  f"({type(e).__name__}: {e})")
            return "unread"
        return "none"

    def _executions_due(self, ticker: str, order: dict, timestamp: str) -> bool:
        """Whether the executions are to be read for this order now, where
        they are read without a look being counted (the order list or the
        order's status cannot be read): at most every
        _UNCONFIRMED_LOOK_GAP_S (a full cycle polls twice within seconds).
        Kept in memory only."""
        if (not (order.get("coid") or order.get("order_id"))
                or getattr(self.live_broker, "get_executions", None) is None):
            return False
        now = self._parse_timestamp(timestamp)
        last = self._parse_timestamp(self._executions_at.get(ticker, ""))
        if (now is not None and last is not None
                and 0 <= (now - last).total_seconds() < _UNCONFIRMED_LOOK_GAP_S):
            return False
        self._executions_at[ticker] = timestamp
        return True

    def _alert_if_unresolved(self, ticker: str, order: dict, timestamp: str,
                             why: str = "the broker's order list cannot be read") -> None:
        """One alert when an order whose reply was lost can still not be
        looked for _UNCONFIRMED_ALERT_MIN minutes after it was sent."""
        if order.get("unresolved_alerted"):
            return
        sent = self._parse_timestamp(order["submitted_at"])
        now = self._parse_timestamp(timestamp)
        if sent is None or now is None:
            return
        minutes = (now - sent).total_seconds() / 60
        if minutes < _UNCONFIRMED_ALERT_MIN:
            return
        order["unresolved_alerted"] = True
        side = order["side"]
        self._alert_live(
            f"Live {side} order cannot be looked for: {ticker}",
            f"The {side} for {ticker} whose reply was lost {minutes:.0f} min ago "
            f"can still not be looked for: {why}. No other {ticker} order is "
            f"sent meanwhile"
            + (", its stop included" if side == "SELL" else "")
            + ". Check the order and the position at the broker.",
            echo=False)

    def _look_counts(self, order: dict, timestamp: str) -> bool:
        """Whether a look that did not find the order counts towards
        unconfirmed_order_checks (see _UNCONFIRMED_LOOK_GAP_S). A time that
        cannot be read, or a clock that went backwards, counts: waiting
        must not go on for ever because of a timestamp."""
        now = self._parse_timestamp(timestamp)
        last = self._parse_timestamp(order.get("looked_at") or order["submitted_at"])
        if (now is not None and last is not None
                and 0 <= (now - last).total_seconds() < _UNCONFIRMED_LOOK_GAP_S):
            return False
        order["looked_at"] = timestamp
        return True

    def _report_poll_error(self, ticker: str, order: dict, exc: BaseException) -> bool:
        """Following a tracked order raised. Log it every time, alert and
        print the traceback once per order. The order stays tracked. True
        if the order changed (the alert flag). Never raises."""
        label = (f"Live {order.get('side')} order "
                 f"{order.get('order_id') or '(no id)'} for {ticker}")
        try:
            print(f"{label}: could not be followed ({type(exc).__name__}: {exc}); "
                  f"still tracked")
            if order.get("poll_error_alerted"):
                return False
            order["poll_error_alerted"] = True
            print("".join(traceback.format_exception(
                type(exc), exc, exc.__traceback__)).rstrip())
            self._alert_live(
                f"Live {order.get('side')} order cannot be followed: {ticker}",
                f"{label}: reading its status raised {type(exc).__name__}: {exc}. "
                f"It stays tracked, so no other {ticker} order is sent, a stop "
                f"for it included, until it can be followed again. Check the "
                f"order at the broker. (No repeat of this alert for this order; "
                f"the traceback is in the container log.)", echo=False)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"{label}: the error could not be reported ({e})")
            return False

    def _cancel_working_buy(self, ticker: str, order: dict, reason: str,
                            timestamp: str) -> bool:
        """Cancel the unfilled rest of a working BUY so the position can be
        sold. Returns True once the BUY has ended (its fills booked), False
        while it is still working — the SELL then waits for a later cycle.

        A stop / exit on a partly filled position used to be blocked until
        the BUY ended on its own (an alert came only after
        pending_order_alert_minutes).

        The cancel counts as asked only when the broker took the request:
        an adapter that answers False (or nothing) is treated like one that
        raises. That used to be recorded as asked, and it was then never
        asked again, without the alert below.

        A request the broker took is not a cancelled order either. While
        the order has not ended, the request is made again 1, 2, 4, 8 ...
        minutes after the one before (_cancel_again_due), with one alert
        at the first of these. Not while the broker reports the cancel as
        pending: it has the request, and the alert alone goes out. A
        request made again counts whatever its answer: the next one comes
        as much later after a refusal as after an acknowledgement. (An
        order that ended in another brokerage session has no status to
        read and is no order to cancel, HTTP 400, seen 2026-12-22; it is
        ended by the order list or the executions, see _poll_order.)
        """
        label = f"Live BUY order {order.get('order_id') or '(no id)'} for {ticker}"
        asked = order.get("cancel_requested_at")
        again, status = False, ""
        if asked and self._cancel_again_due(order, timestamp):
            # What the broker says of the order now: nothing more is asked
            # of one that has ended meanwhile.
            self._status_seen.pop(ticker, None)
            _, changed = self._poll_order(ticker, order, timestamp)
            if changed:
                self._save_soft()
            if ticker not in self.pending_orders:
                return True
            status = self._status_seen.get(ticker) or ""
            again = status.lower() != "pendingcancel"
            if not again and not order.get("cancel_alerted"):
                order["cancel_alerted"] = True
                self._save_soft()
                self._alert_live(
                    f"Live exit blocked by a working BUY: {ticker}",
                    f"{reason} SELL for {ticker} is held: the cancel of {label} "
                    f"({order['filled']}/{order['shares']} filled) was asked at "
                    f"{asked} and the broker still reports it as pending "
                    f"({status}). It is not asked again while that is so. Check "
                    f"the order at the broker; the SELL goes out once the BUY "
                    f"has ended.")
        if not asked or again:
            if self.broker_readonly:
                # Configured state, not a cancel failure: no alert, and
                # cancel_alerted stays unset, so a real failure after
                # read-only is lifted still alerts.
                print(f"{reason} for {ticker}: {label} not cancelled: "
                      f"broker.readonly is true")
                return False
            if not order.get("order_id"):
                self._adopt_order_id(ticker, order)
                order.pop("listed", None)       # for _poll_order only; not to be saved
            if again:
                order["cancel_requests"] = self._cancel_requests(order) + 1
                order["cancel_asked_again_at"] = timestamp
            try:
                if not order.get("order_id"):
                    raise RuntimeError("no order id to cancel")
                if not self.live_broker.cancel_order(order["order_id"]):
                    raise RuntimeError("the broker did not take the cancel request")
            except Exception as e:
                if again:
                    print(f"{reason} for {ticker}: {label} has not ended (status "
                          f"{status or 'unavailable'}) although its cancel was asked "
                          f"at {asked}; asking again (request "
                          f"{order['cancel_requests']}) failed: {e}")
                    detail = (f"the cancel of {label} ({order['filled']}/"
                              f"{order['shares']} filled) was asked at {asked}, the "
                              f"order has not been seen to end (status "
                              f"{status or 'unavailable'}), and asking again failed "
                              f"({e}). Check the order at the broker and cancel it "
                              f"there if it is working")
                else:
                    print(f"{reason} for {ticker}: could not cancel {label}: {e}")
                    detail = (f"{label} ({order['filled']}/{order['shares']} filled) "
                              f"is still working and could not be cancelled ({e}). "
                              f"Cancel it at the broker")
                # (A count that is not saved here is saved when the exit
                # check ends.)
                first_alert = not order.get("cancel_alerted")
                order["cancel_alerted"] = True
                if first_alert:
                    self._save_soft()
                    self._alert_live(
                        f"Live exit blocked by a working BUY: {ticker}",
                        f"{reason} SELL for {ticker} is held: {detail}; the SELL "
                        f"goes out once the BUY has ended.", echo=not again)
                return False
            if again:
                print(f"{reason} for {ticker}: {label} has not ended (status "
                      f"{status or 'unavailable'}) although its cancel was asked "
                      f"at {asked}; asked again (request "
                      f"{order['cancel_requests']})")
                first_alert = not order.get("cancel_alerted")
                order["cancel_alerted"] = True
                self._save_soft()
                if first_alert:
                    self._alert_live(
                        f"Live exit blocked by a working BUY: {ticker}",
                        f"{reason} SELL for {ticker} is held: the cancel of {label} "
                        f"({order['filled']}/{order['shares']} filled) was asked at "
                        f"{asked}, the broker took the request, and the order has "
                        f"still not ended (status {status or 'unavailable'}). The "
                        f"cancel was asked again and will be a few more times, "
                        f"further apart. Cancel it at the broker if it stays; the "
                        f"SELL goes out once the BUY has ended.", echo=False)
            else:
                order["cancel_requested_at"] = timestamp
                print(f"{reason} for {ticker}: cancelling the unfilled rest of {label} "
                      f"({order['filled']}/{order['shares']} filled) before selling")
                self._save_soft()
        for attempt in range(_CANCEL_CONFIRM_POLLS):
            if attempt:
                time.sleep(_CANCEL_CONFIRM_INTERVAL)
            _, changed = self._poll_order(ticker, order, timestamp)
            if changed:
                self._save_soft()
            if ticker not in self.pending_orders:
                return True
        print(f"{reason} for {ticker}: cancel of {label} not confirmed yet; "
              f"SELL on a later cycle")
        return False

    @staticmethod
    def _cancel_requests(order: dict) -> int:
        """How many cancel requests have been made for a tracked order whose
        cancel the broker took once: that first one, and every one made
        again since, whatever its answer (one, for an order saved before
        the requests were counted)."""
        try:
            return max(1, int(order.get("cancel_requests") or 1))
        except (TypeError, ValueError, OverflowError):
            return 1

    def _cancel_again_due(self, order: dict, timestamp: str) -> bool:
        """True when a cancel that was asked should be asked again: the
        order is still tracked _CANCEL_AGAIN_AFTER_S x 2^(n - 1) seconds
        after the last request, n being the requests made so far
        (_cancel_requests). Counted from the last request, not the first:
        an exit that is due again after a long pause asks once and waits,
        instead of catching up on every check. False when either time
        cannot be read."""
        asked = order.get("cancel_asked_again_at") or order.get("cancel_requested_at")
        last = self._parse_timestamp(asked) if isinstance(asked, str) else None
        now = self._parse_timestamp(timestamp)
        if last is None or now is None:
            return False
        n = min(self._cancel_requests(order), 16)
        return (now - last).total_seconds() >= _CANCEL_AGAIN_AFTER_S * 2 ** (n - 1)

    def _alert_if_stale(self, ticker: str, order: dict, label: str,
                        timestamp: str) -> bool:
        """Alert once when an order has been working for
        pending_order_alert_minutes. Returns True if the order was updated."""
        limit = self.pending_order_alert_minutes
        # An order whose reply was lost is not known to be working: it has
        # alerts of its own (_resolve_unconfirmed).
        if not limit or order.get("alerted") or order.get("unconfirmed"):
            return False
        sent = self._parse_timestamp(order["submitted_at"])
        now = self._parse_timestamp(timestamp)
        if sent is None or now is None:
            return False
        minutes = (now - sent).total_seconds() / 60
        if minutes < limit:
            return False
        order["alerted"] = True
        self._alert_live(
            f"Live {order['side']} order still working: {ticker}",
            f"{label} is still working {minutes:.0f} min after it was sent "
            f"({order['filled']}/{order['shares']} filled). No new {ticker} "
            f"order is sent until it ends; it is not cancelled automatically.")
        return True

    def apply_corporate_actions(self, actions_by_ticker: Dict[str, dict]) -> List[dict]:
        """Adjust held positions for splits and dividends that occurred post-entry.

        For each split: divide entry_price and high-water mark by the split ratio,
        and multiply shares by it (so position economic value is preserved).
        For each dividend: credit `amount × shares` to cash AND subtract the
        per-share amount from entry_price (so the ex-div price drop doesn't trip
        the stop-loss).

        Each adjustment is logged to trade_log so it shows up in trades.csv.
        Returns the list of adjustments applied.
        """
        applied: List[dict] = []
        for ticker, actions in actions_by_ticker.items():
            pos = self.positions.get(ticker)
            if not pos:
                continue
            latest_action_date = pos.last_adjusted_at
            for split in actions.get("splits", []):
                ratio = float(split["ratio"])
                if ratio <= 0:
                    continue
                pos.entry_price = pos.entry_price / ratio
                pos.shares = int(round(pos.shares * ratio))
                pos.high_water_mark = pos.high_water_mark / ratio
                if pos.entry_atr:
                    # In price units like the entry: left as it was, a 2:1
                    # split doubled the ATR stop distance in percent.
                    pos.entry_atr = pos.entry_atr / ratio
                entry = {
                    "action": "ADJUST_SPLIT",
                    "ticker": ticker,
                    "name": pos.name,
                    "price": pos.entry_price,
                    "shares": pos.shares,
                    "reason": f"split {ratio:g}:1",
                    "timestamp": split["date"] + " 00:00:00",
                }
                self.trade_log.append(entry)
                applied.append(entry)
                if split["date"] > latest_action_date:
                    latest_action_date = split["date"]
            for div in actions.get("dividends", []):
                amount = float(div["amount"])
                if amount <= 0:
                    continue
                gross = amount * pos.shares
                proceeds = gross * (1 - self.dividend_tax_rate)
                self.cash += proceeds
                # Entry drops by the GROSS amount: that's what the ex-date
                # price gap is, and the stop/trailing math compares prices.
                pos.entry_price = max(0.01, pos.entry_price - amount)
                reason = f"dividend {amount:.4f}/share × {pos.shares} = {gross:.2f}"
                if self.dividend_tax_rate:
                    reason += f" (net {proceeds:.2f} after {self.dividend_tax_rate:.3%} tax)"
                entry = {
                    "action": "DIVIDEND",
                    "ticker": ticker,
                    "name": pos.name,
                    "price": amount,
                    "shares": pos.shares,
                    "proceeds": proceeds,
                    "reason": reason,
                    "timestamp": div["date"] + " 00:00:00",
                }
                self.trade_log.append(entry)
                applied.append(entry)
                if div["date"] > latest_action_date:
                    latest_action_date = div["date"]
            # Bump the watermark so next week's check doesn't re-apply these.
            if latest_action_date != pos.last_adjusted_at:
                pos.last_adjusted_at = latest_action_date
        if applied:
            self._save_soft()    # also called from inside the exit check
        return applied

    def take_daily_snapshot(self, prices: Dict[str, float], timestamp: str):
        """Record daily portfolio value."""
        open_value = sum(
            prices.get(t, pos.entry_price) * pos.shares
            for t, pos in self.positions.items()
        )
        total = self.cash + open_value

        snapshot = {
            "date": timestamp,
            "cash": self.cash,
            "positions_value": open_value,
            "total": total,
            "return_pct": (total - self.initial_capital) / self.initial_capital * 100,
            "open_positions": len(self.positions),
        }

        # Only one snapshot per day
        today = timestamp[:10]
        if self.daily_snapshots and self.daily_snapshots[-1]["date"][:10] == today:
            self.daily_snapshots[-1] = snapshot
        else:
            self.daily_snapshots.append(snapshot)

        self._save_soft()

    def get_summary(self, prices: Dict[str, float] = None) -> dict:
        """Get current portfolio summary."""
        prices = prices or {}

        open_value = sum(
            prices.get(t, pos.entry_price) * pos.shares
            for t, pos in self.positions.items()
        )
        total = self.cash + open_value

        closed_trades = [t for t in self.trade_log if t["action"] == "SELL"]
        winning = [t for t in closed_trades if t.get("pnl", 0) > 0]
        losing = [t for t in closed_trades if t.get("pnl", 0) < 0]

        return {
            "initial_capital": self.initial_capital,
            "cash": self.cash,
            "positions_value": open_value,
            "total_value": total,
            "total_return_pct": (total - self.initial_capital) / self.initial_capital * 100,
            "open_positions": len(self.positions),
            "total_closed_trades": len(closed_trades),
            "winning_trades": len(winning),
            "losing_trades": len(losing),
            "win_rate": len(winning) / len(closed_trades) * 100 if closed_trades else 0,
            "total_pnl": sum(t.get("pnl", 0) for t in closed_trades),
            "days_running": len(self.daily_snapshots),
        }

    def backup_ledger(self, label: str) -> List[Path]:
        """Copy state.json and trades.csv to <name>.<label>-<timestamp> in the
        state directory. Returns the copies made (none for a new ledger)."""
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        copies = []
        for name in (STATE_FILE, "trades.csv"):
            src = self.state_dir / name
            try:
                data = src.read_bytes()
            except FileNotFoundError:
                continue
            dst = src.with_name(f"{name}.{label}-{stamp}")
            _atomic_write(dst, data, like=src)
            copies.append(dst)
        return copies

    def reset(self):
        """Reset all paper trading state."""
        self.cash = self.initial_capital
        self.positions = {}
        self.trade_log = []
        self.daily_snapshots = []
        self._resend = {}
        self._save()
