"""The monitor never downgrades to paper mode, and `readonly` is enforced.

Regression for issue #40:

1. With broker.enabled true, a broker adapter that could not be built was
   only printed, and the monitor went on with live_broker=None: a pure paper
   simulator on the live ledger (BUYs and SELLs booked, nothing sent).
2. `readonly=True` was stored by the Web API adapter and never read, so a
   "read-only" adapter placed real orders. Now the ledger skips the order
   (log line, no alert per order), the monitor says so once at start, and the
   adapters refuse as a last line of defence.

No network; the monitor, the notifier and the ibind client are fakes.
"""

import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from rich.console import Console

from zoneinfo import ZoneInfo

from kabu_trader import cli
from kabu_trader.brokers import ibkr, ibkr_webapi
from kabu_trader.monitor import Monitor
from kabu_trader.paper_trader import LedgerError, PaperTrader, Position

LEDGER = {
    "initial_capital": 1000000, "cash": 700000,
    "positions": {"7203.T": {
        "ticker": "7203.T", "name": "Toyota", "entry_price": 3000.0,
        "shares": 100, "entry_date": "2026-12-01 09:05:00",
        "signal_score": 0.7, "high_water_mark": 3000.0}},
    "trade_log": [], "daily_snapshots": [], "last_exit": {},
    "pending_orders": {},
}
BACKTEST = {"initial_capital": 1000000, "commission_rate": 0.00088,
            "commission_min": 88, "position_size_pct": 0.1, "max_positions": 3,
            "shares_per_lot": 100, "stop_loss_pct": 0.05,
            "take_profit_pct": 0.15}


_real_sleep = time.sleep
_sleep_guard = None


def _no_long_sleep(seconds):
    """A start-up failure whose alert cannot be recorded waits 30 minutes
    before exiting. A test that reaches that wait without patching time.sleep
    must fail at once, not hang."""
    if seconds >= 60:
        raise AssertionError(f"unexpected {seconds}s sleep in a test")
    _real_sleep(seconds)


def setUpModule():
    global _sleep_guard
    _sleep_guard = mock.patch("time.sleep", _no_long_sleep)
    _sleep_guard.start()


def tearDownModule():
    _sleep_guard.stop()


class FakeMonitor:
    """Stands in for Monitor: records alerts and whether the loop started."""

    market_name = "JP"

    def __init__(self, notify_result=True):
        self.notify_result = notify_result
        self.alerts = []
        self.started = []
        self.paper_trader = None
        self.strategy = mock.MagicMock()
        self.line = mock.MagicMock()

    def _notify(self, subject, message, force_email=False):
        self.alerts.append((subject, message, force_email))
        if isinstance(self.notify_result, Exception):
            raise self.notify_result
        return self.notify_result

    def _order_block_reason(self, side):
        return None

    def run_once(self):
        self.started.append("once")

    def run_continuous(self):
        self.started.append("continuous")


def _quiet():
    """Capture the CLI's console output."""
    buf = io.StringIO()
    return mock.patch.object(
        cli, "console", Console(file=buf, width=200, color_system=None)), buf


class InitLiveBrokerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.marker = self.dir / cli.BROKER_INIT_MARKER
        patcher, self.out = _quiet()
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)

    def _fail(self, monitor, cfg=None):
        cfg = cfg or {"enabled": True, "type": "no-such-broker"}
        with self.assertRaises(SystemExit) as cm:
            cli._init_live_broker(cfg, monitor, self.dir)
        return cm.exception.code

    def test_unknown_type_exits_nonzero_and_alerts_on_both_channels(self):
        m = FakeMonitor()
        self.assertEqual(self._fail(m), cli.BROKER_INIT_EXIT_CODE)
        self.assertNotEqual(cli.BROKER_INIT_EXIT_CODE, 0)
        self.assertEqual(len(m.alerts), 1)
        subject, message, force_email = m.alerts[0]
        self.assertTrue(force_email)
        self.assertIn("NOT started", subject)
        self.assertIn("Unknown broker.type: no-such-broker", message)
        self.assertIn("NOT being managed", message)
        self.assertIn("Failed to init broker", self.out.getvalue())

    def test_missing_ibind_exits_instead_of_running_on_paper(self):
        # The case from the issue: the package is gone after an image rebuild.
        m = FakeMonitor()
        with mock.patch.dict(sys.modules, {"ibind": None}):
            code = self._fail(m, {"enabled": True, "type": "webapi",
                                  "paper": False})
        self.assertEqual(code, cli.BROKER_INIT_EXIT_CODE)
        self.assertIn("ibind is required", m.alerts[0][1])

    def test_restart_loop_sends_one_alert_per_cooldown(self):
        m = FakeMonitor()
        for _ in range(5):          # five restarts in a row
            self._fail(m)
        self.assertEqual(len(m.alerts), 1)

    def test_alert_repeats_after_the_cooldown(self):
        m = FakeMonitor()
        self._fail(m)
        just_inside = time.time() - cli.BROKER_ALERT_COOLDOWN_S + 60
        self.marker.write_text(json.dumps({"alerted_at": just_inside}))
        self._fail(m)
        self.assertEqual(len(m.alerts), 1)
        just_past = time.time() - cli.BROKER_ALERT_COOLDOWN_S - 1
        self.marker.write_text(json.dumps({"alerted_at": just_past}))
        self._fail(m)
        self.assertEqual(len(m.alerts), 2)

    def test_undelivered_alert_is_retried_on_the_next_start(self):
        m = FakeMonitor(notify_result=False)
        self._fail(m)
        self.assertFalse(self.marker.exists())
        self._fail(m)
        self.assertEqual(len(m.alerts), 2)

    def test_notifier_error_does_not_keep_the_monitor_alive(self):
        m = FakeMonitor(notify_result=RuntimeError("LINE timeout"))
        self.assertEqual(self._fail(m), cli.BROKER_INIT_EXIT_CODE)
        self.assertFalse(self.marker.exists())

    def test_unreadable_or_future_marker_alerts(self):
        m = FakeMonitor()
        self.marker.write_text("{not json")
        self._fail(m)
        self.assertEqual(len(m.alerts), 1)
        self.marker.write_text(json.dumps({"alerted_at": time.time() + 86400}))
        self._fail(m)
        self.assertEqual(len(m.alerts), 2)

    def test_unwritable_marker_dir_still_alerts_and_exits(self):
        m = FakeMonitor()
        blocked = self.dir / "a-file"
        blocked.write_text("x")     # marker "directory" is a file
        with mock.patch("time.sleep") as sleep:
            with self.assertRaises(SystemExit) as cm:
                cli._init_live_broker(
                    {"enabled": True, "type": "no-such-broker"}, m, blocked)
        self.assertEqual(cm.exception.code, cli.BROKER_INIT_EXIT_CODE)
        self.assertEqual(len(m.alerts), 1)
        # The alert could not be recorded: the exit waits, so that the restart
        # loop does not send it again every minute.
        sleep.assert_called_once_with(cli.BROKER_ALERT_UNRECORDED_PAUSE_S)

    def test_successful_build_returns_broker_and_clears_the_marker(self):
        m = FakeMonitor()
        self._fail(m)
        self.assertTrue(self.marker.exists())
        sentinel = object()
        with mock.patch.object(cli, "_build_live_broker",
                               return_value=sentinel) as build:
            got = cli._init_live_broker(
                {"enabled": True, "type": "webapi", "paper": False}, m,
                self.dir)
        self.assertIs(got, sentinel)
        self.assertFalse(self.marker.exists())
        self.assertEqual(build.call_args.kwargs["readonly"], False)
        self.assertIn("ENABLED (LIVE) via Web API (OAuth) — orders will be "
                      "submitted", self.out.getvalue())
        # The next failure is a new incident: it alerts at once.
        self._fail(m)
        self.assertEqual(len(m.alerts), 2)

    def _start(self, monitor, readonly):
        cfg = {"enabled": True, "type": "webapi", "paper": False}
        if readonly is not None:
            cfg["readonly"] = readonly
        with mock.patch.object(cli, "_build_live_broker",
                               return_value=object()) as build:
            cli._init_live_broker(cfg, monitor, self.dir)
        return build.call_args.kwargs["readonly"]

    def test_readonly_start_says_so_once_on_both_channels(self):
        m = FakeMonitor()
        self.assertEqual(self._start(m, True), True)
        out = self.out.getvalue()
        self.assertIn("READ-ONLY: no orders will be sent", out)
        self.assertNotIn("orders will be submitted", out)
        (subject, message, force_email), = m.alerts
        self.assertTrue(force_email)
        self.assertIn("READ-ONLY", subject)
        self.assertIn("NOT protected", message)
        for _ in range(5):          # restarts inside the cooldown
            self._start(m, True)
        self.assertEqual(len(m.alerts), 1)

    def test_readonly_notice_repeats_after_the_cooldown_or_a_normal_run(self):
        m = FakeMonitor()
        marker = self.dir / cli.BROKER_READONLY_MARKER
        self._start(m, True)
        marker.write_text(json.dumps(
            {"alerted_at": time.time() - cli.BROKER_ALERT_COOLDOWN_S - 1}))
        self._start(m, True)
        self.assertEqual(len(m.alerts), 2)
        # Back to normal, then read-only again: a new notice at once.
        self._start(m, False)
        self.assertFalse(marker.exists())
        self.assertEqual(len(m.alerts), 2)
        self._start(m, True)
        self.assertEqual(len(m.alerts), 3)

    def test_not_readonly_start_sends_nothing(self):
        for flag in (False, None):
            m = FakeMonitor()
            self.assertEqual(self._start(m, flag), False)
            self.assertEqual(m.alerts, [])

    def test_readonly_notice_failure_does_not_stop_the_start(self):
        for result in (False, RuntimeError("LINE timeout")):
            m = FakeMonitor(notify_result=result)
            self.assertEqual(self._start(m, True), True)
            self.assertFalse((self.dir / cli.BROKER_READONLY_MARKER).exists())


class _CmdMonitorCase(unittest.TestCase):
    """cmd_monitor end to end on a temporary ledger."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.ledger = self.dir / "state.json"
        self.ledger.write_text(json.dumps(LEDGER))
        self.monitor = FakeMonitor()
        patcher, self.out = _quiet()
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, broker_cfg, build=None):
        config = {"market": {"state_dir": str(self.dir), "name": "JP"},
                  "backtest": dict(BACKTEST), "broker": broker_cfg}
        args = mock.Mock(config=None, paper=True, once=True)
        fake_ml = mock.MagicMock()
        fake_ml.MLPredictor.return_value.load.return_value = False
        patches = [
            mock.patch.object(cli, "load_config", return_value=config),
            mock.patch.object(cli, "Monitor", return_value=self.monitor),
            mock.patch.dict(sys.modules, {"kabu_trader.ml_model": fake_ml}),
        ]
        if build is not None:
            patches.append(mock.patch.object(cli, "_build_live_broker", build))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        cli.cmd_monitor(args)


class CmdMonitorTests(_CmdMonitorCase):
    def test_failed_build_never_opens_the_ledger_or_starts_the_loop(self):
        before = self.ledger.read_bytes()
        with self.assertRaises(SystemExit) as cm:
            self._run({"enabled": True, "paper": False,
                       "type": "no-such-broker"})
        self.assertEqual(cm.exception.code, cli.BROKER_INIT_EXIT_CODE)
        self.assertIsNone(self.monitor.paper_trader)
        self.assertEqual(self.monitor.started, [])
        self.assertEqual(self.ledger.read_bytes(), before)
        self.assertEqual(len(self.monitor.alerts), 1)

    def test_broker_disabled_still_runs_as_plain_paper(self):
        # Neighbour case: paper trading without a broker is unchanged.
        self._run({"enabled": False, "type": "no-such-broker"})
        trader = self.monitor.paper_trader
        self.assertIsNotNone(trader)
        self.assertIsNone(trader.live_broker)
        self.assertEqual(self.monitor.started, ["once"])
        self.assertEqual(self.monitor.alerts, [])
        self.assertFalse((self.dir / cli.BROKER_INIT_MARKER).exists())

    def test_built_broker_is_wired_into_the_ledger(self):
        broker = object()
        self._run({"enabled": True, "paper": False, "type": "webapi"},
                  build=mock.Mock(return_value=broker))
        trader = self.monitor.paper_trader
        self.assertIs(trader.live_broker, broker)
        self.assertEqual(self.monitor.started, ["once"])
        self.assertEqual(self.monitor.alerts, [])

    def test_alerts_and_the_session_gate_are_wired_only_with_a_broker(self):
        # With a broker: order failures alert through the monitor, and every
        # order asks the monitor's session gate first.
        self._run({"enabled": True, "paper": False, "type": "webapi"},
                  build=mock.Mock(return_value=object()))
        trader = self.monitor.paper_trader
        self.assertEqual(trader._notify_cb, self.monitor._notify)
        self.assertEqual(trader._order_gate, self.monitor._order_block_reason)
        # And the exchange's calendar (the monitor's market is JP): the
        # year-end break is no trading day, though a weekday.
        from datetime import date
        self.assertEqual([trader._trading_day(date(2026, 12, d)) for d in (30, 31)],
                         [True, False])

    def test_a_plain_paper_ledger_gets_neither_alerts_nor_a_session_gate(self):
        self._run({"enabled": False})
        trader = self.monitor.paper_trader
        self.assertIsNone(trader._notify_cb)
        self.assertIsNone(trader._order_gate)
        self.assertIsNone(trader._trading_day)


class LedgerUnusableTests(_CmdMonitorCase):
    """state.json and its previous copy both unusable: alert and exit 2.

    PaperTrader raises LedgerError for this. Before, that was a traceback and
    a restart about once a minute with nobody told.
    """

    LIVE = {"enabled": True, "paper": False, "type": "webapi"}
    PAPER = {"enabled": False}

    def _damage(self, previous=None):
        self.ledger.write_bytes(b'{"cash": 12')
        if previous is not None:
            (self.dir / "state.json.prev").write_bytes(previous)

    def _start(self, broker_cfg):
        build = mock.Mock(return_value=_CountingBroker(readonly=False))
        try:
            self._run(broker_cfg, build=build)
        except SystemExit as e:
            return e.code
        return 0

    def test_both_copies_unusable_alerts_and_exits_before_the_loop(self):
        for label, cfg in (("live", self.LIVE), ("paper", self.PAPER)):
            with self.subTest(label):
                self.setUp()
                self._damage(previous=b"not json")
                before = {p.name: p.read_bytes() for p in self.dir.iterdir()}
                self.assertEqual(self._start(cfg), cli.LEDGER_EXIT_CODE)
                self.assertIsNone(self.monitor.paper_trader)
                self.assertEqual(self.monitor.started, [])
                (subject, message, force_email), = self.monitor.alerts
                self.assertIn("Monitor NOT started: ledger unusable", subject)
                self.assertIn("state.json", message)
                self.assertIn("NOT being managed", message)
                self.assertTrue(force_email)
                after = {p.name: p.read_bytes() for p in self.dir.iterdir()}
                marker = after.pop(cli.LEDGER_MARKER)
                self.assertEqual(after, before)             # ledger files untouched
                self.assertIn("alerted_at", json.loads(marker))

    def test_no_previous_copy_at_all_is_the_same(self):
        self._damage()
        self.assertEqual(self._start(self.LIVE), cli.LEDGER_EXIT_CODE)
        self.assertEqual(len(self.monitor.alerts), 1)
        self.assertEqual(self.monitor.started, [])

    def test_a_restart_loop_alerts_once_per_cooldown(self):
        self._damage(previous=b"not json")
        for _ in range(5):
            self.assertEqual(self._start(self.LIVE), cli.LEDGER_EXIT_CODE)
        self.assertEqual(len(self.monitor.alerts), 1)
        later = time.time() + cli.BROKER_ALERT_COOLDOWN_S + 1
        with mock.patch("time.time", return_value=later):
            self.assertEqual(self._start(self.LIVE), cli.LEDGER_EXIT_CODE)
            self.assertEqual(self._start(self.LIVE), cli.LEDGER_EXIT_CODE)
        self.assertEqual(len(self.monitor.alerts), 2)

    def test_an_undelivered_alert_is_tried_again_on_the_next_start(self):
        self._damage(previous=b"not json")
        self.monitor.notify_result = False
        self.assertEqual(self._start(self.LIVE), cli.LEDGER_EXIT_CODE)
        self.assertFalse((self.dir / cli.LEDGER_MARKER).exists())
        self.monitor.notify_result = RuntimeError("LINE down")
        self.assertEqual(self._start(self.LIVE), cli.LEDGER_EXIT_CODE)   # still exits
        self.monitor.notify_result = True
        self.assertEqual(self._start(self.LIVE), cli.LEDGER_EXIT_CODE)
        self.assertEqual(len(self.monitor.alerts), 3)
        self.assertTrue((self.dir / cli.LEDGER_MARKER).exists())

    def test_a_ledger_that_loads_clears_the_marker_and_alerts_nothing(self):
        self._damage(previous=b"not json")
        self.assertEqual(self._start(self.LIVE), cli.LEDGER_EXIT_CODE)
        self.assertTrue((self.dir / cli.LEDGER_MARKER).exists())
        self.ledger.write_text(json.dumps(LEDGER))        # the operator restores it
        self.monitor.alerts.clear()
        self.assertEqual(self._start(self.LIVE), 0)
        self.assertEqual(self.monitor.started, ["once"])
        self.assertEqual(self.monitor.alerts, [])
        self.assertFalse((self.dir / cli.LEDGER_MARKER).exists())
        self.assertFalse(self.monitor.paper_trader.orders_on_hold)
        # ... so the next failure alerts at once, not after the cooldown
        self._damage(previous=b"not json")
        self.assertEqual(self._start(self.LIVE), cli.LEDGER_EXIT_CODE)
        self.assertEqual(len(self.monitor.alerts), 1)

    def test_a_usable_previous_copy_starts_on_hold_instead_of_exiting(self):
        # Neighbour case: only state.json is damaged. The monitor starts, on
        # hold, and that alert comes from the ledger itself.
        self._damage(previous=json.dumps(LEDGER).encode())
        self.assertEqual(self._start(self.LIVE), 0)
        self.assertEqual(self.monitor.started, ["once"])
        self.assertTrue(self.monitor.paper_trader.orders_on_hold)
        (subject, message, force_email), = self.monitor.alerts
        self.assertIn("previous copy", subject)
        self.assertIn("NO ORDERS ARE SENT", message)
        self.assertFalse((self.dir / cli.LEDGER_MARKER).exists())

    def _unwritable_markers(self):
        """Marker files cannot be written, as on a read-only or full disk."""
        real = Path.write_text

        def write_text(path, *a, **kw):
            if path.name in (cli.LEDGER_MARKER, cli.BROKER_INIT_MARKER):
                raise OSError(30, "Read-only file system")
            return real(path, *a, **kw)

        return mock.patch.object(Path, "write_text", write_text)

    def test_an_alert_that_cannot_be_recorded_slows_the_restart_loop(self):
        self._damage(previous=b"not json")
        with self._unwritable_markers(), mock.patch("time.sleep") as sleep:
            for _ in range(3):
                self.assertEqual(self._start(self.LIVE), cli.LEDGER_EXIT_CODE)
        self.assertEqual(len(self.monitor.alerts), 3)       # nothing remembers them
        self.assertEqual([c.args for c in sleep.call_args_list],
                         [(cli.BROKER_ALERT_UNRECORDED_PAUSE_S,)] * 3)
        self.assertFalse((self.dir / cli.LEDGER_MARKER).exists())
        self.assertGreaterEqual(cli.BROKER_ALERT_UNRECORDED_PAUSE_S, 30 * 60)

    def test_a_recorded_or_undelivered_alert_exits_at_once(self):
        self._damage(previous=b"not json")
        with mock.patch("time.sleep") as sleep:
            self.assertEqual(self._start(self.LIVE), cli.LEDGER_EXIT_CODE)   # recorded
            self.assertEqual(self._start(self.LIVE), cli.LEDGER_EXIT_CODE)   # not due
            (self.dir / cli.LEDGER_MARKER).unlink()
            self.monitor.notify_result = False                               # undelivered
            with self._unwritable_markers():
                self.assertEqual(self._start(self.LIVE), cli.LEDGER_EXIT_CODE)
        sleep.assert_not_called()

    def test_a_failed_broker_build_slows_the_loop_the_same_way(self):
        with self._unwritable_markers(), mock.patch("time.sleep") as sleep:
            with self.assertRaises(SystemExit) as cm:
                self._run({"enabled": True, "paper": False, "type": "no-such-broker"})
        self.assertEqual(cm.exception.code, cli.BROKER_INIT_EXIT_CODE)
        self.assertEqual(len(self.monitor.alerts), 1)
        sleep.assert_called_once_with(cli.BROKER_ALERT_UNRECORDED_PAUSE_S)

    def test_other_errors_while_opening_the_ledger_are_not_swallowed(self):
        with mock.patch.object(PaperTrader, "_load", side_effect=RuntimeError("bug")):
            with self.assertRaises(RuntimeError):
                self._start(self.LIVE)
        self.assertEqual(self.monitor.alerts, [])

    def test_the_marker_sits_next_to_the_ledger_for_a_relative_state_dir(self):
        from kabu_trader.paper_trader import DEFAULT_DATA_DIR, PROJECT_ROOT
        self.assertEqual(cli._ledger_dir(None), DEFAULT_DATA_DIR)
        self.assertEqual(cli._ledger_dir(Path("paper_trading_x")),
                         PROJECT_ROOT / "paper_trading_x")
        self.assertEqual(cli._ledger_dir(self.dir), self.dir)
        self.assertTrue(issubclass(LedgerError, RuntimeError))


class _CountingBroker:
    """Holds 100 shares of 7203.T; refuses orders like a read-only adapter."""

    def __init__(self, readonly):
        self.readonly = readonly
        self.placed = []
        self.cancelled = []

    def get_positions(self, fresh=False):
        return [{"ticker": "7203.T", "shares": 100}]

    def get_position_shares(self, ticker, fresh=True):
        return 100 if ticker == "7203.T" else 0

    def get_account_summary(self):
        return {"AvailableFunds": 10_000_000.0}

    def get_orders(self):
        return []

    def place_order(self, **kw):
        if self.readonly:
            raise PermissionError("broker.readonly is true")
        self.placed.append(kw)
        return {"order_id": str(len(self.placed)), "status": "Filled",
                "filled_shares": kw["shares"], "avg_fill_price": 900.0}


class ReadonlyLedgerTests(unittest.TestCase):
    """A read-only broker: nothing sent, nothing booked, no alert per order."""

    TS = "2026-12-10 10:00:00"
    CFG = dict(BACKTEST, position_size_pct=0.2, atr_stop_enabled=False,
               trailing_stop_enabled=False, max_hold_days=0,
               reentry_cooldown_days=0)

    def _trader(self, broker):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        notify = mock.MagicMock()
        t = PaperTrader(self.CFG, state_dir=Path(tmp.name), live_broker=broker,
                        notify=notify)
        t.positions["7203.T"] = Position(
            "7203.T", "Toyota", 1000.0, 100, "2026-12-08 10:00:00", 5, [])
        return t, notify

    def test_due_stop_is_skipped_quietly_on_every_tick(self):
        b = _CountingBroker(readonly=True)
        t, notify = self._trader(b)
        for _ in range(5):          # five fast-stop ticks, stop is due
            self.assertEqual(
                t.check_stop_loss_take_profit({"7203.T": 900.0}, self.TS), [])
        self.assertEqual(b.placed, [])
        self.assertEqual(notify.call_count, 0)
        self.assertEqual(t.positions["7203.T"].shares, 100)
        self.assertEqual(t.pending_orders, {})

    def test_buy_is_skipped_quietly_and_not_marked_rejected(self):
        b = _CountingBroker(readonly=True)
        t, notify = self._trader(b)
        got = t._buy("6758.T", "Sony", 1500.0, 5, ["test"], self.TS)
        self.assertIsNone(got)
        self.assertNotIn("6758.T", t.positions)
        self.assertEqual(notify.call_count, 0)
        self.assertEqual(t._buy_rejected_on, {})

    def test_same_ledger_trades_when_not_readonly(self):
        b = _CountingBroker(readonly=False)
        t, notify = self._trader(b)
        (trade,) = t.check_stop_loss_take_profit({"7203.T": 900.0}, self.TS)
        self.assertEqual(trade["shares"], 100)
        self.assertEqual([o["side"] for o in b.placed], ["SELL"])
        self.assertNotIn("7203.T", t.positions)
        # ... and the BUY of the read-only test goes through here.
        self.assertIsNotNone(
            t._buy("6758.T", "Sony", 1500.0, 5, ["test"], self.TS))
        self.assertEqual([o["side"] for o in b.placed], ["SELL", "BUY"])
        self.assertIn("6758.T", t.positions)

    def test_mock_broker_attribute_does_not_count_as_readonly(self):
        # mock.MagicMock().readonly is a truthy Mock; only a real True blocks.
        broker = mock.MagicMock()
        t, _ = self._trader(broker)
        self.assertFalse(t._order_blocked("SELL", "7203.T"))
        broker.readonly = True
        self.assertTrue(t._order_blocked("SELL", "7203.T"))


class DailySummaryTests(unittest.TestCase):
    """The start-up notice is sent once; the daily summary keeps saying it."""

    def _summary(self, readonly, on_hold=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        if on_hold:      # state.json damaged, a usable previous copy next to it
            (Path(tmp.name) / "state.json").write_bytes(b"{")
            (Path(tmp.name) / "state.json.prev").write_text(json.dumps(LEDGER))
        m = Monitor.__new__(Monitor)
        m.market_name = "JP"
        m.currency_symbol = "¥"
        m.tz = ZoneInfo("Asia/Tokyo")
        m.monitor_config = {"trading_hours_end": "00:00"}
        m._last_summary_date = ""
        m.line = mock.Mock(enabled=True)
        m.console = mock.MagicMock()
        m.fetcher = mock.Mock()
        m.fetcher.get_cached.return_value = None
        m.paper_trader = PaperTrader(
            dict(BACKTEST), state_dir=Path(tmp.name),
            live_broker=_CountingBroker(readonly=readonly))
        sent = []
        m._notify = lambda subject, msg, force_email=False: sent.append(msg) or True
        with mock.patch.object(Monitor, "_is_trading_day", return_value=True):
            m._send_daily_summary()
        (msg,) = sent
        return msg

    def test_readonly_run_is_flagged_in_every_daily_summary(self):
        self.assertIn("READ-ONLY: no orders are sent", self._summary(True))

    def test_normal_run_has_no_such_line(self):
        msg = self._summary(False)
        self.assertNotIn("READ-ONLY", msg)
        self.assertNotIn("ON HOLD", msg)
        self.assertIn("Daily Summary", msg)

    def test_a_ledger_on_hold_is_flagged_in_every_daily_summary(self):
        msg = self._summary(False, on_hold=True)
        self.assertIn("ON HOLD: the ledger was loaded from its previous copy", msg)
        self.assertNotIn("READ-ONLY", msg)



class _FakeResult:
    def __init__(self, data):
        self.data = data


class WebApiReadonlyTests(unittest.TestCase):
    def _broker(self, readonly):
        fake_ibind = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"ibind": fake_ibind}):
            b = ibkr_webapi.IBKRWebAPIBroker(account_id="U0", paper=False,
                                             readonly=readonly)
        client = mock.MagicMock()
        client.place_order.return_value = _FakeResult(
            [{"order_id": "1", "order_status": "Submitted"}])
        client.order_status.return_value = _FakeResult(
            {"order_status": "Filled", "cum_fill": "100.0",
             "average_price": "3000.0"})
        client.cancel_order.return_value = _FakeResult(
            {"msg": "Request was submitted", "order_id": 1})
        b._client = client
        b._ensure_brokerage_session = lambda c=None: None
        b._conid_cache["7203.T"] = 123
        return b, client, fake_ibind

    def test_readonly_refuses_orders_before_touching_the_client(self):
        b, client, fake_ibind = self._broker(readonly=True)
        with mock.patch.dict(sys.modules, {"ibind": fake_ibind}), \
                mock.patch.object(ibkr_webapi.time, "sleep"):
            for side in ("BUY", "SELL", "STRONG_BUY"):
                with self.assertRaises(PermissionError) as cm:
                    b.place_order("7203.T", side, 100)
                self.assertIn("readonly", str(cm.exception))
            with self.assertRaises(PermissionError):
                b.cancel_order("1")
        self.assertEqual(client.mock_calls, [])

    def test_not_readonly_still_places_and_cancels(self):
        b, client, fake_ibind = self._broker(readonly=False)
        with mock.patch.dict(sys.modules, {"ibind": fake_ibind}), \
                mock.patch.object(ibkr_webapi.time, "sleep"):
            r = b.place_order("7203.T", "SELL", 100)
            self.assertTrue(b.cancel_order("1"))
        self.assertEqual((r["status"], r["filled_shares"]), ("Filled", 100))
        self.assertEqual(client.place_order.call_count, 1)
        self.assertEqual(client.cancel_order.call_count, 1)


class TwsReadonlyTests(unittest.TestCase):
    def _broker(self, readonly):
        fake_ib_insync = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"ib_insync": fake_ib_insync}):
            b = ibkr.IBKRBroker(paper=False, readonly=readonly)
        b._ensure = mock.Mock()
        return b, fake_ib_insync

    def test_readonly_refuses_orders_before_touching_the_connection(self):
        b, fake_ib_insync = self._broker(readonly=True)
        with mock.patch.dict(sys.modules, {"ib_insync": fake_ib_insync}):
            with self.assertRaises(PermissionError):
                b.place_order("7203.T", "SELL", 100)
            with self.assertRaises(PermissionError):
                b.cancel_order(1)
        b._ensure.assert_not_called()
        self.assertEqual(b._ib.mock_calls, [])

    def test_not_readonly_reaches_the_connection(self):
        b, fake_ib_insync = self._broker(readonly=False)
        b._ib.openTrades.return_value = []
        with mock.patch.dict(sys.modules, {"ib_insync": fake_ib_insync}):
            self.assertFalse(b.cancel_order(1))
        b._ensure.assert_called_once()
        b._ib.openTrades.assert_called_once()


if __name__ == "__main__":
    unittest.main()
