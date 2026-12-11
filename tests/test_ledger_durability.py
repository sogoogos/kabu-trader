"""The ledger file survives an interrupted write and is never silently lost.

Regression for issue #39: state.json was rewritten in place (truncate, then
write), so a write cut short left a file that no longer parsed and the next
start crashed on it; it was rewritten on every signal whether or not anything
had changed; and `report --reset` erased whatever ledger the config pointed
at. No network, no broker. Amounts are made up.
"""

import csv
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kabu_trader import cli, paper_trader
from kabu_trader.paper_trader import LedgerError, PaperTrader

try:
    import resource
except ImportError:  # not on Windows
    resource = None

REPO_ROOT = Path(__file__).resolve().parents[1]
TS = "2026-12-10 10:00:00"
CFG = {"initial_capital": 1000000, "commission_rate": 0.001,
       "position_size_pct": 0.2, "max_positions": 3, "shares_per_lot": 100,
       "stop_loss_pct": 0.05, "take_profit_pct": 0.5, "atr_stop_enabled": False,
       "trailing_stop_enabled": True, "trailing_stop_activate_pct": 0.05,
       "trailing_stop_distance_pct": 0.03, "max_hold_days": 0,
       "reentry_cooldown_days": 0}


def _trader(tmp, **kw):
    return PaperTrader(CFG, state_dir=Path(tmp), **kw)


def _ledger_with_position(tmp):
    """A ledger holding 200 x 7203.T bought at 1,000, saved to disk."""
    t = _trader(tmp)
    action = t.process_signal("7203.T", "Toyota", "STRONG_BUY", 8, 1000.0,
                              ["made-up reason"], TS)
    assert action and action["shares"] == 200, action
    return t


def _files(tmp):
    return sorted(p.name for p in Path(tmp).iterdir())


def _temp_files(tmp):
    return [n for n in _files(tmp) if n.endswith(".tmp")]


class _CountWrites:
    """Counts replacements of each file made through _atomic_write."""

    def __enter__(self):
        self.names = []
        real = paper_trader._atomic_write

        def counting(path, data):
            self.names.append(Path(path).name)
            return real(path, data)

        self._patch = mock.patch.object(paper_trader, "_atomic_write", counting)
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()

    def of(self, name):
        return self.names.count(name)


# Runs in a child process: grow the ledger, cap the size of any file this
# process may write, then save. The cap makes the write stop part-way, which
# is what a full disk does. Python ignores SIGXFSZ, so the write raises
# OSError; with the default action restored the process is killed mid-write.
_CUT_SHORT = """
import resource, signal, sys
from pathlib import Path
from kabu_trader.paper_trader import PaperTrader
cfg = {"initial_capital": 1000000}
t = PaperTrader(cfg, state_dir=Path(sys.argv[1]))
row = {"timestamp": "2026-12-10 10:00:00", "action": "BUY", "ticker": "7203.T",
       "name": "Toyota", "price": 1000.0, "shares": 100, "cost": 100000.0}
t.trade_log.extend(dict(row) for _ in range(300))
if sys.argv[2] == "kill":
    signal.signal(signal.SIGXFSZ, signal.SIG_DFL)
soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
resource.setrlimit(resource.RLIMIT_FSIZE, (1024, hard))
try:
    t._save()
except OSError as e:
    sys.exit(3)
sys.exit(0)
"""


@unittest.skipIf(resource is None, "needs resource.setrlimit")
class InterruptedWriteTests(unittest.TestCase):
    def _run(self, mode):
        with tempfile.TemporaryDirectory() as tmp:
            _ledger_with_position(tmp)
            before = (Path(tmp) / "state.json").read_bytes()
            self.assertGreater(len(before), 400)
            proc = subprocess.run(
                [sys.executable, "-c", _CUT_SHORT, tmp, mode],
                cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
            after = (Path(tmp) / "state.json").read_bytes()
            restarted = _trader(tmp)
            return proc, before, after, restarted, _files(tmp)

    def test_a_write_that_fails_part_way_leaves_the_old_ledger(self):
        proc, before, after, restarted, files = self._run("raise")
        self.assertEqual(proc.returncode, 3, proc.stderr)   # the save did fail
        self.assertEqual(after, before)
        self.assertEqual(restarted.positions["7203.T"].shares, 200)
        self.assertIsNone(restarted.ledger_recovery)
        self.assertEqual([n for n in files if n.endswith(".tmp")], [])

    def test_a_process_killed_mid_write_leaves_the_old_ledger(self):
        proc, before, after, restarted, files = self._run("kill")
        self.assertLess(proc.returncode, 0, proc.stderr)    # died on a signal
        self.assertEqual(after, before)
        self.assertEqual(restarted.positions["7203.T"].shares, 200)
        self.assertIsNone(restarted.ledger_recovery)


class AtomicWriteTests(unittest.TestCase):
    def test_a_failed_write_keeps_the_target_and_removes_the_temp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "state.json"
            target.write_bytes(b"old")
            with mock.patch.object(paper_trader.os, "fsync",
                                   side_effect=OSError(28, "No space left on device")):
                with self.assertRaises(OSError):
                    paper_trader._atomic_write(target, b"new" * 1000)
            self.assertEqual(target.read_bytes(), b"old")
            self.assertEqual(_files(tmp), ["state.json"])

    def test_a_failed_rename_keeps_the_target_and_removes_the_temp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "state.json"
            target.write_bytes(b"old")
            with mock.patch.object(paper_trader.os, "replace",
                                   side_effect=OSError(16, "Device or resource busy")):
                with self.assertRaises(OSError):
                    paper_trader._atomic_write(target, b"new")
            self.assertEqual(target.read_bytes(), b"old")
            self.assertEqual(_files(tmp), ["state.json"])

    def test_the_mode_of_the_replaced_file_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "state.json"
            for mode in (0o640, 0o604, 0o600):
                target.write_bytes(b"old")
                os.chmod(target, mode)
                paper_trader._atomic_write(target, b"new")
                self.assertEqual(stat.S_IMODE(target.stat().st_mode), mode)
                self.assertEqual(target.read_bytes(), b"new")

    def test_a_new_file_gets_the_mode_a_plain_open_would_give(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain = Path(tmp) / "plain"
            with open(plain, "w") as f:
                f.write("x")
            target = Path(tmp) / "state.json"
            paper_trader._atomic_write(target, b"new")
            self.assertEqual(stat.S_IMODE(target.stat().st_mode),
                             stat.S_IMODE(plain.stat().st_mode))

    def test_a_symlink_keeps_pointing_at_the_file_that_was_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            real_dir = Path(tmp) / "real"
            real_dir.mkdir()
            real = real_dir / "state.json"
            real.write_bytes(b"old")
            link = Path(tmp) / "state.json"
            link.symlink_to(real)
            paper_trader._atomic_write(link, b"new")
            self.assertTrue(link.is_symlink())
            self.assertEqual(real.read_bytes(), b"new")
            self.assertEqual(_files(real_dir), ["state.json"])

    def test_a_save_leaves_no_temp_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = _ledger_with_position(tmp)
            t.take_daily_snapshot({"7203.T": 1010.0}, TS)
            self.assertEqual(_temp_files(tmp), [])
            self.assertEqual(_files(tmp), ["state.json", "state.json.prev", "trades.csv"])


class SaveOnlyWhenChangedTests(unittest.TestCase):
    def test_signals_that_change_nothing_do_not_rewrite_the_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = _ledger_with_position(tmp)
            with _CountWrites() as writes:
                for _ in range(50):
                    # held already: a repeated BUY signal is a no-op
                    self.assertIsNone(t.process_signal(
                        "7203.T", "Toyota", "BUY", 5, 1001.0, ["r"], TS))
                    # not held: a SELL signal is a no-op
                    self.assertIsNone(t.process_signal(
                        "6758.T", "Sony", "SELL", -5, 3000.0, ["r"], TS))
            self.assertEqual(writes.names, [])

    def test_a_change_is_written_and_the_file_before_it_becomes_the_previous_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = _ledger_with_position(tmp)
            before = (Path(tmp) / "state.json").read_bytes()
            with _CountWrites() as writes:
                t.take_daily_snapshot({"7203.T": 1010.0}, TS)
            self.assertEqual(writes.of("state.json"), 1)
            self.assertEqual(writes.of("state.json.prev"), 1)
            self.assertEqual(writes.of("trades.csv"), 0)   # no new trade
            self.assertEqual((Path(tmp) / "state.json.prev").read_bytes(), before)
            after = json.loads((Path(tmp) / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(len(after["daily_snapshots"]), 1)

    def test_a_restart_with_nothing_changed_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            _ledger_with_position(tmp)
            restarted = _trader(tmp)
            with _CountWrites() as writes:
                restarted._save()
                restarted.process_signal("7203.T", "Toyota", "BUY", 5, 1001.0, ["r"], TS)
            self.assertEqual(writes.names, [])

    def test_a_ledger_written_by_the_old_code_is_recognised_as_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = _ledger_with_position(tmp)
            state = json.loads((Path(tmp) / "state.json").read_text(encoding="utf-8"))
            for name in _files(tmp):
                (Path(tmp) / name).unlink()
            # exactly how _save wrote it before this change
            with open(Path(tmp) / "state.json", "w") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
            restarted = _trader(tmp)
            self.assertEqual(restarted.positions["7203.T"].shares, 200)
            self.assertEqual(restarted.cash, t.cash)
            with _CountWrites() as writes:
                restarted._save()
            self.assertEqual(writes.of("state.json"), 0)

    def test_a_file_replaced_by_someone_else_is_overwritten_as_before(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = _ledger_with_position(tmp)
            path = Path(tmp) / "state.json"
            other = json.loads(path.read_text(encoding="utf-8"))
            other["cash"] = 1.0
            path.write_text(json.dumps(other), encoding="utf-8")
            t._save()
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["cash"], t.cash)

    def test_a_deleted_ledger_is_written_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = _ledger_with_position(tmp)
            (Path(tmp) / "state.json").unlink()
            t._save()
            self.assertEqual(_trader(tmp).positions["7203.T"].shares, 200)

    def test_a_new_high_survives_a_restart_without_any_trade(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = _ledger_with_position(tmp)
            # +4%: a new high, below the 5% that arms the trailing stop
            self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 1040.0}, TS), [])
            self.assertEqual(_trader(tmp).positions["7203.T"].high_water_mark, 1040.0)
            # +8% arms it; a restart, then 3%+ off the high must sell
            self.assertEqual(t.check_stop_loss_take_profit({"7203.T": 1080.0}, TS), [])
            restarted = _trader(tmp)
            self.assertEqual(restarted.positions["7203.T"].high_water_mark, 1080.0)
            sold = restarted.check_stop_loss_take_profit({"7203.T": 1045.0}, TS)
            self.assertEqual([a["reason"] for a in sold], ["trailing_stop"])

    def test_an_exit_check_that_changes_nothing_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = _ledger_with_position(tmp)
            with _CountWrites() as writes:
                for _ in range(20):   # at or below the entry price: no new high
                    self.assertEqual(
                        t.check_stop_loss_take_profit({"7203.T": 990.0}, TS), [])
            self.assertEqual(writes.names, [])


class TradesCsvTests(unittest.TestCase):
    @staticmethod
    def _old_csv(trade_log, path):
        """trades.csv exactly as _save_trades_csv wrote it before this change."""
        fieldnames = [
            "timestamp", "action", "ticker", "name", "price", "shares",
            "cost", "proceeds", "entry_price", "pnl", "pnl_pct",
            "score", "reason", "reasons", "held_since",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for trade in trade_log:
                row = dict(trade)
                if isinstance(row.get("reasons"), list):
                    row["reasons"] = " | ".join(row["reasons"])
                writer.writerow(row)

    def test_the_csv_is_byte_identical_to_the_old_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = _trader(tmp)
            t.process_signal("7203.T", "トヨタ, \"Toyota\"", "STRONG_BUY", 8, 1000.0,
                             ["first reason", "second, with a comma"], TS)
            t.process_signal("7203.T", "トヨタ, \"Toyota\"", "STRONG_SELL", -8, 1100.0,
                             ["r"], "2026-12-11 10:00:00")
            self.assertEqual([r["action"] for r in t.trade_log], ["BUY", "SELL"])
            expected = Path(tmp) / "expected.csv"
            self._old_csv(t.trade_log, expected)
            self.assertEqual((Path(tmp) / "trades.csv").read_bytes(),
                             expected.read_bytes())

    def test_the_csv_is_rewritten_only_when_a_trade_is_added_or_it_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = _ledger_with_position(tmp)
            with _CountWrites() as writes:
                t.take_daily_snapshot({"7203.T": 1010.0}, TS)
                self.assertEqual(writes.of("trades.csv"), 0)
                t.process_signal("7203.T", "Toyota", "STRONG_SELL", -8, 1100.0, ["r"],
                                 "2026-12-11 10:00:00")
                self.assertEqual(writes.of("trades.csv"), 1)
                (Path(tmp) / "trades.csv").unlink()
                t._save()
                self.assertEqual(writes.of("trades.csv"), 2)
            restarted = _trader(tmp)
            with _CountWrites() as writes:
                restarted.take_daily_snapshot({}, "2026-12-11 15:00:00")
            self.assertEqual(writes.of("state.json"), 1)
            self.assertEqual(writes.of("trades.csv"), 0)


class LoadFallbackTests(unittest.TestCase):
    """state.json unusable at start: previous copy, loudly — or refuse."""

    def _two_saves(self, tmp):
        """Ledger with a previous copy: prev holds the BUY, main adds a snapshot."""
        t = _ledger_with_position(tmp)
        t.take_daily_snapshot({"7203.T": 1010.0}, TS)
        main = Path(tmp) / "state.json"
        prev = Path(tmp) / "state.json.prev"
        self.assertNotEqual(main.read_bytes(), prev.read_bytes())
        return main, prev

    def _assert_recovered(self, tmp, notify, reason):
        self.assertEqual(notify.call_count, 1)
        subject, message = notify.call_args[0]
        self.assertIn("previous copy", subject)
        self.assertIn(reason, message)
        self.assertIn("state.json.prev", message)
        self.assertEqual(notify.call_args[1], {"force_email": True})

    def test_a_truncated_ledger_falls_back_to_the_previous_copy_and_alerts(self):
        with tempfile.TemporaryDirectory() as tmp:
            main, prev = self._two_saves(tmp)
            good_prev = prev.read_bytes()
            main.write_bytes(main.read_bytes()[:200])    # cut off mid-document
            notify = mock.Mock(return_value=True)
            t = _trader(tmp, notify=notify)
            self.assertEqual(t.positions["7203.T"].shares, 200)
            self.assertEqual(t.daily_snapshots, [])       # one save older
            self.assertIn("is not a usable ledger", t.ledger_recovery)
            self.assertNotIn("empty ledger was intended", t.ledger_recovery)
            self._assert_recovered(tmp, notify, "is not a usable ledger")
            # loading changed nothing on disk
            self.assertEqual(_files(tmp), ["state.json", "state.json.prev", "trades.csv"])

            # the next save repairs state.json, keeps the damaged file aside
            # and does not put it over the good previous copy
            t.take_daily_snapshot({"7203.T": 1020.0}, TS)
            self.assertEqual(prev.read_bytes(), good_prev)
            aside = [n for n in _files(tmp) if n.startswith("state.json.corrupt-")]
            self.assertEqual(len(aside), 1)
            self.assertEqual(len((Path(tmp) / aside[0]).read_bytes()), 200)
            again = _trader(tmp, notify=notify)
            self.assertIsNone(again.ledger_recovery)
            self.assertEqual(len(again.daily_snapshots), 1)
            self.assertEqual(notify.call_count, 1)        # no second alert

    def test_an_empty_ledger_file_falls_back_to_the_previous_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            main, _ = self._two_saves(tmp)
            main.write_bytes(b"")     # what a crash after the truncate left
            notify = mock.Mock(return_value=True)
            t = _trader(tmp, notify=notify)
            self.assertEqual(t.positions["7203.T"].shares, 200)
            self._assert_recovered(tmp, notify, "is not a usable ledger")

    def test_a_missing_ledger_with_a_previous_copy_loads_the_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            main, _ = self._two_saves(tmp)
            main.unlink()
            notify = mock.Mock(return_value=True)
            t = _trader(tmp, notify=notify)
            self.assertEqual(t.positions["7203.T"].shares, 200)
            self.assertLess(t.cash, CFG["initial_capital"])   # not a fresh ledger
            self._assert_recovered(tmp, notify, "is missing")
            self.assertIn("remove state.json.prev too", t.ledger_recovery)

    def test_valid_json_that_is_not_a_ledger_counts_as_unusable(self):
        for label, damage in (
            ("a list at the top level", lambda s: [s]),
            ("a position without its entry price",
             lambda s: {**s, "positions": {"7203.T": {"ticker": "7203.T", "shares": 200}}}),
            ("positions is not an object", lambda s: {**s, "positions": "none"}),
        ):
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                main, _ = self._two_saves(tmp)
                state = json.loads(main.read_text(encoding="utf-8"))
                main.write_text(json.dumps(damage(state)), encoding="utf-8")
                t = _trader(tmp)
                self.assertIsNotNone(t.ledger_recovery)
                self.assertEqual(t.positions["7203.T"].shares, 200)
                self.assertEqual(t.positions["7203.T"].entry_price, 1000.0)

    def test_without_a_notifier_the_fallback_is_only_printed(self):
        with tempfile.TemporaryDirectory() as tmp:
            main, _ = self._two_saves(tmp)
            main.write_bytes(b"{")
            with mock.patch("builtins.print") as printed:
                t = _trader(tmp)
            self.assertIsNotNone(t.ledger_recovery)
            self.assertIn(t.ledger_recovery, [c.args[0] for c in printed.call_args_list])

    def test_a_failing_notifier_does_not_stop_the_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            main, _ = self._two_saves(tmp)
            main.write_bytes(b"{")
            t = _trader(tmp, notify=mock.Mock(side_effect=RuntimeError("LINE down")))
            self.assertEqual(t.positions["7203.T"].shares, 200)

    def test_a_damaged_ledger_with_no_previous_copy_refuses_to_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            _ledger_with_position(tmp)      # one save only: no previous copy yet
            main = Path(tmp) / "state.json"
            self.assertFalse((Path(tmp) / "state.json.prev").exists())
            main.write_bytes(main.read_bytes()[:200])
            damaged = main.read_bytes()
            with self.assertRaises(LedgerError) as ctx:
                _trader(tmp)
            self.assertIn("does not exist", str(ctx.exception))
            self.assertIn("Not starting with an empty ledger", str(ctx.exception))
            self.assertEqual(main.read_bytes(), damaged)   # left for a human

    def test_both_copies_damaged_refuses_to_start(self):
        for main_bytes in (b"{", None):     # damaged, or missing
            with self.subTest(main=main_bytes), tempfile.TemporaryDirectory() as tmp:
                main, prev = self._two_saves(tmp)
                prev.write_bytes(b"not json")
                if main_bytes is None:
                    main.unlink()
                else:
                    main.write_bytes(main_bytes)
                with self.assertRaises(LedgerError):
                    _trader(tmp)
                self.assertEqual(prev.read_bytes(), b"not json")

    def test_no_files_at_all_is_a_new_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            notify = mock.Mock(return_value=True)
            t = _trader(tmp, notify=notify)
            self.assertEqual(t.cash, CFG["initial_capital"])
            self.assertEqual(t.positions, {})
            self.assertIsNone(t.ledger_recovery)
            notify.assert_not_called()
            self.assertEqual(_files(tmp), [])

    def test_a_good_ledger_ignores_a_damaged_previous_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, prev = self._two_saves(tmp)
            prev.write_bytes(b"not json")
            notify = mock.Mock(return_value=True)
            t = _trader(tmp, notify=notify)
            self.assertIsNone(t.ledger_recovery)
            self.assertEqual(len(t.daily_snapshots), 1)
            notify.assert_not_called()
            # and the next save replaces the damaged copy with a good one
            t.take_daily_snapshot({"7203.T": 1030.0}, "2026-12-11 10:00:00")
            self.assertEqual(len(json.loads(prev.read_text(encoding="utf-8"))
                                 ["daily_snapshots"]), 1)

    def test_a_ledger_damaged_while_running_is_set_aside_not_kept_as_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            main, prev = self._two_saves(tmp)
            t = _trader(tmp)
            good_prev = prev.read_bytes()
            main.write_bytes(b"{ damaged by hand")
            t.take_daily_snapshot({"7203.T": 1030.0}, "2026-12-11 10:00:00")
            self.assertEqual(prev.read_bytes(), good_prev)
            self.assertEqual(len(_trader(tmp).daily_snapshots), 2)
            self.assertEqual(
                len([n for n in _files(tmp) if n.startswith("state.json.corrupt-")]), 1)

    def test_a_previous_copy_that_cannot_be_written_does_not_stop_the_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = _ledger_with_position(tmp)
            real = paper_trader._atomic_write

            def failing(path, data):
                if Path(path).name == "state.json.prev":
                    raise OSError(28, "No space left on device")
                return real(path, data)

            with mock.patch.object(paper_trader, "_atomic_write", failing):
                t.take_daily_snapshot({"7203.T": 1010.0}, TS)
            self.assertEqual(len(_trader(tmp).daily_snapshots), 1)


class ResetTests(unittest.TestCase):
    def _config(self, tmp, **broker):
        return {"market": {"state_dir": tmp}, "backtest": CFG,
                "broker": {"enabled": False, "paper": True, **broker}}

    def _reset(self, tmp, config, confirmed):
        trader = _trader(tmp)
        with mock.patch.object(cli.console, "print") as printed:
            try:
                cli._reset_ledger(config, trader, confirmed=confirmed)
                code = 0
            except SystemExit as e:
                code = e.code
        return code, " ".join(str(c.args[0]) for c in printed.call_args_list)

    def test_without_yes_nothing_is_erased(self):
        with tempfile.TemporaryDirectory() as tmp:
            _ledger_with_position(tmp)
            before = (Path(tmp) / "state.json").read_bytes()
            code, out = self._reset(tmp, self._config(tmp), confirmed=False)
            self.assertEqual(code, 1)
            self.assertIn("--reset --yes", out)
            self.assertIn("1 open position(s)", out)
            self.assertEqual((Path(tmp) / "state.json").read_bytes(), before)
            self.assertEqual(_files(tmp), ["state.json", "trades.csv"])

    def test_with_yes_a_paper_ledger_is_reset_and_a_copy_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            _ledger_with_position(tmp)
            before = (Path(tmp) / "state.json").read_bytes()
            csv_before = (Path(tmp) / "trades.csv").read_bytes()
            code, out = self._reset(tmp, self._config(tmp), confirmed=True)
            self.assertEqual(code, 0)
            fresh = _trader(tmp)
            self.assertEqual(fresh.positions, {})
            self.assertEqual(fresh.cash, CFG["initial_capital"])
            copies = [n for n in _files(tmp) if ".before-reset-" in n]
            self.assertEqual(len(copies), 2)
            by_name = {n.split(".before-reset-")[0]: (Path(tmp) / n).read_bytes()
                       for n in copies}
            self.assertEqual(by_name, {"state.json": before, "trades.csv": csv_before})
            for n in copies:
                self.assertIn(n, out)

    def test_a_live_account_ledger_is_never_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            _ledger_with_position(tmp)
            before = (Path(tmp) / "state.json").read_bytes()
            config = self._config(tmp, enabled=True, paper=False)
            for confirmed in (False, True):
                code, out = self._reset(tmp, config, confirmed=confirmed)
                self.assertEqual(code, 1)
                self.assertIn("live account", out)
            self.assertEqual((Path(tmp) / "state.json").read_bytes(), before)
            self.assertEqual(_files(tmp), ["state.json", "trades.csv"])

    def test_a_broker_paper_account_ledger_can_be_reset_with_yes(self):
        # The paper-to-live cutover in docs/GO_LIVE.md: reset before the
        # config is switched to the live account.
        with tempfile.TemporaryDirectory() as tmp:
            _ledger_with_position(tmp)
            config = self._config(tmp, enabled=True, paper=True)
            self.assertEqual(self._reset(tmp, config, confirmed=False)[0], 1)
            self.assertEqual(self._reset(tmp, config, confirmed=True)[0], 0)
            self.assertEqual(_trader(tmp).positions, {})

    def test_paper_defaults_to_true_when_the_key_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            _ledger_with_position(tmp)
            config = {"market": {"state_dir": tmp}, "backtest": CFG,
                      "broker": {"enabled": True}}
            self.assertEqual(self._reset(tmp, config, confirmed=True)[0], 0)

    def test_the_command_line_needs_both_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "ledger"
            _ledger_with_position(state)
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(json.dumps(
                {**self._config(str(state)), "watchlist_names": {}}), encoding="utf-8")
            before = (state / "state.json").read_bytes()

            def run(*flags):
                argv = ["kabu", "-c", str(cfg_path), "report", *flags]
                with mock.patch.object(sys, "argv", argv), \
                        mock.patch.object(cli.console, "print"):
                    try:
                        cli.main()
                        return 0
                    except SystemExit as e:
                        return e.code

            self.assertEqual(run("--reset"), 1)
            self.assertEqual((state / "state.json").read_bytes(), before)
            self.assertEqual(run("--reset", "--yes"), 0)
            self.assertEqual(_trader(state).positions, {})


if __name__ == "__main__":
    unittest.main()
