"""A BUY the veto blocks is counted, by gate, once per full cycle.

A BUY / STRONG_BUY that _buy_vetoed turns into HOLD left no trace: HOLD is
not alerted, not written to signals.json and not logged. A day without a BUY
could not be told apart: nothing scored high enough, or the gates blocked
what did. The strategy now says which gates blocked a signal, and the monitor
prints one line per full cycle and adds the count to signals.json.

The veto itself must not change: the reasons and the decisions are pinned
here as they were. No network.
"""

import contextlib
import importlib.util
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from kabu_trader import strategy as strategy_mod
from kabu_trader.monitor import Monitor
from kabu_trader.strategy import VETO_KINDS, Signal, SwingCompositeStrategy, TradeSignal

REPO = Path(__file__).resolve().parent.parent

# One row per case: (Close, RSI, BB_upper, ML_proba)
CLEAR = (100.0, 60.0, 110.0, 0.60)


def frame(*rows):
    close, rsi, upper, proba = zip(*rows)
    return pd.DataFrame(
        {"Close": close, "RSI": rsi, "BB_upper": upper, "ML_proba": proba,
         "ATR": [2.0] * len(rows)},
        index=pd.date_range("2026-12-01", periods=len(rows)))


def strat(**params):
    return SwingCompositeStrategy(dict(params))


class VetoGateTests(unittest.TestCase):
    """_buy_veto_gates names the gates; _buy_vetoed is what it always was."""

    def gates(self, s, row):
        df = frame(row)
        found = s._buy_veto_gates(df, 0)
        # _buy_vetoed is the same gates joined into one reason.
        vetoed, reason = s._buy_vetoed(df, 0)
        self.assertEqual(vetoed, bool(found))
        self.assertEqual(reason, "BUY blocked: " + ", ".join(t for _, t in found) if found else "")
        return found

    def test_nothing_blocks(self):
        self.assertEqual(self.gates(strat(), CLEAR), [])
        self.assertEqual(strat()._buy_vetoed(frame(CLEAR), 0), (False, ""))

    def test_each_gate_alone_with_the_reason_as_before(self):
        cases = [
            ("ml", (100.0, 60.0, 110.0, 0.30), "ML bearish (30% < 45%)"),
            ("rsi", (100.0, 75.0, 110.0, 0.60), "RSI overbought (75 > 70)"),
            ("bollinger", (111.0, 60.0, 110.0, 0.60), "price above upper Bollinger Band"),
        ]
        for kind, row, text in cases:
            with self.subTest(kind):
                self.assertEqual(self.gates(strat(), row), [(kind, text)])
                self.assertEqual(strat()._buy_vetoed(frame(row), 0), (True, "BUY blocked: " + text))

    def test_regime_gate_and_its_fallback_reason(self):
        s = strat()
        s.regime_risk_off, s.regime_reason = True, "risk-off: VIX 30.0 > 25.0"
        self.assertEqual(self.gates(s, CLEAR), [("regime", "risk-off: VIX 30.0 > 25.0")])
        s.regime_reason = ""
        self.assertEqual(self.gates(s, CLEAR), [("regime", "market risk-off")])
        self.assertEqual(s._buy_vetoed(frame(CLEAR), 0), (True, "BUY blocked: market risk-off"))

    def test_all_gates_come_in_the_order_of_veto_kinds(self):
        s = strat()
        s.regime_risk_off, s.regime_reason = True, "risk-off: US -2.0%"
        found = self.gates(s, (111.0, 75.0, 110.0, 0.30))
        self.assertEqual([k for k, _ in found], list(VETO_KINDS))
        self.assertEqual(
            s._buy_vetoed(frame((111.0, 75.0, 110.0, 0.30)), 0),
            (True, "BUY blocked: risk-off: US -2.0%, ML bearish (30% < 45%), "
                   "RSI overbought (75 > 70), price above upper Bollinger Band"))

    def test_boundaries_do_not_block(self):
        # At the limit is not past it.
        self.assertEqual(self.gates(strat(), (100.0, 70.0, 100.0, 0.45)), [])
        # Just past each limit.
        self.assertEqual([k for k, _ in self.gates(strat(), (100.0, 70.01, 110.0, 0.60))], ["rsi"])
        self.assertEqual([k for k, _ in self.gates(strat(), (100.0, 60.0, 110.0, 0.4499))], ["ml"])
        self.assertEqual([k for k, _ in self.gates(strat(), (100.01, 60.0, 100.0, 0.60))], ["bollinger"])

    def test_missing_values_do_not_block(self):
        nan = float("nan")
        self.assertEqual(self.gates(strat(), (100.0, nan, nan, nan)), [])

    def test_settings_switch_the_gates_off(self):
        hot = (111.0, 75.0, 110.0, 0.30)
        self.assertEqual([k for k, _ in self.gates(strat(buy_veto_ml_proba_below=0), hot)],
                         ["rsi", "bollinger"])
        self.assertEqual([k for k, _ in self.gates(strat(buy_veto_ml_proba_below=None), hot)],
                         ["rsi", "bollinger"])
        self.assertEqual([k for k, _ in self.gates(strat(buy_veto_overbought=False), hot)], ["ml"])
        self.assertEqual([k for k, _ in self.gates(strat(rsi_overbought=80), hot)], ["ml", "bollinger"])
        self.assertEqual(self.gates(strat(buy_veto_ml_proba_below=0.25), (100.0, 60.0, 110.0, 0.30)), [])


class LatestSignalTests(unittest.TestCase):
    """get_latest_signal: same signal as before, plus what was blocked."""

    def latest(self, score, row, s=None):
        s = s or strat()
        df = frame(CLEAR, row)
        with mock.patch.object(strategy_mod.indicators, "compute_all", side_effect=lambda d, *a: d), \
                mock.patch.object(s, "_add_ml_predictions", side_effect=lambda d: d), \
                mock.patch.object(s, "_score_row", return_value=(score, ["scored"])):
            return s.get_latest_signal(df, "1111.T")

    def test_blocked_buy_becomes_hold_and_says_what_blocked_it(self):
        sig = self.latest(5, (100.0, 75.0, 110.0, 0.30))
        self.assertIs(sig.signal, Signal.HOLD)
        self.assertEqual(sig.vetoed_from, "BUY")
        self.assertEqual(sig.veto_kinds, ["ml", "rsi"])
        self.assertEqual(sig.reasons, ["scored", "BUY blocked: ML bearish (30% < 45%), RSI overbought (75 > 70)"])
        self.assertEqual((sig.score, sig.price, sig.atr), (5, 100.0, 2.0))

    def test_blocked_strong_buy_is_told_apart(self):
        sig = self.latest(7, (111.0, 60.0, 110.0, 0.60))
        self.assertIs(sig.signal, Signal.HOLD)
        self.assertEqual((sig.vetoed_from, sig.veto_kinds), ("STRONG_BUY", ["bollinger"]))

    def test_regime_blocks_every_buy(self):
        s = strat()
        s.regime_risk_off, s.regime_reason = True, "risk-off: VIX 30.0 > 25.0"
        sig = self.latest(4, CLEAR, s)
        self.assertIs(sig.signal, Signal.HOLD)
        self.assertEqual((sig.vetoed_from, sig.veto_kinds), ("BUY", ["regime"]))

    def test_a_buy_that_passes_carries_nothing(self):
        for score, want in ((4, Signal.BUY), (7, Signal.STRONG_BUY)):
            sig = self.latest(score, CLEAR)
            self.assertIs(sig.signal, want)
            self.assertEqual((sig.vetoed_from, sig.veto_kinds, sig.reasons), (None, [], ["scored"]))

    def test_sell_and_plain_hold_are_never_blocked_buys(self):
        hot = (111.0, 75.0, 110.0, 0.30)
        s = strat()
        s.regime_risk_off = True
        for score, want in ((-4, Signal.SELL), (-7, Signal.STRONG_SELL), (3, Signal.HOLD), (0, Signal.HOLD)):
            sig = self.latest(score, hot, s)
            self.assertIs(sig.signal, want)
            self.assertEqual((sig.vetoed_from, sig.veto_kinds, sig.reasons), (None, [], ["scored"]))

    def test_signals_do_not_share_one_list(self):
        a = TradeSignal("A", Signal.HOLD, 0, 1.0, [], pd.Timestamp("2026-12-01"))
        b = TradeSignal("B", Signal.HOLD, 0, 1.0, [], pd.Timestamp("2026-12-01"))
        a.veto_kinds.append("ml")
        self.assertEqual((b.veto_kinds, b.vetoed_from, a.atr), ([], None, None))

    def test_backtest_path_still_skips_a_blocked_row(self):
        s = strat()
        df = frame(CLEAR, CLEAR, (100.0, 75.0, 110.0, 0.60), CLEAR)
        with mock.patch.object(strategy_mod.indicators, "compute_all", side_effect=lambda d, *a: d), \
                mock.patch.object(s, "_add_ml_predictions", side_effect=lambda d: d), \
                mock.patch.object(s, "_score_row", return_value=(5, ["scored"])):
            got = s.analyze(df, "1111.T")
        # Rows 1 and 3 pass; row 2 is overbought and is left out.
        self.assertEqual([g.timestamp for g in got], [df.index[1], df.index[3]])
        self.assertTrue(all(g.signal is Signal.BUY and g.vetoed_from is None for g in got))


def signal(kind, vetoed_from=None, veto_kinds=()):
    return TradeSignal("x", kind, 5, 100.0, ["scored"], pd.Timestamp("2026-12-01"), 2.0,
                       vetoed_from=vetoed_from, veto_kinds=list(veto_kinds))


def monitor(tmp, signals, enabled=True, risk_off=True):
    """A Monitor whose strategy hands out `signals`, one per ticker in order."""
    m = Monitor.__new__(Monitor)
    m.market_name = "JP"
    m.tz = ZoneInfo("Asia/Tokyo")
    m.console = mock.MagicMock()
    m.names = {}
    m.alerts = []
    m.state_dir_path = Path(tmp)
    m.watchlist = [f"{1000 + i}.T" for i in range(len(signals) + 1)]
    for step in ("_refresh_sentiment", "_refresh_earnings", "_refresh_rates",
                 "_check_corporate_actions", "_evaluate_market_regime", "_fast_stop_tick"):
        setattr(m, step, mock.MagicMock())
    m.fetcher = mock.MagicMock()
    long = pd.DataFrame({"Close": [1.0] * 30})
    data = {t: long for t in m.watchlist[:len(signals)]}
    data[m.watchlist[-1]] = pd.DataFrame({"Close": [1.0] * 29})     # too short: not analysed
    m.fetcher.fetch_multiple.return_value = data
    m.strategy = mock.MagicMock()
    m.strategy.params = {"regime_filter_enabled": enabled}
    m.strategy.regime_risk_off = risk_off
    m.strategy.get_latest_signal.side_effect = list(signals)
    return m


def run(m):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        m._analyze_signals()
    return out.getvalue().splitlines()


# Every count differs from every other, so that a swapped label shows.
MIX = [
    signal(Signal.BUY), signal(Signal.BUY), signal(Signal.STRONG_BUY),
    signal(Signal.HOLD, "BUY", ["regime", "ml", "rsi", "bollinger"]),
    signal(Signal.HOLD, "BUY", ["regime", "ml", "rsi"]),
    signal(Signal.HOLD, "STRONG_BUY", ["regime", "ml"]),
    signal(Signal.HOLD, "BUY", ["regime"]),
    signal(Signal.HOLD), signal(Signal.HOLD),
    signal(Signal.SELL), signal(Signal.SELL), signal(Signal.SELL),
    signal(Signal.STRONG_SELL), signal(Signal.STRONG_SELL), signal(Signal.STRONG_SELL),
    signal(Signal.STRONG_SELL), signal(Signal.STRONG_SELL),
]
MIX_ALERTS = ["BUY"] * 2 + ["STRONG_BUY"] + ["SELL"] * 3 + ["STRONG_SELL"] * 5
MIX_SUMMARY = {
    "watchlist": 18,
    "analysed": 17,
    "skipped": 1,
    "signals": {"STRONG_BUY": 1, "BUY": 2, "HOLD": 6, "SELL": 3, "STRONG_SELL": 5},
    "buy_blocked": 4,
    "strong_buy_blocked": 1,
    "blocked_by": {"regime": 4, "ml": 3, "rsi": 2, "bollinger": 1},
    "regime_filter_enabled": True,
    "regime_risk_off": True,
}
MIX_LINE = ("Signals: 17 of 18 analysed, STRONG_BUY 1, BUY 2, SELL 3, STRONG_SELL 5, HOLD 6 "
            "(blocked BUYs 4: regime 4, ML 3, RSI 2, Bollinger 1); regime risk-off")


class CycleCountTests(unittest.TestCase):
    def test_one_line_and_the_same_count_in_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = monitor(tmp, MIX)
            lines = run(m)
            self.assertEqual(lines, [MIX_LINE])
            self.assertEqual(m.signal_summary, MIX_SUMMARY)
            saved = json.loads((Path(tmp) / "signals.json").read_text())
            self.assertEqual(saved["summary"], MIX_SUMMARY)
            # The alerts are what they were: every signal but HOLD.
            self.assertEqual([s["signal"] for s in saved["signals"]], MIX_ALERTS)
            self.assertEqual(len(m.alerts), 11)
            self.assertEqual(sorted(saved), ["generated_at", "market", "signals", "summary"])

    def test_gates_can_add_up_to_more_than_the_buys_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            every = signal(Signal.HOLD, "BUY", VETO_KINDS)
            m = monitor(tmp, [every, every, signal(Signal.HOLD)])
            lines = run(m)
            self.assertEqual(lines, [
                "Signals: 3 of 4 analysed, STRONG_BUY 0, BUY 0, SELL 0, STRONG_SELL 0, HOLD 3 "
                "(blocked BUYs 2: regime 2, ML 2, RSI 2, Bollinger 2); regime risk-off"])
            self.assertEqual(m.signal_summary["strong_buy_blocked"], 0)

    def test_regime_wording(self):
        for enabled, risk_off, want in ((True, True, "regime risk-off"), (True, False, "regime risk-on"),
                                        (False, False, "regime filter off"), (False, True, "regime filter off")):
            with self.subTest(enabled=enabled, risk_off=risk_off), tempfile.TemporaryDirectory() as tmp:
                m = monitor(tmp, [signal(Signal.HOLD)], enabled=enabled, risk_off=risk_off)
                self.assertTrue(run(m)[0].endswith("; " + want))
                self.assertEqual((m.signal_summary["regime_filter_enabled"], m.signal_summary["regime_risk_off"]),
                                 (enabled, risk_off))

    def test_nothing_analysed_is_a_line_of_zeros(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = monitor(tmp, [])
            self.assertEqual(run(m), [
                "Signals: 0 of 1 analysed, STRONG_BUY 0, BUY 0, SELL 0, STRONG_SELL 0, HOLD 0 "
                "(blocked BUYs 0: regime 0, ML 0, RSI 0, Bollinger 0); regime risk-off"])
            self.assertEqual((m.signal_summary["watchlist"], m.signal_summary["skipped"]), (1, 1))

    def test_a_short_fetch_shows_as_skipped_tickers(self):
        # The bulk fetch came back with 3 of 400 tickers (rate limiting has
        # happened): the line must not look like a quiet market.
        with tempfile.TemporaryDirectory() as tmp:
            m = monitor(tmp, [signal(Signal.HOLD), signal(Signal.HOLD), signal(Signal.SELL)])
            m.watchlist = [f"{1000 + i}.T" for i in range(400)]
            m.fetcher.fetch_multiple.return_value = {
                t: pd.DataFrame({"Close": [1.0] * 30}) for t in m.watchlist[:3]}
            self.assertTrue(run(m)[0].startswith("Signals: 3 of 400 analysed, "))
            self.assertEqual((m.signal_summary["watchlist"], m.signal_summary["analysed"],
                              m.signal_summary["skipped"]), (400, 3, 397))

    def test_skipped_is_never_negative(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = monitor(tmp, [signal(Signal.HOLD), signal(Signal.HOLD)])
            m.watchlist = m.watchlist[:1]          # the fetch returned more than was asked for
            run(m)
            self.assertEqual((m.signal_summary["watchlist"], m.signal_summary["analysed"],
                              m.signal_summary["skipped"]), (1, 2, 0))

    def test_each_cycle_starts_from_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = monitor(tmp, MIX)
            run(m)
            m.strategy.get_latest_signal.side_effect = list(MIX)
            self.assertEqual(run(m), [MIX_LINE])
            self.assertEqual(m.signal_summary, MIX_SUMMARY)

    def test_unknown_gate_or_origin_is_not_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = monitor(tmp, [signal(Signal.HOLD, "BUY", ["ml", "moon"]), signal(Signal.HOLD, "SELL", ["ml"])])
            run(m)
            self.assertEqual((m.signal_summary["buy_blocked"], m.signal_summary["blocked_by"]),
                             (1, {"regime": 0, "ml": 1, "rsi": 0, "bollinger": 0}))


class CountNeverCostsACycleTests(unittest.TestCase):
    def test_signal_without_the_new_fields_still_trades(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = types.SimpleNamespace(signal=Signal.BUY, score=5, price=100.0, reasons=[], atr=None)
            m = monitor(tmp, [old, signal(Signal.SELL)])
            run(m)
            self.assertEqual([a["signal"] for a in m.alerts], ["BUY", "SELL"])
            self.assertEqual(m.signal_summary["signals"]["SELL"], 1)
            self.assertEqual(m.signal_summary["buy_blocked"], 0)

    def test_mock_signals_do_not_break_the_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = monitor(tmp, [mock.MagicMock(), mock.MagicMock()])
            run(m)
            self.assertEqual(len(m.alerts), 2)
            self.assertEqual((m.signal_summary["analysed"], m.signal_summary["skipped"]), (0, 3))

    def test_summary_that_cannot_be_built_leaves_the_file_without_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = monitor(tmp, [signal(Signal.BUY)])
            m.strategy.params = mock.MagicMock()
            m.strategy.params.get.side_effect = RuntimeError("boom")
            lines = run(m)
            self.assertEqual(lines, ["Signal summary unavailable: RuntimeError: boom"])
            self.assertIsNone(m.signal_summary)
            saved = json.loads((Path(tmp) / "signals.json").read_text())
            self.assertEqual(sorted(saved), ["generated_at", "market", "signals"])
            self.assertEqual(len(saved["signals"]), 1)

    def test_persist_without_a_summary_attribute(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = Monitor.__new__(Monitor)
            m.market_name, m.tz, m.names, m.console = "JP", ZoneInfo("Asia/Tokyo"), {}, mock.MagicMock()
            m.state_dir_path = Path(tmp)
            m.alerts = [{"ticker": "1111.T", "signal": "BUY", "score": 5, "price": 1.0, "reasons": []}]
            m._persist_signals()
            saved = json.loads((Path(tmp) / "signals.json").read_text())
            self.assertEqual(sorted(saved), ["generated_at", "market", "signals"])


class ReaderTests(unittest.TestCase):
    def test_the_push_script_reads_the_file_as_before(self):
        path = REPO / "scripts" / "push_taskai.py"
        if not path.exists():
            self.skipTest("scripts/push_taskai.py is not in this tree")
        spec = importlib.util.spec_from_file_location("push_taskai_under_test", path)
        push = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(push)
        with tempfile.TemporaryDirectory() as tmp:
            m = monitor(tmp, MIX)
            run(m)
            signals, generated_at = push._read_signals(Path(tmp))
            self.assertEqual([s["signal"] for s in signals], MIX_ALERTS)
            self.assertTrue(generated_at.startswith("20"))
            self.assertFalse(any(np.isnan(s["score"]) for s in signals))


if __name__ == "__main__":
    unittest.main()
