"""A cancel the broker did not take is not recorded as asked, and a cancel
that was taken is followed until the order has ended.

Regression for issue #80. An exit on a position whose BUY is only partly
filled first cancels the unfilled rest. The ledger did not read what
`cancel_order` answered, and the Web API adapter answered True for any body
that was not empty, an error body included: the cancel was recorded as asked,
never asked again, and the alert for a blocked exit never came.

Now: an answer that is not true counts like an exception (alert once, asked
again on every check); the adapter reads the reply; and a request the broker
took is made again 1, 3, 7, 15 ... minutes after the first one while the
order has not ended, with one alert at the first of these.

No network; the broker and the ibind client are fakes.
"""

import io
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from kabu_trader.brokers import ibkr, ibkr_webapi
from kabu_trader.paper_trader import PaperTrader

T = "6762.T"
OID = "31"
SUBJECT = f"[kabu-trader] Live exit blocked by a working BUY: {T}"
CFG = {"initial_capital": 1000000, "commission_rate": 0.00088,
       "commission_min": 88, "position_size_pct": 0.3, "max_positions": 3,
       "shares_per_lot": 100, "stop_loss_pct": 0.05, "atr_stop_enabled": False,
       "trailing_stop_enabled": False, "max_hold_days": 0,
       "reentry_cooldown_days": 0}
START = datetime(2026, 12, 10, 10, 5, 0)


def at(seconds):
    """Timestamp `seconds` after the first stop check (10:05:00)."""
    return (START + timedelta(seconds=seconds)).strftime("%Y-%m-%d %H:%M:%S")


def reply(status, filled=0, avg=0.0, oid=OID):
    return {"order_id": oid, "status": status, "filled_shares": filled,
            "avg_fill_price": avg}


class Broker:
    """`answer`: what cancel_order returns, an Exception it raises, or a
    list of those used one per request (the last one repeats). `lands`: a
    request that was taken ends the order at once."""

    readonly = False

    def __init__(self):
        self.held = {}
        self.placed = []
        self.next_result = {}
        self.status = {}
        self.cancels = []          # (order id, time of the check it came from)
        self.answer = True
        self.lands = False
        self.now = ""

    def cancel_order(self, order_id):
        self.cancels.append((order_id, self.now))
        a = self.answer
        if isinstance(a, list):
            a = a.pop(0) if len(a) > 1 else a[0]
        if isinstance(a, Exception):
            raise a
        if a and self.lands:
            self.status[order_id] = reply("Cancelled", 100, 1000.0)
        return a

    def get_positions(self, fresh=False):
        return [{"ticker": t, "shares": s, "avg_cost": 0.0} for t, s in self.held.items()]

    def place_order(self, **kw):
        self.placed.append(kw)
        return dict(self.next_result)

    def get_order_status(self, order_id):
        v = self.status.get(order_id)
        if isinstance(v, Exception):
            raise v
        return dict(v or reply("", oid=order_id))

    def get_orders(self):
        return []

    def get_executions(self, days=1):
        return []

    def get_account_summary(self):
        return {"AvailableFunds": 1e9}


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = None
        out = redirect_stdout(io.StringIO())
        self.out = out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        sleep = mock.patch.object(time, "sleep")
        sleep.start()
        self.addCleanup(sleep.stop)
        self.notify = mock.MagicMock()

    def trader(self, b):
        return PaperTrader(CFG, state_dir=Path(self._tmp.name), live_broker=b,
                           notify=self.notify)

    def start(self):
        """A BUY of 300 with 100 filled, still working as order 31, in a
        ledger of its own."""
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        b = Broker()
        b.next_result = reply("Submitted", 100, 1000.0)
        t = self.trader(b)
        t.process_signal(T, "TDK", "BUY", 4, 1000.0, [], "2026-12-10 10:00:00")
        self.assertEqual((b.placed[0]["shares"], t.positions[T].shares), (300, 100))
        b.status[OID] = reply("Submitted", 100, 1000.0)
        b.held[T] = 100
        b.next_result = reply("Filled", 100, 895.0, oid="32")
        return b, t

    def check(self, b, t, seconds):
        """One monitor tick: follow the tracked orders, then the exits. The
        price is under the stop every time."""
        b.now = at(seconds)
        t.poll_pending_orders(b.now)
        return t.check_stop_loss_take_profit({T: 900.0}, b.now)

    def asked_at(self, b):
        return [(datetime.strptime(when, "%Y-%m-%d %H:%M:%S") - START).total_seconds()
                for _, when in b.cancels]

    def alerts(self):
        return [c.args for c in self.notify.call_args_list]

    def sells(self, b):
        return [o for o in b.placed if o["side"] == "SELL"]


class NotTakenTests(_Case):
    def test_an_answer_that_is_not_true_is_not_recorded_as_asked(self):
        for answer in (False, None, 0, ""):
            with self.subTest(answer=answer):
                self.notify.reset_mock()
                b, t = self.start()
                b.answer = answer
                for minute in range(5):
                    self.assertEqual(self.check(b, t, 60 * minute), [])
                self.assertEqual(len(b.cancels), 5)             # asked on every check
                self.assertNotIn("cancel_requested_at", t.pending_orders[T])
                self.assertEqual(self.sells(b), [])
                (alert,) = self.alerts()                        # and said once
                self.assertEqual(alert[0], SUBJECT)
                self.assertIn("did not take the cancel request", alert[1])
                self.assertIn("100/300 filled", alert[1])

    def test_a_cancel_that_raises_is_handled_as_before(self):
        b, t = self.start()
        b.answer = RuntimeError("400 :: OrderID 31 doesn't exist")
        for minute in range(5):
            self.assertEqual(self.check(b, t, 60 * minute), [])
        self.assertEqual(len(b.cancels), 5)
        self.assertNotIn("cancel_requested_at", t.pending_orders[T])
        (alert,) = self.alerts()
        self.assertEqual(alert[0], SUBJECT)
        self.assertIn("OrderID 31 doesn't exist", alert[1])

    def test_taken_on_the_second_request_the_position_is_sold(self):
        b, t = self.start()
        b.answer, b.lands = [False, True], True
        self.assertEqual(self.check(b, t, 0), [])
        (trade,) = self.check(b, t, 60)
        self.assertEqual((trade["action"], trade["reason"]), ("SELL", "stop_loss"))
        self.assertEqual(len(b.cancels), 2)
        self.assertEqual([o["shares"] for o in self.sells(b)], [100])
        self.assertEqual(len(self.alerts()), 1)                 # the first refusal only
        self.assertEqual(t.pending_orders, {})

    def test_the_first_refusal_is_saved_with_its_alert_flag(self):
        b, t = self.start()
        b.answer = False
        self.check(b, t, 0)
        again = self.trader(b)
        self.assertTrue(again.pending_orders[T]["cancel_alerted"])
        self.assertNotIn("cancel_requested_at", again.pending_orders[T])
        self.check(b, again, 60)
        self.assertEqual(len(b.cancels), 2)
        self.assertEqual(len(self.alerts()), 1)


class TakenButStillWorkingTests(_Case):
    def test_asked_again_after_a_minute_then_further_apart(self):
        b, t = self.start()
        for seconds in range(0, 16 * 60 + 1, 30):
            self.assertEqual(self.check(b, t, seconds), [])
        # 1, 3, 7 and 15 minutes after the first request, and not in between.
        self.assertEqual(self.asked_at(b), [0, 60, 180, 420, 900])
        self.assertEqual(t.pending_orders[T]["cancel_requests"], 5)
        self.assertEqual(t.pending_orders[T]["cancel_requested_at"], at(0))
        self.assertEqual(self.sells(b), [])
        (alert,) = self.alerts()                                # at the first of them
        self.assertEqual(alert[0], SUBJECT)
        self.assertIn(f"was asked at {at(0)}", alert[1])
        self.assertIn("still not ended (status Submitted)", alert[1])
        self.assertIn("asked again", alert[1])
        self.assertIn("100/300 filled", alert[1])

    def test_an_exit_due_again_after_a_pause_asks_once_and_waits(self):
        # The wait counts from the last request. Counted from the first, an
        # exit that came back 40 minutes later asked on every check until
        # the schedule had caught up.
        b, t = self.start()
        self.check(b, t, 0)
        for minute in range(1, 40):                      # the price is back over the stop
            b.now = at(60 * minute)
            t.poll_pending_orders(b.now)
            self.assertEqual(t.check_stop_loss_take_profit({T: 1000.0}, b.now), [])
        self.assertEqual(self.asked_at(b), [0])
        for minute in range(40, 60):
            self.check(b, t, 60 * minute)
        self.assertEqual([s / 60 for s in self.asked_at(b)], [0, 40, 42, 46, 54])
        self.assertEqual(t.pending_orders[T]["cancel_asked_again_at"], at(54 * 60))
        self.assertEqual(t.pending_orders[T]["cancel_requested_at"], at(0))
        # (The other alert of this hour is the general one for an order
        # that has been working for 60 minutes.)
        self.assertEqual([a[0] for a in self.alerts()].count(SUBJECT), 1)

    def test_a_time_of_the_last_request_that_cannot_be_read_asks_nothing(self):
        b, t = self.start()
        self.check(b, t, 0)
        self.check(b, t, 60)
        for asked in (True, 5, "sometime"):
            t.pending_orders[T]["cancel_asked_again_at"] = asked
            for minute in range(2, 9):
                self.check(b, t, 60 * minute)
        self.assertEqual(len(b.cancels), 2)

    def test_the_alert_comes_with_the_second_request(self):
        b, t = self.start()
        self.check(b, t, 0)
        self.check(b, t, 59)
        self.assertEqual((len(b.cancels), len(self.alerts())), (1, 0))
        self.assertNotIn("cancel_requests", t.pending_orders[T])
        self.check(b, t, 60)
        self.assertEqual((len(b.cancels), len(self.alerts())), (2, 1))
        self.assertEqual(t.pending_orders[T]["cancel_requests"], 2)

    def test_the_count_and_the_alert_flag_survive_a_restart(self):
        b, t = self.start()
        self.check(b, t, 0)
        self.check(b, t, 60)
        t = self.trader(b)
        order = t.pending_orders[T]
        self.assertEqual((order["cancel_requests"], order["cancel_alerted"]), (2, True))
        self.check(b, t, 179)
        self.assertEqual(len(b.cancels), 2)
        self.check(b, t, 180)
        self.assertEqual(len(b.cancels), 3)
        self.assertEqual(len(self.alerts()), 1)

    def test_what_was_asked_again_is_saved_before_the_alert_goes_out(self):
        # The process ends while the alert is being sent: the next start
        # must know of the request and of the alert.
        for answer in (True, RuntimeError("400 :: OrderID 31 doesn't exist")):
            with self.subTest(answer=answer):
                b, t = self.start()
                b.answer = [True, answer]
                self.check(b, t, 0)
                self.notify.side_effect = SystemExit("killed")
                with self.assertRaises(SystemExit):
                    self.check(b, t, 60)
                self.notify.side_effect = None
                self.notify.reset_mock()
                t = self.trader(b)
                order = t.pending_orders[T]
                self.assertEqual((order["cancel_requests"], order["cancel_alerted"]), (2, True))
                self.check(b, t, 179)
                self.assertEqual((len(b.cancels), self.alerts()), (2, []))

    def test_a_first_refusal_is_saved_before_the_alert_goes_out(self):
        b, t = self.start()
        b.answer = False
        self.notify.side_effect = SystemExit("killed")
        with self.assertRaises(SystemExit):
            self.check(b, t, 0)
        self.notify.side_effect = None
        self.notify.reset_mock()
        t = self.trader(b)
        self.assertTrue(t.pending_orders[T]["cancel_alerted"])
        self.check(b, t, 60)
        self.assertEqual((len(b.cancels), self.alerts()), (2, []))

    def test_a_pending_cancel_is_saved_before_its_alert_goes_out(self):
        b, t = self.start()
        b.status[OID] = reply("PendingCancel", 100, 1000.0)
        self.check(b, t, 0)
        self.notify.side_effect = SystemExit("killed")
        with self.assertRaises(SystemExit):
            self.check(b, t, 60)
        self.notify.side_effect = None
        self.notify.reset_mock()
        t = self.trader(b)
        self.assertTrue(t.pending_orders[T]["cancel_alerted"])
        self.check(b, t, 120)
        self.assertEqual((len(b.cancels), self.alerts()), (1, []))

    def test_an_order_that_has_ended_meanwhile_is_not_asked_again(self):
        b, t = self.start()
        self.check(b, t, 0)
        b.status[OID] = reply("Cancelled", 100, 1000.0)
        # Without the poll at the start of the tick: the exit check alone
        # reads the order before it asks.
        b.now = at(60)
        (trade,) = t.check_stop_loss_take_profit({T: 900.0}, b.now)
        self.assertEqual(trade["action"], "SELL")
        self.assertEqual(len(b.cancels), 1)
        self.assertEqual(self.alerts(), [])

    def test_fills_that_arrived_meanwhile_are_booked_before_the_second_request(self):
        b, t = self.start()
        self.check(b, t, 0)
        b.status[OID] = reply("Submitted", 200, 1000.0)
        b.now = at(60)
        self.assertEqual(t.check_stop_loss_take_profit({T: 900.0}, b.now), [])
        self.assertEqual(t.positions[T].shares, 200)
        self.assertEqual(len(b.cancels), 2)
        self.assertIn("200/300 filled", self.alerts()[0][1])

    def test_the_cancel_landing_after_the_second_request_sells(self):
        b, t = self.start()
        self.check(b, t, 0)
        b.lands = True
        (trade,) = self.check(b, t, 60)
        self.assertEqual(trade["action"], "SELL")
        self.assertEqual(len(b.cancels), 2)
        self.assertEqual(t.pending_orders, {})
        self.assertEqual(len(self.alerts()), 1)

    def test_a_cancel_the_broker_reports_as_pending_is_not_asked_again(self):
        b, t = self.start()
        b.status[OID] = reply("PendingCancel", 100, 1000.0)
        for seconds in range(0, 16 * 60 + 1, 30):
            self.assertEqual(self.check(b, t, seconds), [])
        self.assertEqual(self.asked_at(b), [0])
        self.assertNotIn("cancel_requests", t.pending_orders[T])
        (alert,) = self.alerts()                                # said once all the same
        self.assertEqual(alert[0], SUBJECT)
        self.assertIn("still reports it as pending (PendingCancel)", alert[1])
        self.assertIn("not asked again", alert[1])
        b.status[OID] = reply("Cancelled", 100, 1000.0)
        (trade,) = self.check(b, t, 17 * 60)
        self.assertEqual(trade["action"], "SELL")
        self.assertEqual(len(self.alerts()), 1)

    def test_pending_then_working_again_is_asked_again_without_a_second_alert(self):
        b, t = self.start()
        b.status[OID] = reply("PendingCancel", 100, 1000.0)
        self.check(b, t, 0)
        self.check(b, t, 60)
        self.assertEqual((len(b.cancels), len(self.alerts())), (1, 1))
        b.status[OID] = reply("Submitted", 100, 1000.0)
        self.check(b, t, 90)
        self.assertEqual((len(b.cancels), len(self.alerts())), (2, 1))

    def test_a_status_that_cannot_be_read_is_asked_again(self):
        b, t = self.start()
        self.check(b, t, 0)
        b.status[OID] = RuntimeError("503")
        self.check(b, t, 60)
        self.assertEqual(len(b.cancels), 2)
        self.assertIn("(status unavailable)", self.alerts()[0][1])

    def test_a_second_request_the_broker_refuses(self):
        for answer in (False, RuntimeError("400 :: OrderID 31 doesn't exist")):
            with self.subTest(answer=answer):
                self.notify.reset_mock()
                b, t = self.start()
                b.answer = [True, answer]
                for seconds in range(0, 16 * 60 + 1, 30):
                    self.assertEqual(self.check(b, t, seconds), [])
                # Counted like one the broker took: the next comes as much
                # later, not on every check. One alert, and it does not say
                # that the order is working: nobody knows.
                self.assertEqual(self.asked_at(b), [0, 60, 180, 420, 900])
                self.assertEqual(t.pending_orders[T]["cancel_requests"], 5)
                (alert,) = self.alerts()
                self.assertEqual(alert[0], SUBJECT)
                self.assertIn(f"was asked at {at(0)}", alert[1])
                self.assertIn("has not been seen to end (status Submitted)", alert[1])
                self.assertIn("asking again failed", alert[1])
                self.assertIn("doesn't exist" if isinstance(answer, Exception)
                              else "did not take the cancel request", alert[1])
                self.assertNotIn("is still working", alert[1])
                # Saved with the request, so a restart does not ask at once.
                again = self.trader(b)
                self.assertEqual(again.pending_orders[T]["cancel_requests"], 5)

    def test_a_second_request_refused_after_the_alert_says_nothing_more(self):
        b, t = self.start()
        b.answer = [True, True, RuntimeError("400")]
        for seconds in (0, 60, 180):
            self.check(b, t, seconds)
        self.assertEqual(self.asked_at(b), [0, 60, 180])
        self.assertEqual(t.pending_orders[T]["cancel_requests"], 3)
        (alert,) = self.alerts()
        self.assertIn("the broker took the request", alert[1])

    def test_an_order_saved_before_the_requests_were_counted(self):
        b, t = self.start()
        t.pending_orders[T]["cancel_requested_at"] = at(0)      # as the code before wrote it
        t._save()
        t = self.trader(b)
        self.check(b, t, 59)
        self.assertEqual(b.cancels, [])
        self.check(b, t, 60)
        self.assertEqual(len(b.cancels), 1)
        self.assertEqual(t.pending_orders[T]["cancel_requests"], 2)

    def test_times_that_cannot_be_read_ask_nothing_again(self):
        for asked in (True, "sometime", 5):
            with self.subTest(asked=asked):
                b, t = self.start()
                t.pending_orders[T]["cancel_requested_at"] = asked
                self.notify.reset_mock()
                for minute in range(4):
                    self.assertEqual(self.check(b, t, 60 * minute), [])
                self.assertEqual(b.cancels, [])
                self.assertEqual(self.alerts(), [])     # and the exit check did not raise

    def test_a_count_that_cannot_be_read_is_one_request(self):
        for count in ("x", 0, -3, None, [2]):
            with self.subTest(count=count):
                self.assertEqual(PaperTrader._cancel_requests({"cancel_requests": count}), 1)
        self.assertEqual(PaperTrader._cancel_requests({"cancel_requests": "3"}), 3)

    def test_read_only_asks_nothing_again(self):
        b, t = self.start()
        self.check(b, t, 0)
        b.readonly = True
        self.check(b, t, 60)
        self.check(b, t, 120)
        self.assertEqual(len(b.cancels), 1)
        self.assertEqual(self.alerts(), [])
        b.readonly = False
        self.check(b, t, 180)
        self.assertEqual(len(b.cancels), 2)
        self.assertEqual(len(self.alerts()), 1)

    def test_without_an_exit_nothing_is_asked_again(self):
        b, t = self.start()
        self.check(b, t, 0)
        for minute in range(1, 6):
            b.now = at(60 * minute)
            t.poll_pending_orders(b.now)
            self.assertEqual(t.check_stop_loss_take_profit({T: 1000.0}, b.now), [])
        self.assertEqual(len(b.cancels), 1)
        self.assertEqual(self.alerts(), [])

    def test_an_order_of_an_earlier_day_is_given_up_after_two_lists(self):
        # Since #84 an order of an earlier day is not given up on one list
        # that does not show it: it may be held and working. So it is still
        # tracked at the first check of the next day, and its cancel is
        # asked again like that of any order that has not ended. The second
        # list, half a minute later, ends it, and the SELL goes out.
        b, t = self.start()
        self.check(b, t, 0)
        b.held[T] = 100
        b.now = "2026-12-11 09:00:00"
        self.assertEqual(t.check_stop_loss_take_profit({T: 900.0}, b.now), [])
        self.assertEqual(len(b.cancels), 2)
        b.now = "2026-12-11 09:00:30"
        (trade,) = t.check_stop_loss_take_profit({T: 900.0}, b.now)
        self.assertEqual(trade["action"], "SELL")
        self.assertEqual(len(b.cancels), 2)


class _FakeResult:
    def __init__(self, data):
        self.data = data


class WebApiReplyTests(unittest.TestCase):
    def setUp(self):
        out = redirect_stdout(io.StringIO())     # the adapter logs every cancel
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)

    def _broker(self):
        fake_ibind = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"ibind": fake_ibind}):
            b = ibkr_webapi.IBKRWebAPIBroker(account_id="U0", paper=False,
                                             readonly=False)
        client = mock.MagicMock()
        b._client = client
        b._ensure_brokerage_session = mock.MagicMock()
        return b, client

    def test_a_reply_that_says_the_request_was_taken(self):
        for body in ({"msg": "Request was submitted", "order_id": 31, "conid": 1,
                      "account": "U0"},
                     {"msg": "Request was submitted"},
                     {"msg": " request was SUBMITTED. "},
                     {"msg": "Request was submitted", "order_id": "31"},
                     {"msg": "Request was submitted", "orderId": 31},
                     # No message: the order's own id.
                     {"order_id": 31},
                     {"order_id": "31"},
                     {"orderId": 31},
                     {"msg": None, "order_id": 31},
                     {"msg": "", "order_id": " 31 "},
                     # An `error` that says nothing is no error.
                     {"error": None, "msg": "Request was submitted", "order_id": 31},
                     {"error": "", "msg": "Request was submitted"}):
            with self.subTest(body=body):
                b, client = self._broker()
                client.cancel_order.return_value = _FakeResult(body)
                self.assertIs(b.cancel_order(31), True)
                client.cancel_order.assert_called_once_with("31", account_id="U0")

    def test_any_other_reply_raises_with_what_the_broker_answered(self):
        for body in ({"error": "Order 31 cannot be cancelled"},
                     {"error": "x", "msg": "Request was submitted", "order_id": 31},
                     {"error": {"code": 1}, "order_id": 31},
                     {},
                     None,
                     [],
                     [{"msg": "Request was submitted", "order_id": 31}],
                     # Another message, whatever id comes with it.
                     {"msg": "ok"},
                     {"msg": "ok", "order_id": 31},
                     {"msg": "Request was not submitted", "order_id": 31},
                     {"msg": "Cancel could not be submitted"},
                     {"msg": "Order cannot be cancelled", "order_id": 31},
                     {"msg": "Request was submitted, but ...", "order_id": 31},
                     # The right message for another order.
                     {"msg": "Request was submitted", "order_id": 32},
                     {"msg": "Request was submitted", "order_id": None, "orderId": 32},
                     {"msg": "Request was submitted", "order_id": 310},
                     {"order_id": 32},
                     {"order_id": None, "orderId": ""},
                     {"conid": 1, "account": "U0"},
                     "Request was submitted",
                     True):
            with self.subTest(body=body):
                b, client = self._broker()
                client.cancel_order.return_value = _FakeResult(body)
                with self.assertRaises(RuntimeError) as cm:
                    b.cancel_order(31)
                self.assertIn("did not take the cancel of order 31", str(cm.exception))
                self.assertIn(ibkr_webapi._reply_summary(body), str(cm.exception))

    def test_a_reply_without_a_data_attribute_is_read_as_the_body(self):
        b, client = self._broker()
        client.cancel_order.return_value = {"msg": "Request was submitted"}
        self.assertIs(b.cancel_order("31"), True)
        client.cancel_order.return_value = {"error": "no"}
        with self.assertRaises(RuntimeError):
            b.cancel_order("31")

    def test_what_the_broker_answered_is_said_without_the_account(self):
        summary = ibkr_webapi._reply_summary
        self.assertEqual(
            summary({"msg": "Request was submitted", "order_id": 31, "conid": 1,
                     "account": "U0000000"}),
            "fields ['account', 'conid', 'msg', 'order_id'], msg 'Request was submitted'")
        self.assertEqual(summary({"error": "Order 31 cannot be cancelled", "acctId": "U0000000"}),
                         "fields ['acctId', 'error'], error 'Order 31 cannot be cancelled'")
        self.assertEqual(summary({}), "fields []")
        self.assertEqual(summary(None), "a NoneType")
        self.assertEqual(summary(True), "a bool")
        self.assertEqual(summary([{"msg": "x"}, {}]), "a list of length 2")
        self.assertEqual(summary("Request was submitted"), "a str of length 21")
        for body in ({"msg": "Request was submitted", "account": "U0000000"},
                     {"error": "no", "account": "U0000000"},
                     [{"msg": "Request was submitted", "account": "U0000000"}],
                     "account U0000000"):
            self.assertNotIn("U0000000", summary(body))

    def test_an_accepted_cancel_is_in_the_log_with_what_was_answered(self):
        b, client = self._broker()
        client.cancel_order.return_value = _FakeResult(
            {"msg": "Request was submitted", "order_id": 31, "account": "U0000000"})
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertIs(b.cancel_order(31), True)
        self.assertEqual(out.getvalue(), "IBKR cancel of order 31: taken; the broker answered "
                         "fields ['account', 'msg', 'order_id'], msg 'Request was submitted'\n")

    def test_a_long_body_is_cut_in_the_message(self):
        for body in ({"error": "e" * 5000}, "e" * 5000, ["e" * 5000]):
            with self.subTest(kind=type(body).__name__):
                b, client = self._broker()
                client.cancel_order.return_value = _FakeResult(body)
                with self.assertRaises(RuntimeError) as cm:
                    b.cancel_order(31)
                self.assertLess(len(str(cm.exception)), 500)

    def test_an_http_error_passes_through(self):
        b, client = self._broker()
        boom = ConnectionError("400 :: Bad Request :: OrderID 31 doesn't exist")
        client.cancel_order.side_effect = boom
        with self.assertRaises(ConnectionError) as cm:
            b.cancel_order(31)
        self.assertIs(cm.exception, boom)

    def test_the_brokerage_session_is_looked_after_first(self):
        b, client = self._broker()
        calls = []
        b._ensure_brokerage_session = lambda c=None: calls.append("session")
        client.cancel_order.side_effect = lambda *a, **k: (
            calls.append("cancel") or _FakeResult({"msg": "Request was submitted"}))
        b.cancel_order(31)
        self.assertEqual(calls, ["session", "cancel"])

    def test_a_session_that_cannot_be_established_sends_nothing(self):
        b, client = self._broker()
        b._ensure_brokerage_session = mock.MagicMock(side_effect=ConnectionError("not established"))
        with self.assertRaises(ConnectionError):
            b.cancel_order(31)
        client.cancel_order.assert_not_called()

    def test_the_id_that_means_every_order_is_never_sent(self):
        # DELETE .../order/-1 cancels all open orders of the account.
        for order_id in (-1, "-1", " -1 ", "", None):
            with self.subTest(order_id=order_id):
                b, client = self._broker()
                with self.assertRaises(ValueError):
                    b.cancel_order("" if order_id is None else order_id)
                b._ensure_brokerage_session.assert_not_called()
                self.assertEqual(client.mock_calls, [])

    def test_read_only_refuses_before_anything(self):
        b, client = self._broker()
        b.readonly = True
        with self.assertRaises(PermissionError):
            b.cancel_order(31)
        b._ensure_brokerage_session.assert_not_called()
        self.assertEqual(client.mock_calls, [])


class TwsAnswerTests(_Case):
    """The TWS adapter answers False for an order that is not among the
    open trades. The ledger now reads that answer."""

    def test_tws_false_reaches_the_ledger_as_not_taken(self):
        fake_ib_insync = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"ib_insync": fake_ib_insync}):
            tws = ibkr.IBKRBroker(paper=False, readonly=False)
        tws._ensure = mock.Mock()
        tws._ib.openTrades.return_value = []
        b, t = self.start()
        b.cancel_order = lambda order_id: (b.cancels.append((order_id, b.now))
                                           or tws.cancel_order(int(order_id)))
        self.check(b, t, 0)
        self.assertNotIn("cancel_requested_at", t.pending_orders[T])
        self.assertEqual(len(self.alerts()), 1)


class TwsOrderIdTests(unittest.TestCase):
    """The ledger keeps order ids as text. The TWS adapter compared the
    number of an open trade with it: never equal, so every cancel answered
    False, and the ledger (which did not read the answer) recorded it as
    asked."""

    def _tws(self, open_ids):
        fake_ib_insync = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"ib_insync": fake_ib_insync}):
            tws = ibkr.IBKRBroker(paper=False, readonly=False)
        tws._ensure = mock.Mock()
        trades = [mock.MagicMock() for _ in open_ids]
        for trade, oid in zip(trades, open_ids):
            trade.order.orderId = oid
        tws._ib.openTrades.return_value = trades
        return tws, trades

    def test_an_id_kept_as_text_finds_the_open_trade(self):
        for asked in ("31", 31):
            with self.subTest(asked=asked):
                tws, trades = self._tws([30, 31])
                self.assertIs(tws.cancel_order(asked), True)
                tws._ib.cancelOrder.assert_called_once_with(trades[1].order)

    def test_an_order_that_is_not_open_answers_false(self):
        tws, _ = self._tws([30])
        self.assertIs(tws.cancel_order("31"), False)
        tws._ib.cancelOrder.assert_not_called()


if __name__ == "__main__":
    unittest.main()
