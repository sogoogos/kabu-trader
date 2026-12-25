"""Every confirmation prompt the broker puts for an order is logged.

Issue #54, first step. The Web API adapter answers every prompt "yes",
and which prompts this account gets is not known: a list of the ones to
confirm can only be made from prompts that were seen. So each prompt is
logged with the broker's ids for the message, its text and the answer
that went back. The answer itself does not change here.

What must hold besides: the logging watches and changes nothing. The same
requests go out, the same result comes back, the same error is raised,
and the client is left as it was. And no account id gets into a line.

No network: the client is a fake; one class runs the real ibind client
with its HTTP session scripted.
"""

import builtins
import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from unittest import mock

from kabu_trader.brokers import OrderOutcomeUnknown, ibkr_webapi

PREFIX = "IBKR order prompt for "
MARKET = ("A Market Order is an instruction to trade your order at any "
          "available price. Are you sure you want to submit this order?")


class _Result:
    def __init__(self, data):
        self.data = data


def _row(text=MARKET, ids=("o163",), **more):
    row = {"id": "reply-1", "message": [text], "isSuppressed": False}
    if ids is not None:
        row["messageIds"] = list(ids)
    row.update(more)
    return [row]


ACK = [{"order_id": "77", "order_status": "Submitted"}]


class _Client:
    """A client that goes about an order the way ibind does: the order and
    every confirming reply go through its own `post`."""

    def __init__(self, *steps):
        self.steps = list(steps)
        self.posts = []

    def post(self, path, params=None, **kwargs):
        self.posts.append((path, params, kwargs))
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    def place_order(self, order, answers, account_id=None):
        result = self.post(f"iserver/account/{account_id}/orders", params={"orders": [order]})
        while (isinstance(result.data, list) and result.data
               and "message" in result.data[0]):
            if not answers.get("", False):
                raise RuntimeError("A question was not given a positive reply.")
            result = self.post(f"iserver/reply/{result.data[0]['id']}",
                               params={"confirmed": True})
        return result

    def order_status(self, order_id):
        return _Result({"order_status": "Filled", "cum_fill": "100", "average_price": "1000"})


def _lines(text):
    return [line for line in text.splitlines() if line.startswith(PREFIX)]


class PromptInReplyTests(unittest.TestCase):
    def test_a_reply_without_a_prompt(self):
        # A list of rows is what ibind reads; of anything else it makes an error.
        for data in (ACK, {"order_id": "77"}, [], (), None, "text", [None], ["message"],
                     [{"order_id": "1"}, {"message": ["second row"]}], tuple(_row()),
                     _row()[0]):
            with self.subTest(data=data):
                self.assertIsNone(ibkr_webapi._prompt_in(data))

    def test_a_prompt_gives_its_ids_texts_and_field_names(self):
        prompt = ibkr_webapi._prompt_in(_row())
        self.assertEqual(prompt, {
            "ids": ["o163"], "texts": [MARKET],
            "fields": ["id", "isSuppressed", "message", "messageIds"], "answer": None})

    def test_the_row_counts_as_a_prompt_whenever_it_has_a_message_field(self):
        # ibind goes by the presence of the field, so the log does too.
        for message, texts in (([], []), (None, []), ("", []), ("one text", ["one text"]),
                               (["a", "b"], ["a", "b"]), ([5], ["5"])):
            with self.subTest(message=message):
                prompt = ibkr_webapi._prompt_in([{"id": "x", "message": message}])
                self.assertEqual(prompt["texts"], texts)
                self.assertEqual(prompt["ids"], [])
                self.assertEqual(prompt["fields"], ["id", "message"])

    def test_the_ids_are_taken_as_text_in_whatever_shape_they_come(self):
        for ids, want in ((["o163", "o354"], ["o163", "o354"]), ("o163", ["o163"]),
                          (163, ["163"]), (None, []), ("", []), ([], []), ([163], ["163"])):
            with self.subTest(ids=ids):
                prompt = ibkr_webapi._prompt_in([{"message": ["m"], "messageIds": ids}])
                self.assertEqual(prompt["ids"], want)

    def test_what_is_kept_is_bounded(self):
        many = [f"text {n}" for n in range(12)]
        ids = [f"o{n}" for n in range(12)] + ["x" * 100]
        prompt = ibkr_webapi._prompt_in([{"message": many, "messageIds": ids}])
        self.assertEqual(prompt["texts"], many[:5])
        self.assertEqual(prompt["ids"], [f"o{n}" for n in range(10)])
        prompt = ibkr_webapi._prompt_in([{"message": ["m"], "messageIds": ["x" * 100]}])
        self.assertEqual(prompt["ids"], ["x" * 40])
        # The field names too: a few, and of each its beginning.
        row = {f"field{n:02d}": 1 for n in range(30)}
        row.update(message=["m"], **{"z" * 100: 1})
        prompt = ibkr_webapi._prompt_in([row])
        self.assertEqual(prompt["fields"], [f"field{n:02d}" for n in range(20)])
        prompt = ibkr_webapi._prompt_in([{"message": ["m"], "z" * 100: 1}])
        self.assertEqual(prompt["fields"], ["message", "z" * 40])
        line = ibkr_webapi._prompt_line("x", ibkr_webapi._prompt_in(
            [dict({"k" * 3000 + str(n): 1 for n in range(50)},
                  message=["t" * 900] * 12, messageIds=["i" * 3000] * 50)]))
        self.assertLess(len(line), 5000)


class PromptLineTests(unittest.TestCase):
    def _line(self, answer=True, account="U0", **over):
        prompt = ibkr_webapi._prompt_in(_row(**over))
        prompt["answer"] = answer
        return ibkr_webapi._prompt_line("SELL 100 7203.T (kt-123-5)", prompt, account)

    def test_the_line(self):
        self.assertEqual(
            self._line(),
            "IBKR order prompt for SELL 100 7203.T (kt-123-5): ids ['o163'], "
            "fields ['id', 'isSuppressed', 'message', 'messageIds'], answered yes; "
            f"it asked: {MARKET!r}")

    def test_the_answer_is_named(self):
        self.assertIn(", answered yes; ", self._line(True))
        self.assertIn(", answered no; ", self._line(False))
        self.assertIn(", not answered; ", self._line(None))
        # Only a plain yes is a yes, and only a plain no a no.
        for answer in ("true", 1, 0, "not readable", ""):
            with self.subTest(answer=answer):
                self.assertIn(", answered, but not with a yes or no that could be read; ",
                              self._line(answer))

    def test_an_answer_whose_reply_did_not_come_back_says_so(self):
        for answer, said in ((True, "answered yes"), (False, "answered no"),
                             ("x", "answered, but not with a yes or no that could be read")):
            with self.subTest(answer=answer):
                prompt = ibkr_webapi._prompt_in(_row())
                prompt.update(answer=answer, raised="TimeoutError")
                line = ibkr_webapi._prompt_line("x", prompt)
                self.assertIn(f", {said} (the reply raised TimeoutError); it asked: ", line)
        # A prompt nobody answered has no reply that could have raised.
        prompt = ibkr_webapi._prompt_in(_row())
        prompt.update(raised="TimeoutError")
        self.assertIn(", not answered; ", ibkr_webapi._prompt_line("x", prompt))
        prompt = ibkr_webapi._prompt_in(_row())
        prompt.update(answer=True, raised=None)
        self.assertIn(", answered yes; ", ibkr_webapi._prompt_line("x", prompt))

    def test_the_text_stays_on_one_line(self):
        line = self._line(text="<h4>Confirm</h4>\n  The order\r\n\texceeds   the cap.\n")
        self.assertNotIn("\n", line)
        self.assertTrue(line.endswith("it asked: '<h4>Confirm</h4> The order exceeds the cap.'"))

    def test_the_account_is_taken_out_of_the_text(self):
        line = self._line(account="UTEST01", text="Order for UTEST01: sure? (UTEST01)")
        self.assertNotIn("UTEST01", line)
        self.assertTrue(line.endswith("'Order for <account>: sure? (<account>)'"))
        # Without an account to look for the text is left as it is.
        for account in (None, ""):
            self.assertTrue(self._line(account=account, text="Order for UTEST01")
                            .endswith("'Order for UTEST01'"))

    def test_the_account_is_taken_out_however_it_is_written_and_wherever_it_stands(self):
        prompt = ibkr_webapi._prompt_in([{
            "message": ["for utest01, Utest01 and xUTEST01x"], "messageIds": ["UTEST01", "o1"],
            "acct_UTEST01": 1}])
        line = ibkr_webapi._prompt_line("SELL 100 7203.T (kt-UTEST01-5)", prompt, "UTEST01")
        self.assertNotIn("utest01", line.lower())
        self.assertEqual(
            line, "IBKR order prompt for SELL 100 7203.T (kt-<account>-5): "
                  "ids ['<account>', 'o1'], fields ['acct_<account>', 'message', 'messageIds'], "
                  "not answered; it asked: 'for <account>, <account> and x<account>x'")
        # An id that is a part of a regular expression is looked for as it is written.
        prompt = ibkr_webapi._prompt_in([{"message": ["for U.1 and UX1"]}])
        self.assertTrue(ibkr_webapi._prompt_line("x", prompt, "U.1")
                        .endswith("'for <account> and UX1'"))

    def test_anything_of_the_shape_of_an_account_id_is_taken_out(self):
        # Whose ever it is: one letter or two, then six to nine digits.
        text = "U1234567 DU1112223 (F123456) U123456789, not U12345, U1234567890, ABC123456"
        for account in (None, "UTEST01"):
            with self.subTest(account=account):
                self.assertTrue(self._line(account=account, text=text).endswith(
                    "'<account> <account> (<account>) <account>, not U12345, U1234567890, "
                    "ABC123456'"))
        prompt = ibkr_webapi._prompt_in([{"message": ["m"], "messageIds": ["DU1112223"],
                                          "U1234567": 1}])
        self.assertEqual(ibkr_webapi._prompt_line("x", prompt),
                         "IBKR order prompt for x: ids ['<account>'], "
                         "fields ['<account>', 'message', 'messageIds'], not answered; "
                         "it asked: 'm'")

    def test_what_is_no_account_id_stays(self):
        text = ("ids o163 o10331 p12, order kt-9289-1700000000 for 7203.T, 153,400 JPY, "
                "JPY153400, 1234567, 2026-12-25 15:21:07, u1234567")
        prompt = ibkr_webapi._prompt_in([{"message": [text], "messageIds": ["o163", "o10331"]}])
        line = ibkr_webapi._prompt_line("SELL 100 7203.T (kt-9289-1700000000)", prompt, "UTEST01")
        self.assertEqual(
            line, "IBKR order prompt for SELL 100 7203.T (kt-9289-1700000000): "
                  "ids ['o163', 'o10331'], fields ['message', 'messageIds'], not answered; "
                  f"it asked: {text!r}")

    def test_an_account_id_at_the_cut_leaves_no_part_of_itself(self):
        limit = ibkr_webapi._PROMPT_TEXT_MAX
        for text in ("a" * (limit - 4) + " UTEST01 tail", "a" * (limit - 4) + " U1234567 tail"):
            with self.subTest(text=text[-14:]):
                line = self._line(account="UTEST01", text=text)
                self.assertNotIn("UTES", line)
                self.assertNotIn("U123", line)
                self.assertIn("a <ac (+", line)

    def test_a_long_text_is_cut_and_says_by_how_much(self):
        limit = ibkr_webapi._PROMPT_TEXT_MAX
        self.assertEqual(limit, 600)
        self.assertTrue(self._line(text="a" * limit).endswith(repr("a" * limit)))
        line = self._line(text="a" * limit + "bcd")
        self.assertTrue(line.endswith(repr("a" * limit + " (+3 characters)")))

    def test_every_text_of_a_prompt_is_given_and_cut_for_itself(self):
        limit = ibkr_webapi._PROMPT_TEXT_MAX
        prompt = ibkr_webapi._prompt_in([{"message": ["a" * (limit + 1), "b" * (limit + 2)]}])
        self.assertTrue(ibkr_webapi._prompt_line("x", prompt).endswith(
            f"it asked: {'a' * limit + ' (+1 characters)'!r} | "
            f"{'b' * limit + ' (+2 characters)'!r}"))
        prompt = ibkr_webapi._prompt_in([{"message": ["first", "second"]}])
        line = ibkr_webapi._prompt_line("BUY 100 7203.T (kt-1-2)", prompt)
        self.assertTrue(line.endswith("ids [], fields ['message'], not answered; "
                                      "it asked: 'first' | 'second'"))

    def test_a_prompt_without_a_text(self):
        prompt = ibkr_webapi._prompt_in([{"message": []}])
        self.assertTrue(ibkr_webapi._prompt_line("x", prompt).endswith("it asked: nothing"))


class WatchingTests(unittest.TestCase):
    """_prompts_logged around a client's own calls."""

    def _run(self, client, body, account="U0"):
        out = io.StringIO()
        with redirect_stdout(out):
            with ibkr_webapi._prompts_logged(client, "SELL 100 7203.T (kt-123-5)", account):
                result = body(client)
        return result, _lines(out.getvalue())

    def test_every_call_goes_on_as_it_came_and_comes_back_as_it_was(self):
        first, second, third = _Result(ACK), _Result({"x": 1}), _Result(None)
        client = _Client(first, second, third)

        def body(c):
            return (c.post("iserver/account/U0/orders", {"orders": [1]}),
                    c.post(path="tickle", params=None, log=False),
                    c.post("iserver/reply/abc", params={"confirmed": True}, base_url="b"))

        got, lines = self._run(client, body)
        self.assertIs(got[0], first)
        self.assertIs(got[1], second)
        self.assertIs(got[2], third)
        self.assertEqual(client.posts, [
            ("iserver/account/U0/orders", {"orders": [1]}, {}),
            ("tickle", None, {"log": False}),
            ("iserver/reply/abc", {"confirmed": True}, {"base_url": "b"})])
        self.assertEqual(lines, [])

    def test_the_client_is_left_as_it_was(self):
        client = _Client(_Result(_row()), _Result(ACK))
        before = client.post
        self._run(client, lambda c: c.place_order("o", {"": True}, account_id="U0"))
        self.assertNotIn("post", vars(client))
        self.assertEqual(client.post, before)

        # Also when the order raises.
        client = _Client(TimeoutError("x"))
        with self.assertRaises(TimeoutError):
            self._run(client, lambda c: c.place_order("o", {"": True}, account_id="U0"))
        self.assertNotIn("post", vars(client))

        # A post of the instance's own is put back, not removed.
        client = _Client()
        own = mock.Mock(return_value=_Result(ACK))
        client.post = own
        self._run(client, lambda c: c.post("iserver/account/U0/orders", {}))
        self.assertIs(vars(client)["post"], own)
        own.assert_called_once_with("iserver/account/U0/orders", {})

    def test_while_the_block_runs_the_calls_are_watched(self):
        client = _Client(_Result(ACK))
        seen = []

        def body(c):
            seen.append("post" in vars(c))
            return c.post("iserver/account/U0/orders", {})

        self._run(client, body)
        self.assertEqual(seen, [True])

    def test_a_prompt_and_its_answer(self):
        client = _Client(_Result(_row()), _Result(ACK))
        result, lines = self._run(
            client, lambda c: c.place_order("o", {"": True}, account_id="U0"))
        self.assertEqual(result.data, ACK)
        self.assertEqual(lines, [
            "IBKR order prompt for SELL 100 7203.T (kt-123-5): ids ['o163'], "
            "fields ['id', 'isSuppressed', 'message', 'messageIds'], answered yes; "
            f"it asked: {MARKET!r}"])

    def test_prompt_after_prompt_each_with_its_own_answer(self):
        client = _Client(_Result(_row("first?", ("o1",))), _Result(_row("second?", ("o2",))),
                         _Result(_row("third?", ("o3",))), _Result(ACK))
        _, lines = self._run(client, lambda c: c.place_order("o", {"": True}, account_id="U0"))
        self.assertEqual(len(lines), 3)
        for line, (ident, text) in zip(lines, (("o1", "first?"), ("o2", "second?"),
                                               ("o3", "third?"))):
            self.assertIn(f"ids ['{ident}']", line)
            self.assertIn(", answered yes; ", line)
            self.assertTrue(line.endswith(f"it asked: '{text}'"))

    def test_the_answer_that_was_sent_is_the_one_logged(self):
        client = _Client(_Result(_row()), _Result(ACK))

        def body(c):
            c.post("iserver/account/U0/orders", {})
            c.post("iserver/reply/reply-1", params={"confirmed": False})

        _, lines = self._run(client, body)
        self.assertEqual(len(lines), 1)
        self.assertIn(", answered no; ", lines[0])

    def test_path_and_body_are_read_by_position_and_by_name(self):
        # ibind gives the path by position and the body by name; the other
        # two ways are read as well.
        client = _Client(_Result(_row()), _Result(ACK))

        def body(c):
            c.post(path="iserver/account/U0/orders", params={})
            c.post("iserver/reply/reply-1", {"confirmed": False})

        _, lines = self._run(client, body)
        self.assertEqual(len(lines), 1)
        self.assertIn(", answered no; ", lines[0])
        self.assertEqual(client.posts, [
            ("iserver/account/U0/orders", {}, {}),
            ("iserver/reply/reply-1", {"confirmed": False}, {})])

    def test_a_prompt_that_gets_no_reply_is_logged_as_not_answered(self):
        client = _Client(_Result(_row()))
        with self.assertRaises(RuntimeError):
            out = io.StringIO()
            with redirect_stdout(out):
                with ibkr_webapi._prompts_logged(client, "BUY 100 7203.T (kt-1-2)", "U0"):
                    client.place_order("o", {"": False}, account_id="U0")
        lines = _lines(out.getvalue())
        self.assertEqual(len(lines), 1)
        self.assertIn(", not answered; ", lines[0])
        self.assertEqual(len(client.posts), 1)

    def test_an_answer_whose_reply_is_lost_is_still_logged_as_sent(self):
        lost = TimeoutError("read timed out")
        client = _Client(_Result(_row()), lost)
        out = io.StringIO()
        with self.assertRaises(TimeoutError) as cm:
            with redirect_stdout(out):
                with ibkr_webapi._prompts_logged(client, "SELL 100 7203.T (kt-123-5)", "U0"):
                    client.place_order("o", {"": True}, account_id="U0")
        self.assertIs(cm.exception, lost)
        self.assertIsNone(cm.exception.__context__)
        self.assertIsNone(cm.exception.__cause__)
        lines = _lines(out.getvalue())
        self.assertEqual(len(lines), 1)
        self.assertIn(", answered yes (the reply raised TimeoutError); ", lines[0])

    def test_an_error_that_comes_through_the_call_keeps_what_it_came_with(self):
        # Cause and context are what the adapter and its callers read.
        root = OSError("socket closed")
        try:
            try:
                raise root
            except OSError as e:
                raise ExternalBrokerError("lost") from e
        except ExternalBrokerError as e:
            chained = e
        for error in (chained, KeyboardInterrupt(), SystemExit(3)):
            with self.subTest(type(error).__name__):
                client = _Client(_Result(_row()), error)
                out = io.StringIO()
                with self.assertRaises(type(error)) as cm:
                    with redirect_stdout(out):
                        with ibkr_webapi._prompts_logged(client, "x", "U0"):
                            client.place_order("o", {"": True}, account_id="U0")
                self.assertIs(cm.exception, error)
                self.assertIs(cm.exception.__cause__, root if error is chained else None)
                self.assertIs(cm.exception.__context__, root if error is chained else None)
                self.assertNotIn("post", vars(client))
                lines = _lines(out.getvalue())
                self.assertEqual(len(lines), 1)
                self.assertIn(f", answered yes (the reply raised {type(error).__name__}); ",
                              lines[0])

    def test_an_order_request_that_raises_is_no_reply_that_raised(self):
        # Only the reply to a prompt is marked: the order request before
        # any prompt, or after one, is not an answer.
        client = _Client(_Result(_row()), _Result(ACK), TimeoutError("x"))

        def body(c):
            c.place_order("o", {"": True}, account_id="U0")
            c.post("iserver/account/U0/orders", {})

        out = io.StringIO()
        with self.assertRaises(TimeoutError):
            with redirect_stdout(out):
                with ibkr_webapi._prompts_logged(client, "x", "U0"):
                    body(client)
        lines = _lines(out.getvalue())
        self.assertEqual(len(lines), 1)
        self.assertIn(", answered yes; ", lines[0])

    def test_a_reply_whose_answer_cannot_be_read_is_not_logged_as_none(self):
        for params in ("not a dict", None, {}, {"confirmed": "true"}, {"confirmed": 1},
                       {"confirmed": None}, ["confirmed"]):
            with self.subTest(params=params):
                client = _Client(_Result(_row()), _Result(ACK))

                def body(c):
                    c.post("iserver/account/U0/orders", {})
                    c.post("iserver/reply/reply-1", params)

                _, lines = self._run(client, body)
                self.assertEqual(client.posts[1][:2], ("iserver/reply/reply-1", params))
                self.assertEqual(len(lines), 1)
                self.assertIn(", answered, but not with a yes or no that could be read; ",
                              lines[0])

    def test_a_reply_before_any_prompt_is_no_answer_to_one(self):
        client = _Client(_Result(ACK), _Result(_row()))

        def body(c):
            c.post("iserver/reply/stale", params={"confirmed": True})
            c.post("iserver/account/U0/orders", {})

        _, lines = self._run(client, body)
        self.assertEqual(len(lines), 1)
        self.assertIn(", not answered; ", lines[0])

    def test_only_the_order_and_its_replies_are_read(self):
        prompt = _Result(_row())
        for path in ("tickle", "iserver/account/U0/orders/whatif", "iserver/account/order",
                     "iserver/replyx/1", "iserver/reply", "orders", "",
                     "iserver/marketdata/snapshot"):
            with self.subTest(path=path):
                client = _Client(prompt)
                got, lines = self._run(client, lambda c: c.post(path, {}))
                self.assertIs(got, prompt)
                self.assertEqual(lines, [])
        for path in ("iserver/account/U0/orders", "/iserver/account/U0/orders",
                     "iserver/reply/abc", "/iserver/reply/abc"):
            with self.subTest(path=path):
                client = _Client(prompt)
                _, lines = self._run(client, lambda c: c.post(path, {}))
                self.assertEqual(len(lines), 1)

    def test_another_call_in_between_changes_no_answer(self):
        # The keep-alive thread uses the same client while an order is placed.
        client = _Client(_Result(_row()), _Result({}), _Result(ACK), _Result({}))

        def body(c):
            c.post("iserver/account/U0/orders", {})
            c.post("tickle", {"confirmed": False})
            c.post("iserver/reply/reply-1", params={"confirmed": True})
            c.post("tickle", {})

        _, lines = self._run(client, body)
        self.assertEqual(len(lines), 1)
        self.assertIn(", answered yes; ", lines[0])

    def test_a_reply_that_is_not_a_result_object_is_read_as_the_body(self):
        client = _Client(_row())
        got, lines = self._run(client, lambda c: c.post("iserver/account/U0/orders", {}))
        self.assertEqual(got, _row())
        self.assertEqual(len(lines), 1)

    def test_nothing_that_goes_wrong_in_the_watching_reaches_the_order(self):
        class Odd:
            @property
            def data(self):
                raise RuntimeError("cannot be read")

        odd = Odd()
        client = _Client(odd)
        got, lines = self._run(client, lambda c: c.post("iserver/account/U0/orders", {}))
        self.assertIs(got, odd)
        self.assertEqual(lines, [])

        # A path it cannot even turn into text is passed on as it came.
        class NoText:
            def __str__(self):
                raise RuntimeError("no text")

        path = NoText()
        client = _Client(_Result(_row()))
        got, lines = self._run(client, lambda c: c.post(path, {}))
        self.assertIs(client.posts[0][0], path)
        self.assertEqual(lines, [])

        # Arguments it cannot make sense of are passed on all the same.
        client = _Client(_Result(_row()), _Result(ACK), _Result(ACK))

        def body(c):
            c.post("iserver/account/U0/orders", {})
            return (c.post("iserver/reply/1", "not a dict"), c.post())

        with self.assertRaises(TypeError):          # the client's own: post() needs a path
            self._run(client, body)
        self.assertEqual(client.posts[1], ("iserver/reply/1", "not a dict", {}))

        # A log line that cannot be written is not the order's problem.
        client = _Client(_Result(_row()), _Result(ACK))
        with mock.patch.object(builtins, "print", side_effect=OSError("closed")):
            with ibkr_webapi._prompts_logged(client, "x", "U0"):
                result = client.place_order("o", {"": True}, account_id="U0")
        self.assertEqual(result.data, ACK)
        self.assertNotIn("post", vars(client))

    def test_a_line_that_cannot_be_written_does_not_take_the_others_with_it(self):
        written = []

        def fussy(line, **kwargs):
            if "first?" in line:
                raise OSError("no")
            written.append((line, kwargs))

        client = _Client(_Result(_row("first?")), _Result(_row("second?")),
                         _Result(_row("third?")), _Result(ACK))
        with mock.patch.object(builtins, "print", side_effect=fussy):
            with ibkr_webapi._prompts_logged(client, "x", "U0"):
                client.place_order("o", {"": True}, account_id="U0")
        self.assertEqual([line.rsplit(": ", 1)[-1] for line, _ in written],
                         ["'second?'", "'third?'"])
        # Written at once: the monitor's output is not a terminal.
        self.assertEqual([kwargs for _, kwargs in written], [{"flush": True}] * 2)

        # The same when the line itself cannot be made.
        client = _Client(_Result(_row("first?")), _Result(_row("second?")), _Result(ACK))
        real = ibkr_webapi._prompt_line
        out = io.StringIO()
        with mock.patch.object(
                ibkr_webapi, "_prompt_line",
                side_effect=lambda what, prompt, account: (
                    1 / 0 if prompt["texts"] == ["first?"] else real(what, prompt, account))):
            with redirect_stdout(out):
                with ibkr_webapi._prompts_logged(client, "x", "U0"):
                    client.place_order("o", {"": True}, account_id="U0")
        self.assertEqual(len(_lines(out.getvalue())), 1)
        self.assertTrue(out.getvalue().endswith("'second?'\n"))

    def test_an_output_that_takes_ascii_only_gets_the_line_in_ascii(self):
        raw = io.BytesIO()
        out = io.TextIOWrapper(raw, encoding="ascii", errors="strict")
        client = _Client(_Result(_row("\u6210\u884c\u6ce8\u6587\u3067\u3059\u304b?")),
                         _Result(_row("plain?")), _Result(ACK))
        with redirect_stdout(out):
            with ibkr_webapi._prompts_logged(client, "SELL 100 7203.T (kt-123-5)", "U0"):
                client.place_order("o", {"": True}, account_id="U0")
        out.flush()
        lines = _lines(raw.getvalue().decode("ascii"))
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].endswith(
            "it asked: '\\u6210\\u884c\\u6ce8\\u6587\\u3067\\u3059\\u304b?'"))
        self.assertTrue(lines[1].endswith("it asked: 'plain?'"))

    def test_a_client_that_cannot_be_watched_is_left_alone(self):
        class Slots:
            __slots__ = ("calls",)

            def post(self, path, params=None):
                return _Result(_row())

        class NoPost:
            pass

        class DeadPost:
            post = "not a function"

        for client in (Slots(), NoPost(), DeadPost(), None, object()):
            with self.subTest(type(client).__name__):
                out = io.StringIO()
                with redirect_stdout(out):
                    with ibkr_webapi._prompts_logged(client, "x", "U0"):
                        if isinstance(client, Slots):
                            client.post("iserver/account/U0/orders", {})
                self.assertEqual(out.getvalue(), "")
                if isinstance(client, (NoPost, DeadPost)):
                    self.assertEqual(vars(client), {})

    def test_an_error_in_the_block_comes_out_untouched(self):
        for client in (_Client(), object()):
            with self.subTest(type(client).__name__):
                error = ValueError("the order's own")
                with self.assertRaises(ValueError) as cm:
                    with ibkr_webapi._prompts_logged(client, "x", "U0"):
                        raise error
                self.assertIs(cm.exception, error)
                self.assertIsNone(cm.exception.__context__)
                self.assertIsNone(cm.exception.__cause__)


class ExternalBrokerError(Exception):
    """Same name and shape as ibind's; the adapter goes by the name."""

    def __init__(self, *args, status_code=None):
        self.status_code = status_code
        super().__init__(*args)


class AdapterTests(unittest.TestCase):
    """place_order with a client that works the way ibind does."""

    def setUp(self):
        self.fake_ibind = mock.MagicMock()
        for p in (mock.patch.dict(sys.modules, {"ibind": self.fake_ibind}),
                  mock.patch.object(ibkr_webapi.time, "sleep"),
                  mock.patch.object(ibkr_webapi.time, "time", return_value=1700000000.9)):
            p.start()
            self.addCleanup(p.stop)
        self.b = ibkr_webapi.IBKRWebAPIBroker(account_id="UTEST01", paper=False)
        self.b._ensure_brokerage_session = lambda c=None: None
        self.b._conid_cache["7203.T"] = 123

    def _place(self, *steps, side="SELL", **kwargs):
        self.client = _Client(*steps)
        self.client._max_retries = 3
        self.b._client = self.client
        out = io.StringIO()
        try:
            with redirect_stdout(out):
                return self.b.place_order("7203.T", side, 100, **kwargs)
        finally:
            self.lines = _lines(out.getvalue())
            self.out = out.getvalue()

    def test_an_order_without_a_prompt_logs_nothing(self):
        result = self._place(_Result(ACK))
        self.assertEqual((result["order_id"], result["status"], result["filled_shares"]),
                         ("77", "Filled", 100))
        self.assertEqual(self.out, "")

    def test_a_prompt_is_confirmed_as_before_and_logged(self):
        result = self._place(_Result(_row("Order for UTEST01.\nSure?")), _Result(ACK))
        self.assertEqual(result, {
            "order_id": "77", "perm_id": None, "status": "Filled", "ticker": "7203.T",
            "side": "SELL", "shares": 100, "filled_shares": 100, "avg_fill_price": 1000.0,
            "coid": "kt-123-1700000000"})
        self.assertEqual([p[:2] for p in self.client.posts], [
            ("iserver/account/UTEST01/orders", {"orders": [self.fake_ibind.OrderRequest()]}),
            ("iserver/reply/reply-1", {"confirmed": True})])
        self.assertEqual(self.lines, [
            "IBKR order prompt for SELL 100 7203.T (kt-123-1700000000): ids ['o163'], "
            "fields ['id', 'isSuppressed', 'message', 'messageIds'], answered yes; "
            "it asked: 'Order for <account>. Sure?'"])
        self.assertNotIn("UTEST01", self.out)
        self.assertNotIn("post", vars(self.client))
        self.assertEqual(self.client._max_retries, 3)

    def test_the_line_names_the_order_it_was_asked_for(self):
        self._place(_Result(_row()), _Result(ACK), side="STRONG_BUY", coid="kt-123-5")
        self.assertTrue(self.lines[0].startswith(
            "IBKR order prompt for BUY 100 7203.T (kt-123-5): "))

    def test_the_prompt_is_logged_when_the_order_is_refused_after_it(self):
        refusal = ExternalBrokerError(
            "IbkrClient: response error Result(...) :: 400 :: Bad Request :: "
            '{"error": "rejected"}', status_code=400)
        with self.assertRaises(ExternalBrokerError) as cm:
            self._place(_Result(_row()), refusal)
        self.assertIs(cm.exception, refusal)
        self.assertEqual(len(self.lines), 1)
        self.assertIn(", answered yes (the reply raised ExternalBrokerError); ", self.lines[0])
        self.assertNotIn("post", vars(self.client))

    def test_the_prompt_is_logged_when_the_outcome_is_unknown(self):
        lost = TimeoutError("IbkrClient: Reached max retries (0)")
        with self.assertRaises(OrderOutcomeUnknown) as cm:
            self._place(_Result(_row()), lost)
        self.assertIs(cm.exception.__cause__, lost)
        self.assertEqual(cm.exception.coid, "kt-123-1700000000")
        self.assertEqual(len(self.lines), 1)
        self.assertIn(", answered yes (the reply raised TimeoutError); ", self.lines[0])
        self.assertNotIn("post", vars(self.client))
        self.assertEqual(self.client._max_retries, 3)

    def test_the_request_is_still_sent_once_while_it_is_watched(self):
        self.client = _Client(_Result(_row()), _Result(ACK))
        self.client._max_retries = 3
        self.b._client = self.client
        seen = []
        real = self.client.post
        self.client.post = lambda *a, **k: (seen.append(self.client._max_retries), real(*a, **k))[1]
        with redirect_stdout(io.StringIO()):
            self.b.place_order("7203.T", "SELL", 100)
        self.assertEqual(seen, [0, 0])
        self.assertEqual(self.client._max_retries, 3)

    def test_a_read_only_adapter_sends_and_logs_nothing(self):
        self.b.readonly = True
        with self.assertRaises(PermissionError):
            self._place(_Result(_row()), _Result(ACK))
        self.assertEqual(self.client.posts, [])
        self.assertEqual(self.out, "")


@unittest.skipUnless(importlib.util.find_spec("ibind"), "ibind is not installed")
class RealIbindPromptTests(unittest.TestCase):
    """The real ibind client and its real question handling; only its HTTP
    session is scripted."""

    ACK = (200, [{"order_id": "77", "order_status": "Submitted"}])

    @staticmethod
    def _question(text=MARKET, ids=("o163",), reply_id="q1"):
        return (200, [{"id": reply_id, "message": [text], "isSuppressed": False,
                       "messageIds": list(ids)}])

    def setUp(self):
        import requests
        from ibind import IbkrClient

        self.requests = requests
        for p in (mock.patch.object(ibkr_webapi.time, "sleep"),
                  mock.patch.object(ibkr_webapi.time, "time", return_value=1700000000.9)):
            p.start()
            self.addCleanup(p.stop)
        self.client = IbkrClient(url="https://localhost:5000/v1/api/", use_oauth=False,
                                 auto_register_shutdown=False)
        self.sent = []
        self.b = ibkr_webapi.IBKRWebAPIBroker(account_id="UTEST01", paper=False)
        self.b._client = self.client
        self.b._ensure_brokerage_session = lambda c=None: None
        self.b._resolve_conid = lambda ticker: 123

    def _script(self, *steps):
        steps = list(steps)

        def answer(step, url):
            if isinstance(step, Exception):
                raise step
            status, body = step
            r = self.requests.models.Response()
            r.status_code = status
            r._content = (body if isinstance(body, str) else json.dumps(body)).encode()
            r.reason = "x"
            r.url = url
            return r

        def request(method, url, **kw):
            if "order/status" in url:
                return answer((200, {"order_status": "Filled", "cum_fill": "100",
                                     "average_price": "1000"}), url)
            self.sent.append((method, url.split("/v1/api/")[-1], kw.get("json")))
            return answer(steps.pop(0), url)

        self.client._session.request = request

    def _place(self):
        out = io.StringIO()
        try:
            with redirect_stdout(out):
                return self.b.place_order("7203.T", "SELL", 100)
        finally:
            self.lines = _lines(out.getvalue())
            self.out = out.getvalue()

    def _same_client_as_before(self):
        from ibind import IbkrClient

        self.assertNotIn("post", vars(self.client))
        self.assertEqual(self.client.post.__func__, IbkrClient.post)
        self.assertEqual(self.client._max_retries, 3)

    def test_ibind_sends_the_order_and_its_replies_through_post(self):
        # What the watching rests on. If a later ibind goes another way,
        # this fails instead of the log falling silent.
        self._script(self._question(), self.ACK)
        with mock.patch.object(type(self.client), "post", autospec=True,
                               side_effect=type(self.client).post) as post:
            self._place()
        self.assertEqual(len(self.lines), 1)
        paths = [call.args[1] for call in post.call_args_list]
        self.assertEqual(paths, ["iserver/account/UTEST01/orders", "iserver/reply/q1"])
        self.assertEqual(post.call_args_list[1].kwargs, {"params": {"confirmed": True}})

    def test_a_prompt_is_confirmed_and_logged(self):
        self._script(self._question("Order for UTEST01.\nSure?"), self.ACK)
        result = self._place()
        self.assertEqual((result["order_id"], result["status"], result["filled_shares"],
                          result["avg_fill_price"], result["coid"]),
                         ("77", "Filled", 100, 1000.0, "kt-123-1700000000"))
        self.assertEqual([(m, path) for m, path, _ in self.sent], [
            ("POST", "iserver/account/UTEST01/orders"), ("POST", "iserver/reply/q1")])
        self.assertEqual(self.sent[1][2], {"confirmed": True})
        self.assertEqual(self.lines, [
            "IBKR order prompt for SELL 100 7203.T (kt-123-1700000000): ids ['o163'], "
            "fields ['id', 'isSuppressed', 'message', 'messageIds'], answered yes; "
            "it asked: 'Order for <account>. Sure?'"])
        self.assertNotIn("UTEST01", self.out)
        self._same_client_as_before()

    def test_an_order_without_a_prompt_logs_nothing(self):
        self._script(self.ACK)
        self.assertEqual(self._place()["order_id"], "77")
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.out, "")
        self._same_client_as_before()

    def test_prompt_after_prompt(self):
        self._script(self._question("first?", ("o1",), "q1"),
                     self._question("second?", ("o2", "o3"), "q2"), self.ACK)
        self.assertEqual(self._place()["order_id"], "77")
        self.assertEqual([path for _, path, _ in self.sent], [
            "iserver/account/UTEST01/orders", "iserver/reply/q1", "iserver/reply/q2"])
        self.assertEqual(len(self.lines), 2)
        self.assertIn("ids ['o1'], ", self.lines[0])
        self.assertTrue(self.lines[0].endswith("answered yes; it asked: 'first?'"))
        self.assertIn("ids ['o2', 'o3'], ", self.lines[1])
        self.assertTrue(self.lines[1].endswith("answered yes; it asked: 'second?'"))

    def test_the_prompt_is_logged_when_the_confirmation_is_lost(self):
        self._script(self._question(), self.requests.exceptions.ReadTimeout("read timed out"))
        with self.assertRaises(OrderOutcomeUnknown) as cm:
            self._place()
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(len(self.lines), 1)
        self.assertIn(", answered yes (the reply raised TimeoutError); ", self.lines[0])
        # The chain the callers read is ibind's own.
        cause = cm.exception.__cause__
        self.assertEqual(type(cause).__name__, "TimeoutError")
        self.assertIsInstance(cause.__cause__, self.requests.exceptions.ReadTimeout)
        self._same_client_as_before()

    def test_an_answer_that_never_left_is_told_from_one_that_arrived(self):
        # The reply request fails before it is sent (signing it, say): one
        # request went out, and the line does not claim more than that an
        # answer was given.
        self._script(self._question(), self.ACK)
        with mock.patch.object(self.client, "_get_headers",
                               side_effect=[{}, RuntimeError("cannot sign")]):
            with self.assertRaises(OrderOutcomeUnknown):
                self._place()
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(len(self.lines), 1)
        self.assertIn(", answered yes (the reply raised RuntimeError); ", self.lines[0])
        self._same_client_as_before()

    def test_the_prompt_is_logged_when_the_broker_refuses_after_it(self):
        # An HTTP error comes out of the reply request itself; an error in
        # the body of a 200 is a reply that came back.
        for refusal, said in (((400, {"error": "rejected"}),
                               "answered yes (the reply raised ExternalBrokerError)"),
                              ((200, {"error": "rejected"}), "answered yes")):
            with self.subTest(refusal=refusal):
                self.sent.clear()
                self._script(self._question(), refusal)
                with self.assertRaises(Exception) as cm:
                    self._place()
                self.assertNotIsInstance(cm.exception, OrderOutcomeUnknown)
                self.assertEqual(len(self.sent), 2)
                self.assertEqual(len(self.lines), 1)
                self.assertIn(f", {said}; it asked: ", self.lines[0])
                self._same_client_as_before()

    def test_prompts_without_end(self):
        # ibind gives up after twenty answers: the order request, twenty
        # replies, and the twenty-first prompt stays without one.
        self._script(*[self._question(f"prompt {n}?", (f"o{n}",), f"q{n}") for n in range(30)])
        with self.assertRaises(OrderOutcomeUnknown):
            self._place()
        self.assertEqual(len(self.sent), 21)
        self.assertEqual(len(self.lines), 21)
        for n, line in enumerate(self.lines):
            self.assertIn(f"ids ['o{n}'], ", line)
            self.assertIn(", answered yes; " if n < 20 else ", not answered; ", line)
            self.assertTrue(line.endswith(f"it asked: 'prompt {n}?'"))
        self._same_client_as_before()

    def test_a_refusal_before_any_prompt_logs_nothing(self):
        self._script((400, {"error": "Invalid quantity"}))
        with self.assertRaises(Exception):
            self._place()
        self.assertEqual(self.out, "")
        self._same_client_as_before()

    def test_a_prompt_nobody_answers_is_logged_as_not_answered(self):
        # Not what the adapter does today (it answers every prompt): this
        # is what the log shows once some prompts are declined. ibind sends
        # no reply for a prompt it has no "yes" for; it raises.
        for answers, unknown in (({"": False}, False), ({}, True)):
            with self.subTest(answers=answers):
                self.sent.clear()
                self.b._answers = lambda a=answers: a
                self._script(self._question(), self.ACK)
                with self.assertRaises(Exception) as cm:
                    self._place()
                self.assertEqual(isinstance(cm.exception, OrderOutcomeUnknown), unknown)
                self.assertEqual(len(self.sent), 1)
                self.assertEqual(len(self.lines), 1)
                self.assertIn(", not answered; ", self.lines[0])
                self._same_client_as_before()

    def test_other_calls_of_the_client_are_not_touched_afterwards(self):
        self._script(self._question(), self.ACK, (200, {"session": "x"}))
        self._place()
        self.client.post("tickle")
        self.assertEqual(self.sent[-1][:2], ("POST", "tickle"))


if __name__ == "__main__":
    unittest.main()
