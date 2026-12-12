"""A dropped Web API client must not keep its keep-alive thread.

Regression for issue #65. ibind starts a "tickler" thread when an OAuth
client is constructed; it calls /tickle once a minute until it is stopped.
The adapter dropped a client in two places without stopping it:

- is_healthy(), on any failure (`self._client = None`);
- connect(), when the brokerage session did not establish: the client that
  had just been built was never kept, and never stopped.

Each reconnect attempt therefore left one more thread tickling an old
session, and the adapter retries every 30 s. Measured with the real client
(network stubbed): 1 thread after connect, 6 after five failed health checks
with a reconnect each, 16 after ten more connects that did not establish.

No network. The first class uses a fake client and runs everywhere; the
second uses the real ibind client with its requests stubbed and is skipped
where ibind is not installed.
"""

import importlib.util
import io
import sys
import threading
import time
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

from kabu_trader.brokers import ibkr_webapi

STOP_TIMEOUT = ibkr_webapi._TICKLER_STOP_TIMEOUT_S


def _client(established=True):
    client = mock.MagicMock()
    client.authentication_status.return_value.data = {"established": established}
    return client


class DroppedClientTests(unittest.TestCase):
    def setUp(self):
        out = redirect_stdout(io.StringIO())
        self.out = out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        p = mock.patch.object(ibkr_webapi.time, "sleep")
        p.start()
        self.addCleanup(p.stop)
        self.fake_ibind = mock.MagicMock()
        p = mock.patch.dict(sys.modules, {
            "ibind": self.fake_ibind, "ibind.oauth": self.fake_ibind.oauth,
            "ibind.oauth.oauth1a": self.fake_ibind.oauth.oauth1a})
        p.start()
        self.addCleanup(p.stop)

    def _broker(self, client=None):
        b = ibkr_webapi.IBKRWebAPIBroker(account_id="U0", paper=False)
        b._reconnect_min_interval = 0
        b._client = client
        return b

    # --- is_healthy ---

    def test_a_failed_health_check_stops_the_dropped_clients_tickler(self):
        client = _client()
        client.tickle.side_effect = ConnectionError("tickle failed")
        b = self._broker(client)
        ok, why = b.is_healthy()
        self.assertIs(ok, False)
        self.assertIn("ConnectionError: tickle failed", why)
        self.assertIsNone(b._client)
        client.stop_tickler.assert_called_once_with(STOP_TIMEOUT)

    def test_a_session_that_is_no_longer_established_counts_too(self):
        client = _client(established=False)
        b = self._broker(client)
        ok, why = b.is_healthy()
        self.assertIs(ok, False)
        self.assertIn("not established", why)
        self.assertIsNone(b._client)
        client.stop_tickler.assert_called_once_with(STOP_TIMEOUT)

    def test_only_the_thread_is_stopped_there_is_no_logout(self):
        # The next client uses the same OAuth consumer; logging the old one
        # out might end the new one's session.
        client = _client()
        client.tickle.side_effect = ConnectionError("x")
        self._broker(client).is_healthy()
        client.oauth_shutdown.assert_not_called()
        client.logout.assert_not_called()
        client.close.assert_not_called()

    def test_a_healthy_client_is_kept_with_its_tickler(self):
        client = _client()
        b = self._broker(client)
        self.assertEqual(b.is_healthy(), (True, "ok"))
        self.assertIs(b._client, client)
        client.stop_tickler.assert_not_called()

    def test_nothing_to_stop_while_a_reconnect_is_held_back(self):
        b = self._broker(None)
        b._reconnect_min_interval = 30.0
        b._last_connect_attempt = time.time()
        ok, why = b.is_healthy()
        self.assertIs(ok, False)
        self.assertIn("not connected", why)
        self.fake_ibind.IbkrClient.assert_not_called()

    def test_a_tickler_that_cannot_be_stopped_does_not_break_the_health_check(self):
        client = _client()
        client.tickle.side_effect = ConnectionError("x")
        client.stop_tickler.side_effect = RuntimeError("thread stuck")
        b = self._broker(client)
        ok, _ = b.is_healthy()                       # never raises
        self.assertIs(ok, False)
        self.assertIsNone(b._client)
        self.assertIn("could not stop the keep-alive thread of a dropped client "
                      "(RuntimeError: thread stuck)", self.out.getvalue())

    def test_each_dropped_client_is_stopped_once_over_several_rounds(self):
        clients = [_client() for _ in range(4)]
        for c in clients:
            c.tickle.side_effect = ConnectionError("x")
        self.fake_ibind.IbkrClient.side_effect = clients[1:]
        b = self._broker(clients[0])
        for _ in range(4):
            # A failed check drops the client; the next check reconnects (a
            # new client) and fails again.
            self.assertIs(b.is_healthy()[0], False)
        for c in clients:
            c.stop_tickler.assert_called_once_with(STOP_TIMEOUT)

    # --- connect ---

    def test_a_connect_that_does_not_establish_stops_the_new_clients_tickler(self):
        client = _client(established=False)
        self.fake_ibind.IbkrClient.return_value = client
        b = self._broker(None)
        with self.assertRaises(ConnectionError):
            b.connect()
        self.assertIsNone(b._client)
        client.stop_tickler.assert_called_once_with(STOP_TIMEOUT)
        client.start_tickler.assert_not_called()
        client.oauth_shutdown.assert_not_called()

    def test_a_connect_that_succeeds_keeps_the_tickler(self):
        client = _client()
        self.fake_ibind.IbkrClient.return_value = client
        b = self._broker(None)
        b.connect()
        self.assertIs(b._client, client)
        client.start_tickler.assert_called_once_with(60)
        client.stop_tickler.assert_not_called()

    def test_a_failed_accounts_prime_is_still_not_a_failed_connect(self):
        client = _client()
        client.receive_brokerage_accounts.side_effect = RuntimeError("500")
        self.fake_ibind.IbkrClient.return_value = client
        b = self._broker(None)
        b.connect()
        self.assertIs(b._client, client)
        client.stop_tickler.assert_not_called()

    def test_a_tickler_that_does_not_start_is_a_failed_connect(self):
        client = _client()
        client.start_tickler.side_effect = RuntimeError("cannot start thread")
        self.fake_ibind.IbkrClient.return_value = client
        b = self._broker(None)
        with self.assertRaises(RuntimeError):
            b.connect()
        self.assertIsNone(b._client)
        client.stop_tickler.assert_called_once_with(STOP_TIMEOUT)

    def test_an_interrupt_during_connect_stops_the_tickler_and_goes_on_up(self):
        client = _client()
        client.authentication_status.side_effect = KeyboardInterrupt
        self.fake_ibind.IbkrClient.return_value = client
        b = self._broker(None)
        with self.assertRaises(KeyboardInterrupt):
            b.connect()
        self.assertIsNone(b._client)
        client.stop_tickler.assert_called_once_with(STOP_TIMEOUT)

    def test_the_constructor_is_told_not_to_initialise_the_session(self):
        # ibind does that after starting its thread; a failure there would
        # leave the thread on a client the adapter never gets.
        client = _client()
        self.fake_ibind.IbkrClient.return_value = client
        b = self._broker(None)
        b.connect()
        config = self.fake_ibind.oauth.oauth1a.OAuth1aConfig
        config.assert_called_once_with(init_brokerage_session=False)
        self.fake_ibind.IbkrClient.assert_called_once_with(
            use_oauth=True, oauth_config=config.return_value)

    def test_the_session_is_initialised_first_as_the_constructor_did(self):
        # The same requests in the same order as with ibind's own init:
        # init, then status, then (established) the accounts prime.
        client = _client()
        self.fake_ibind.IbkrClient.return_value = client
        b = self._broker(None)
        b.connect()
        names = [c[0] for c in client.mock_calls if not c[0].startswith("_")]
        self.assertEqual(names[:3], ["initialize_brokerage_session", "authentication_status",
                                     "receive_brokerage_accounts"])
        client.initialize_brokerage_session.assert_called_once_with()

    def test_a_session_init_that_raises_stops_the_tickler(self):
        client = _client(established=False)
        client.initialize_brokerage_session.side_effect = TimeoutError("ssodh/init")
        self.fake_ibind.IbkrClient.return_value = client
        b = self._broker(None)
        with self.assertRaises(TimeoutError):
            b.connect()
        self.assertIsNone(b._client)
        client.stop_tickler.assert_called_once_with(STOP_TIMEOUT)

    def test_a_client_that_cannot_be_built_leaves_nothing_to_stop(self):
        self.fake_ibind.IbkrClient.side_effect = RuntimeError("no OAuth config")
        b = self._broker(None)
        with self.assertRaises(RuntimeError):
            b.connect()
        self.assertIsNone(b._client)

    # --- disconnect is unchanged ---

    def test_disconnect_still_stops_and_logs_out(self):
        client = _client()
        b = self._broker(client)
        b.disconnect()
        self.assertIsNone(b._client)
        client.stop_tickler.assert_called_once_with()
        client.oauth_shutdown.assert_called_once_with()


@unittest.skipUnless(importlib.util.find_spec("ibind"), "ibind is not installed")
class RealClientThreadTests(unittest.TestCase):
    """The real ibind client and its real tickler threads; only the requests
    are stubbed."""

    def setUp(self):
        from ibind.client.ibkr_client import IbkrClient
        import ibind.oauth.oauth1a as oauth1a

        self.state = {"established": True, "tickle_ok": True, "init_ok": True}
        state = self.state

        def init_session(client, *a, **k):
            if not state["init_ok"]:
                raise TimeoutError("ssodh/init timed out (stub)")
            return types.SimpleNamespace(data={})

        def live_session_token(client):
            client.live_session_token = "x"
            client.live_session_token_expires_ms = 0
            client.live_session_token_signature = "x"

        def tickle(client, log=False):
            if not state["tickle_ok"]:
                raise ConnectionError("tickle failed (stub)")
            return types.SimpleNamespace(data={})

        answer = types.SimpleNamespace
        for target, name, value in [
            (oauth1a.OAuth1aConfig, "verify_config", lambda self: None),
            (oauth1a, "validate_live_session_token", lambda **kw: True),
            (IbkrClient, "generate_live_session_token", live_session_token),
            # No signal / atexit handler per client in the test process.
            (IbkrClient, "register_shutdown_handler", lambda self: None),
            (IbkrClient, "initialize_brokerage_session", init_session),
            (IbkrClient, "authentication_status",
             lambda self: answer(data={"established": state["established"]})),
            (IbkrClient, "tickle", tickle),
            (IbkrClient, "receive_brokerage_accounts", lambda self: None),
            (IbkrClient, "portfolio_accounts", lambda self: answer(data=[{"accountId": "TEST"}])),
            (IbkrClient, "logout", lambda self: None),
            (ibkr_webapi.time, "sleep", lambda s: None),
        ]:
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        out = redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        self.before = self._ticklers()
        self.broker = ibkr_webapi.IBKRWebAPIBroker(account_id="TEST", paper=True)
        self.broker._reconnect_min_interval = 0
        self.addCleanup(self.broker.disconnect)

    @staticmethod
    def _ticklers():
        return sum(1 for t in threading.enumerate()
                   if "_worker" in getattr(getattr(t, "_target", None), "__name__", ""))

    def running(self, expect):
        """Tickler threads alive beyond those that were there before the test.
        A stopped thread needs a moment to end: wait for `expect`, at most 2 s."""
        deadline = time.monotonic() + 2.0
        while self._ticklers() - self.before != expect and time.monotonic() < deadline:
            time.sleep(0.01)
        return self._ticklers() - self.before

    def test_one_tickler_after_connect(self):
        self.broker.connect()
        self.assertEqual(self.running(1), 1)

    def test_failed_health_checks_and_reconnects_leave_one_tickler(self):
        self.broker.connect()
        for _ in range(5):
            self.state["tickle_ok"] = False
            self.assertIs(self.broker.is_healthy()[0], False)   # drops the client
            self.state["tickle_ok"] = True
            self.assertIs(self.broker.is_healthy()[0], True)    # a new client
        self.assertEqual(self.running(1), 1)

    def test_connects_that_do_not_establish_leave_no_tickler(self):
        self.state["established"] = False
        for _ in range(10):
            ok, why = self.broker.is_healthy()
            self.assertIs(ok, False)
            self.assertIn("not established", why)
        self.assertEqual(self.running(0), 0)
        # And the adapter still connects once the session can be established.
        self.state["established"] = True
        self.assertIs(self.broker.is_healthy()[0], True)
        self.assertEqual(self.running(1), 1)

    def test_a_session_init_that_raises_leaves_no_tickler(self):
        # Inside ibind's constructor this came after the thread was started.
        self.state["established"] = False
        self.state["init_ok"] = False
        for _ in range(10):
            ok, why = self.broker.is_healthy()
            self.assertIs(ok, False)
            self.assertIn("ssodh/init timed out", why)
        self.assertEqual(self.running(0), 0)
        self.state["init_ok"] = True
        self.state["established"] = True
        self.assertIs(self.broker.is_healthy()[0], True)
        self.assertEqual(self.running(1), 1)

    def test_disconnect_leaves_none(self):
        self.broker.connect()
        self.broker.disconnect()
        self.assertEqual(self.running(0), 0)


if __name__ == "__main__":
    unittest.main()
