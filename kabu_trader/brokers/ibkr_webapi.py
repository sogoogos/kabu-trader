"""Interactive Brokers broker adapter via the Client Portal Web API (OAuth 1.0a).

Drop-in replacement for `IBKRBroker` (ibkr.py) that talks directly to
`api.ibkr.com` using first-party OAuth 1.0a tokens — **no IB Gateway / TWS and
no interactive login / 2FA**. Built on the `ibind` client.

Why this exists: from 2026-07-01 IBKR Japan made passkey 2FA mandatory, which a
headless IB Gateway cannot satisfy. OAuth token auth sidesteps interactive login
entirely. See docs/IBKR_OAUTH_SETUP.md.

Credentials come from environment variables read by ibind (set from
`~/ibkr-oauth/oauth.env` on the server, 600-perm, never committed):
    IBIND_USE_OAUTH=True
    IBIND_OAUTH1A_CONSUMER_KEY, IBIND_OAUTH1A_ACCESS_TOKEN,
    IBIND_OAUTH1A_ACCESS_TOKEN_SECRET, IBIND_OAUTH1A_DH_PRIME,
    IBIND_OAUTH1A_SIGNATURE_KEY_FP, IBIND_OAUTH1A_ENCRYPTION_KEY_FP

Interface parity with IBKRBroker:
    connect / disconnect / is_healthy / place_order / cancel_order /
    get_positions / get_orders / get_quote / get_account_summary

Safety design mirrors ibkr.py: methods raise on error (no silent fallback);
`is_healthy` never raises. The OAuth account is fixed by the username the token
was registered under — pass `account_id` (or let it auto-resolve) and verify it
points at the intended live/paper account before trusting orders.

NOTE: field-name parsing below is written defensively (tries several key names)
because the Web API's exact JSON keys must be confirmed on the first live/paper
run once OAuth activation completes. Marked with `# VERIFY` where relevant.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from contextlib import contextmanager
from typing import Optional

from . import OrderOutcomeUnknown

# IBKR live market-data field codes for the snapshot endpoint.
_FLD_LAST = "31"
_FLD_BID = "84"
_FLD_ASK = "86"
_FLD_CLOSE = "7296"  # prior close  # VERIFY

_TERMINAL_STATUSES = {"Filled", "Cancelled", "ApiCancelled", "Inactive", "Rejected"}

# /iserver/account/trades answers the first call of a session with an empty
# list: on the live account, 2026-12-18, a session opened afresh got no row
# and, two seconds later, the day's fill. So the first answer of a session,
# if empty, is asked for once more.
#
# IBKR allows this endpoint one request per 5 s; a client that goes faster
# gets HTTP 429 and its address may be shut out of every endpoint for
# minutes, the order endpoints included. get_executions therefore never
# sends two requests closer together than this, whoever asks: within the
# gap the rows of the last answer are given again.
_EXECUTIONS_MIN_GAP_S = 5.5
# The side of an execution row is one letter ("S" was seen); the longer
# spellings are what other IBKR interfaces use.
_EXECUTION_SIDES = {"B": "BUY", "BOT": "BUY", "BUY": "BUY",
                    "S": "SELL", "SLD": "SELL", "SELL": "SELL"}
# How long to wait for a dropped client's keep-alive thread to end. The stop
# request itself is immediate; the thread ends at once unless it is in the
# middle of a request, and then as soon as that request returns.
_TICKLER_STOP_TIMEOUT_S = 2.0


def _error_in_body(text: str) -> bool:
    """True if an ibind HTTP error message ends in a JSON body with an
    "error" entry (ibind appends the response text after the last " :: ")."""
    try:
        body = json.loads(text.rsplit(" :: ", 1)[-1])
    except ValueError:
        return False
    return isinstance(body, dict) and "error" in body


def _names_known_order_id(text: str) -> bool:
    """True for the broker's answer to an order whose client order id it
    already has ("Order couldn't be submitted: Local order ID=..."; ibind
    turns one wording of it into "Orders are already registered")."""
    return "Local order ID" in text or "already registered" in text


def _order_refused(exc: BaseException) -> bool:
    """True when an error from the order request is the broker saying that
    it did not take the order. Anything else leaves the outcome open: the
    request may have arrived and only the answer is missing or unreadable.

    This is only sound because place_order sends each request once (see
    _sent_once): with ibind's own re-sending, the error that comes out is
    the answer to the last attempt and says nothing about the first.

    A refusal is: an HTTP 4xx, an HTTP 500 whose body carries an error, an
    error in the body of a 200 reply, or a confirmation prompt that was
    answered "no". Never a refusal: any error naming the client order id as
    already known ("Local order ID", "already registered"), because then an
    order with that id exists.
    """
    text = str(exc)
    if _names_known_order_id(text):
        return False
    name = type(exc).__name__
    if name == "ExternalBrokerError":
        code = getattr(exc, "status_code", None)
        if code is None:
            return "While handling questions an error was returned" in text
        if 400 <= code < 500:
            return True
        return code == 500 and _error_in_body(text)
    return name == "RuntimeError" and "was not given a positive reply" in text


def _cancel_taken(data, order_id) -> bool:
    """True if the body of the reply to a cancel request says that the
    broker took the request for this order.

    The acknowledgement is {"msg": "Request was submitted", "order_id":
    ...}: that message, and the id of the order if one is given. (The
    reference describes `msg` as the confirmation that the request was
    submitted and `order_id` as a number.) A body that gives no message
    counts by the order's own id alone.

    Anything else is not an acknowledgement: a body with an `error`, an
    empty body, a list, any other message ("Request was not submitted",
    "Order cannot be cancelled") whatever id comes with it, and the right
    message for another order's id.
    """
    if not isinstance(data, dict) or data.get("error"):
        return False
    answered = data.get("order_id")
    if answered in (None, ""):
        answered = data.get("orderId")
    named = answered not in (None, "")
    if named and str(answered).strip() != str(order_id).strip():
        return False
    msg = str(data.get("msg") or "").strip().rstrip(".").strip().lower()
    if msg:
        return msg == "request was submitted"
    return named


def _reply_summary(data) -> str:
    """What a reply body says, for a log line or an error: the names of its
    fields and what `msg` and `error` hold, cut short. Not the other
    values: one of them is the account. Of a body that is not an object
    only its kind and size, for the same reason."""
    if not isinstance(data, dict):
        size = len(data) if isinstance(data, (list, tuple, str, bytes)) else None
        return f"a {type(data).__name__}" + ("" if size is None else f" of length {size}")
    said = f"fields {sorted(str(k) for k in data)}"
    for key in ("msg", "error"):
        if data.get(key) not in (None, ""):
            said += f", {key} {str(data[key])[:200]!r}"
    return said


@contextmanager
def _sent_once(client):
    """ibind re-sends a request that timed out or lost its connection, up to
    three more times, the order POST and the confirming replies included.
    While an order is being placed that is switched off: a timeout must come
    out as a timeout, not as the broker's answer to a second copy of the
    request ("already exists", an HTTP 500), which would read as a refusal
    while the first copy went through. `_max_retries` is ibind's private
    attribute (0.2.3, pinned in requirements.lock); a client without it is
    left alone."""
    saved = getattr(client, "_max_retries", None)
    switch = isinstance(saved, int) and not isinstance(saved, bool)
    if switch:
        client._max_retries = 0
    try:
        yield
    finally:
        if switch:
            client._max_retries = saved


_UNSET = object()
# How much of one prompt text goes into its log line.
_PROMPT_TEXT_MAX = 600
# What an IBKR account id looks like, to keep any of them out of a log line.
_ACCOUNT_LIKE = re.compile(r"\b[A-Z]{1,2}\d{6,9}\b")


def _without_accounts(text: str, account_id=None) -> str:
    """The text with the adapter's own account id, however it is written,
    and anything else of the shape of an account id replaced."""
    if account_id:
        text = re.sub(re.escape(str(account_id)), "<account>", text, flags=re.IGNORECASE)
    return _ACCOUNT_LIKE.sub("<account>", text)


def _prompt_in(data) -> Optional[dict]:
    """The confirmation prompt in the body of a reply to an order request
    or to a confirming reply; None if it carries none. A prompt is what
    ibind takes for one: a list whose first row has `message`. Kept of it:
    the broker's ids for the message (`messageIds`), the texts, and the
    names of the row's fields; of each no more than a few, and of the
    ids and names no more than their first 40 characters."""
    if not isinstance(data, list) or not data:
        return None
    first = data[0]
    if not isinstance(first, dict) or "message" not in first:
        return None
    texts = first.get("message")
    if not isinstance(texts, list):
        texts = [] if texts in (None, "") else [texts]
    ids = first.get("messageIds")
    if not isinstance(ids, list):
        ids = [] if ids in (None, "") else [ids]
    return {
        "ids": [str(i)[:40] for i in ids[:10]],
        "texts": [str(t) for t in texts[:5]],
        "fields": sorted(str(k)[:40] for k in first)[:20],
        "answer": None,
    }


def _prompt_line(what: str, prompt: dict, account_id=None) -> str:
    """The log line for one confirmation prompt: the order it came for, the
    broker's ids for the message, the field names of the row, the answer,
    and the texts, each on one line and cut at _PROMPT_TEXT_MAX characters.

    The answer is the one the confirming reply was sent with; "(the reply
    raised ...)" when that request did not come back, so that an answer
    the broker took can be told from one whose fate is not known. Account
    ids are taken out of the whole line (_without_accounts). Amounts are
    not: the text is the broker's own and may name the value of the order
    or a limit of the account."""
    answer = prompt.get("answer")
    if answer is None:
        answered = "not answered"
    else:
        answered = ("answered yes" if answer is True else "answered no" if answer is False
                    else "answered, but not with a yes or no that could be read")
        if prompt.get("raised"):
            answered += f" (the reply raised {prompt['raised']})"
    texts = []
    for text in prompt.get("texts") or []:
        # Before the cut, which could leave a part of an id standing.
        text = _without_accounts(" ".join(str(text).split()), account_id)
        if len(text) > _PROMPT_TEXT_MAX:
            text = (f"{text[:_PROMPT_TEXT_MAX]}"
                    f" (+{len(text) - _PROMPT_TEXT_MAX} characters)")
        texts.append(repr(text))
    return _without_accounts(
        f"IBKR order prompt for {what}: ids {prompt.get('ids') or []}, "
        f"fields {prompt.get('fields') or []}, {answered}; "
        f"it asked: {' | '.join(texts) if texts else 'nothing'}", account_id)


@contextmanager
def _prompts_logged(client, what: str, account_id=None):
    """Logs every confirmation prompt the broker puts while the block
    places an order, with the answer that went back (issue #54: the
    prompts this account gets are not known, and a list of the ones to
    confirm can only be made from what was seen).

    It watches and changes nothing. ibind sends the order and each
    confirming reply through the client's `post`; for the length of the
    block that is a wrapper that passes every call on as it came, hands
    back what came back, raises what was raised, and only looks at the
    path and the body on the way. Whatever goes wrong in the looking or
    the logging is dropped. The lines are printed when the block ends,
    whether the order was placed or not: nothing is written in the middle
    of an order. A client without a `post` of that kind is left alone."""
    prompts: list = []
    try:
        own, real = vars(client), client.post
    except Exception:
        own, real = None, None
    if own is None:
        yield
        return
    had = own.get("post", _UNSET)

    def post(*args, **kwargs):
        path, answered = "", None
        try:
            path = str(args[0] if args else kwargs.get("path") or "")
            if "/reply/" in path and prompts:
                # The answer to the prompt before it (ibind takes them one
                # at a time): noted before it is sent, so that a reply
                # that is lost still shows what was answered.
                answered = prompts[-1]
                params = args[1] if len(args) > 1 else kwargs.get("params")
                answer = params.get("confirmed") if isinstance(params, dict) else None
                answered["answer"] = (answer if answer is True or answer is False
                                      else "not readable")
        except Exception:
            pass
        try:
            result = real(*args, **kwargs)
        except BaseException as e:
            # The error goes on as it is; the line says that the answer
            # may not have arrived, or not have left.
            if answered is not None:
                answered["raised"] = type(e).__name__
            raise
        try:
            if path.endswith("/orders") or "/reply/" in path:
                prompt = _prompt_in(result.data if hasattr(result, "data") else result)
                if prompt is not None:
                    prompts.append(prompt)
        except Exception:
            pass
        return result

    # Set and taken away in the instance's own namespace: a later call
    # finds the class's `post` again, exactly as before.
    own["post"] = post
    try:
        yield
    finally:
        if had is _UNSET:
            own.pop("post", None)
        else:
            own["post"] = had
        for prompt in prompts:
            # Each line for itself: one that cannot be written does not
            # take the others with it.
            try:
                line = _prompt_line(what, prompt, account_id)
                try:
                    print(line, flush=True)
                except UnicodeError:
                    print(line.encode("ascii", "backslashreplace").decode("ascii"),
                          flush=True)
            except Exception:
                pass


def _number(value) -> float:
    """A number the broker gave as a number or as text ("1,234.5"); 0.0
    for anything that cannot be read."""
    try:
        number = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _parse_fill(sd: dict) -> tuple[int, float]:
    """(filled shares, average fill price) from an order_status reply.

    /iserver/account/order/status/{id} reports the filled quantity as
    `cum_fill` (snake_case, a string like "100.0"). The camelCase spellings
    belong to other endpoints (/iserver/account/orders) and are kept only as
    fallbacks — reading just those left every live BUY at filled=0.
    """
    sd = sd or {}
    filled = int(float(sd.get("cum_fill") or sd.get("filled_quantity")
                       or sd.get("cumFill") or sd.get("filledQuantity") or 0) or 0)
    avg_price = float(sd.get("average_price") or sd.get("avgPrice")
                      or sd.get("avg_price") or 0) or 0.0
    return filled, avg_price


class IBKRWebAPIBroker:
    """Web API (OAuth) broker adapter, interface-compatible with IBKRBroker."""

    def __init__(
        self,
        account_id: Optional[str] = None,
        paper: bool = True,
        readonly: bool = False,
        timeout: int = 30,
        # Accepted for drop-in compatibility with IBKRBroker; unused here since
        # OAuth talks directly to api.ibkr.com (no host/port/client_id).
        host: Optional[str] = None,
        port: Optional[int] = None,
        client_id: Optional[int] = None,
    ):
        # Defer ib import so kabu_trader keeps loading even if ibind isn't
        # installed (only required when this broker is actually enabled).
        try:
            from ibind import IbkrClient  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "ibind is required for IBKRWebAPIBroker. Install with: "
                "pip install ibind pycryptodome"
            ) from e

        self.account_id = account_id
        self.paper = paper
        self.readonly = readonly
        self.timeout = timeout
        self._client = None
        self._lock = threading.RLock()
        self._conid_cache: dict[str, int] = {}
        # get_executions: (time asked, days, rows or None) of the last
        # request, and the client whose session has answered one.
        self._executions_last: Optional[tuple] = None
        self._executions_primed = None
        self._last_connect_attempt = 0.0
        self._reconnect_min_interval = 30.0

    # --- connection ---

    def connect(self) -> None:
        with self._lock:
            if self._client is not None:
                return
            from ibind import IbkrClient
            from ibind.oauth.oauth1a import OAuth1aConfig
            # ibind would initialise the brokerage session inside the
            # constructor, after it has started the keep-alive thread: a
            # failure there raised out of the constructor and left that
            # thread running on a client nobody holds. The same request is
            # made as the first thing below instead, where the thread can
            # be stopped. The requests and their order are what they were.
            client = IbkrClient(
                use_oauth=True,
                oauth_config=OAuth1aConfig(init_brokerage_session=False))
            try:
                client.initialize_brokerage_session()
                # LST is fetched on construction, but the brokerage (iserver)
                # session is NOT established immediately: the first
                # initialize_brokerage_session() returns established=False and
                # /iserver/accounts is empty; it flips to established=True within a
                # few seconds. Trading endpoints (orders/whatif) reject the account
                # ("accountId is not valid") until then, so retry until established.
                self._ensure_brokerage_session(client)
                # Prime /iserver/accounts — required before market-data snapshots and
                # order endpoints, which otherwise 500 with 'Please query /accounts
                # first'.
                try:
                    client.receive_brokerage_accounts()
                except Exception:
                    pass
                client.start_tickler(60)
            except BaseException:
                # The client is not kept, so its keep-alive thread must not
                # be either (ibind starts it while the client is built).
                self._stop_tickler(client)
                raise
            self._client = client
            # /portfolio/accounts must be called before any other /portfolio
            # endpoint (positions, summary) — IBKR documents this. It used to
            # run only when account_id was not configured.
            if self.account_id is None:
                self.account_id = self._resolve_account_id(client)
            else:
                try:
                    client.portfolio_accounts()
                except Exception as e:
                    print(f"IBKR /portfolio/accounts prime failed: {e}")

    @staticmethod
    def _stop_tickler(client) -> None:
        """Stop the keep-alive thread of a client that is being dropped.

        ibind starts that thread when an OAuth client is constructed, and it
        calls /tickle once a minute until it is told to stop. A client that
        was only dropped (a failed health check, a connect that did not get
        an established session) kept tickling its old session for as long as
        the process lived: one more thread with every reconnect attempt, and
        the adapter retries every 30 s.

        Only the thread is stopped. No logout: the next client uses the same
        OAuth consumer, and whether logging the old one out can end the new
        one's session has not been checked. Never raises.
        """
        if client is None:
            return
        try:
            client.stop_tickler(_TICKLER_STOP_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001
            print(f"IBKR Web API: could not stop the keep-alive thread of a "
                  f"dropped client ({type(e).__name__}: {e})")

    def disconnect(self) -> None:
        with self._lock:
            if self._client is not None:
                try:
                    self._client.stop_tickler()
                except Exception:
                    pass
                try:
                    self._client.oauth_shutdown()
                except Exception:
                    pass
                self._client = None

    def _ensure(self):
        """Return a live client, (re)connecting if needed, throttled."""
        with self._lock:
            if self._client is not None:
                return self._client
            now = time.time()
            if now - self._last_connect_attempt < self._reconnect_min_interval:
                raise ConnectionError(
                    f"IBKR Web API not connected; last attempt "
                    f"{now - self._last_connect_attempt:.0f}s ago "
                    f"(waiting {self._reconnect_min_interval:.0f}s)"
                )
            self._last_connect_attempt = now
            self.connect()
            return self._client

    def _ensure_brokerage_session(self, client=None) -> None:
        """Ensure the iserver brokerage session is established, re-initing it.

        The tickler keeps the SSO/web session alive (authentication_status
        connected=True) but the brokerage (iserver) session still
        de-establishes over time — IBKR drops it after idle periods and
        overnight maintenance. When that happens authentication_status returns
        established=False and every trading endpoint (orders, whatif, marketdata
        snapshot) rejects the account with "accountId is not valid: <acct>",
        even though the client is otherwise connected. `_ensure()` never heals
        this because the client object is still non-None. Re-initialize until
        established. Cheap when already established (a single status call).
        """
        client = client or self._client
        if client is None:
            return
        with self._lock:
            for _ in range(10):
                try:
                    if bool(client.authentication_status().data.get("established")):
                        return
                except Exception:
                    pass
                client.initialize_brokerage_session()
                # A new brokerage session: its first executions answer may
                # be empty again (get_executions).
                self._executions_primed = None
                time.sleep(2)
            raise ConnectionError(
                "IBKR brokerage session not established (established=False "
                "after re-init retries)"
            )

    @staticmethod
    def _resolve_account_id(client) -> str:
        """Pick the account id the OAuth token controls."""
        res = client.portfolio_accounts()
        data = res.data if hasattr(res, "data") else res
        if not data:
            raise RuntimeError("No accounts returned for this OAuth token")
        acct = data[0]
        return acct.get("accountId") or acct.get("id") or acct["accountId"]

    def is_healthy(self) -> tuple[bool, str]:
        """Lightweight liveness check for the monitor watchdog. Never raises."""
        try:
            client = self._ensure()
            with self._lock:
                client.tickle()
            # tickle only proves the SSO/web session is alive; the iserver
            # brokerage session can be de-established (established=False) while
            # tickle still succeeds, which silently blocks all orders. Heal it
            # here so the watchdog cycle keeps the order path usable.
            self._ensure_brokerage_session(client)
            return True, "ok"
        except Exception as e:
            # Drop the (possibly dead) client so the next call reconnects,
            # and stop its keep-alive thread: dropping alone left it running.
            with self._lock:
                dropped, self._client = self._client, None
            self._stop_tickler(dropped)
            return False, f"{type(e).__name__}: {e}"

    # --- contract resolution ---

    def _resolve_conid(self, ticker: str) -> int:
        """Translate our ticker convention to an IBKR conid, cached.

        Uses the /trsrv/stocks reference DB (ibind.stock_conid_by_symbol). That
        endpoint returns one instrument per exchange, so a bare numeric symbol
        like "2371" matches TSE (Japan), TWSE (Taiwan) and SEHK (Hong Kong) —
        we must filter by exchange. IBKR's default filter is {isUS: True}, which
        drops all JP listings, so default_filtering must be disabled.

        - "2371.T" -> exchange TSEJ  (Japanese TSE listing)  -> conid 44060588
        - "AAPL"   -> isUS True      (US listing)

        The reference DB has gaps (e.g. 7740.T returns no conid under the TSEJ
        filter, or /trsrv/stocks errors), so for a ticker we already HOLD we
        fall back to the account's positions — the broker knows the conid of
        anything in the portfolio.
        """
        if ticker in self._conid_cache:
            return self._conid_cache[ticker]

        conid = None
        try:
            conid = self._conid_from_reference(ticker)
        except Exception:
            conid = None
        if not conid:
            conid = self._conid_from_positions(ticker)
        if not conid:
            raise ValueError(f"No conid found for {ticker}")
        conid = int(conid)
        self._conid_cache[ticker] = conid
        return conid

    def _conid_from_reference(self, ticker: str):
        """Resolve conid via the /trsrv/stocks reference DB. Returns None if the
        symbol isn't found under the exchange filter."""
        from ibind import StockQuery
        client = self._ensure()
        if ticker.endswith(".T"):
            symbol = ticker[:-2]
            conditions = {"exchange": "TSEJ"}
        else:
            symbol = ticker
            conditions = {"isUS": True}

        query = StockQuery(symbol, contract_conditions=conditions)
        with self._lock:
            res = client.stock_conid_by_symbol(query, default_filtering=False)
        data = res.data if hasattr(res, "data") else res
        # stock_conid_by_symbol returns {symbol: conid} or {symbol: [conids]}.
        conid = data.get(symbol) if isinstance(data, dict) else data
        if isinstance(conid, (list, tuple)):
            conid = conid[0] if conid else None
        return conid

    def _conid_from_positions(self, ticker: str):
        """Resolve conid from the account's current positions — reliable for
        held tickers the reference DB misses. Returns None if not held."""
        try:
            client = self._ensure()
            with self._lock:
                res = client.positions(account_id=self.account_id)
            data = res.data if hasattr(res, "data") else res
            for p in (data or []):
                if self._ticker_from_position(p) == ticker:
                    cid = p.get("conid") or p.get("conidex")
                    if cid:
                        return int(str(cid).split("@")[0])
        except Exception:
            return None
        return None

    @staticmethod
    def _ticker_from_position(pos: dict) -> str:
        """Map a Web API position/order row back to our ticker convention.

        A position row gives its currency under `currency`. A row of the
        order list does not: it has `cashCcy` (seen on the live account,
        2026-12-21). Read without it, every order row came back as a bare
        "7203" and matched nothing the ledger keys by "7203.T".
        """
        raw = (pos.get("ticker") or pos.get("contractDesc") or pos.get("symbol")
               or pos.get("description") or "")  # description: /portfolio2 rows  # VERIFY
        raw = str(raw)
        symbol = raw.split()[0] if raw else ""
        currency = pos.get("currency") or pos.get("baseCurrency") or pos.get("cashCcy")
        if currency == "JPY":
            return f"{symbol}.T"
        return symbol

    # --- orders ---

    def _answers(self):
        """Auto-confirm every order confirmation prompt (TWS-API parity).

        ibind's find_answer matches a prompt by testing whether each answer key
        is a substring of the question, so an empty-string key matches every
        prompt and answers it True. A QuestionType-only dict misses prompts that
        aren't enum members (e.g. the "Market Order Confirmation" warning), which
        then raise "No answer found" and reject the order.

        Which prompts this account gets is not known yet (issue #54), so
        each one is logged with its answer: see _prompts_logged.
        """
        return {"": True}

    def _refuse_if_readonly(self, what: str) -> None:
        """Raise before anything is sent when the adapter is read-only.

        OAuth has no read-only session, so `readonly` is enforced here: the
        flag used to be stored and never read, and a "read-only" adapter
        placed real orders (issue #40).
        """
        if self.readonly:
            raise PermissionError(
                f"broker.readonly is true: {what} not sent to IBKR"
            )

    def place_order(
        self, ticker: str, side: str, shares: int,
        order_type: str = "MKT", limit_price: Optional[float] = None,
        outside_rth: bool = False, coid: Optional[str] = None,
    ) -> dict:
        """Place a buy/sell order. Returns broker fill info (same shape as
        IBKRBroker.place_order, plus the client order id it was sent under):
            {order_id, perm_id, status, ticker, side, shares,
             filled_shares, avg_fill_price, coid}

        Raises OrderOutcomeUnknown when the request was made and the error
        is not the broker's refusal (see _order_refused): the order may be
        there. `coid` re-uses a client order id, for sending again an order
        whose first copy may exist: the broker refuses a second order under
        an id it has registered (OrderOutcomeUnknown with `exists`).

        Seen on the live account, 2026-12-22, for an order held outside
        trading hours: the second order is refused from the session that
        placed the first and from one started later, and it is refused
        still after the first order was cancelled. So `exists` says the id
        is taken, which means the first order reached the broker; it does
        not say that order is working. Each refusal also leaves a row of
        its own in the session's order list (status Inactive, the same
        client order id, an order id that reads "not found"): see
        get_orders.
        """
        self._refuse_if_readonly(f"{side} {shares} {ticker}")
        from ibind import OrderRequest
        client = self._ensure()
        # The brokerage session may have de-established since connect(); re-init
        # it now or the order is rejected with "accountId is not valid".
        self._ensure_brokerage_session(client)

        action = side.upper().replace("STRONG_", "")  # STRONG_BUY -> BUY
        if action not in ("BUY", "SELL"):
            raise ValueError(f"Invalid side: {side}")
        ot = order_type.upper()
        if ot not in ("MKT", "LMT"):
            raise ValueError(f"Unsupported order_type: {order_type}")
        if ot == "LMT" and limit_price is None:
            raise ValueError("LMT order requires limit_price")

        conid = self._resolve_conid(ticker)
        # coid: client order id, unique per order unless the caller re-sends one.
        coid = coid or f"kt-{conid}-{int(time.time())}"
        order = OrderRequest(
            conid=conid,
            side=action,
            quantity=int(shares),
            order_type=ot,
            acct_id=self.account_id,
            price=limit_price if ot == "LMT" else None,
            tif="DAY",
            outside_rth=outside_rth,
            coid=coid,
        )

        with self._lock:
            # From here on the request may reach the broker. An error that
            # does not say whether it did must not look like "not sent": the
            # ledger would send the order again on its next check.
            try:
                with _sent_once(client), _prompts_logged(
                        client, f"{action} {int(shares)} {ticker} ({coid})",
                        self.account_id):
                    res = client.place_order(order, self._answers(), account_id=self.account_id)
            except Exception as e:
                if _order_refused(e):
                    raise
                raise OrderOutcomeUnknown(
                    f"{type(e).__name__}: {e}", coid=coid,
                    exists=_names_known_order_id(str(e))) from e
            # The broker answered without an error. Nothing below may turn
            # that into "not sent" either.
            try:
                data = res.data if hasattr(res, "data") else res
                first = data[0] if isinstance(data, (list, tuple)) and data else data
                order_id = str(
                    (first or {}).get("order_id")
                    or (first or {}).get("orderId")
                    or (first or {}).get("id")
                    or ""
                )
                status = (first or {}).get("order_status") or (first or {}).get("status") or ""
            except Exception as e:
                raise OrderOutcomeUnknown(
                    f"the broker's reply to the order could not be read "
                    f"({type(e).__name__}: {e})", coid=coid) from e

            # Poll for a terminal status (~10s), like the TWS-API adapter.
            # Always query order_status at least once: the place_order reply
            # carries no fill fields, so breaking on a terminal status there
            # would report 0 filled at price 0. A status reply that cannot be
            # read or parsed is skipped like one that did not arrive: the
            # order is returned as accepted and the ledger follows it.
            filled = 0
            avg_price = 0.0
            polled = False
            for _ in range(20):  # 20 x 0.5s = 10s
                if polled and status in _TERMINAL_STATUSES:
                    break
                time.sleep(0.5)
                try:
                    st = client.order_status(order_id)
                    sd = st.data if hasattr(st, "data") else st
                    seen = sd.get("order_status") or sd.get("status") or status
                    got = _parse_fill(sd)
                except Exception:
                    continue
                polled = True
                status = seen
                filled, avg_price = got

        # A Filled order is fully filled by definition; if the reply still
        # lacks a parseable quantity, trust the status rather than reporting
        # 0 (which made the ledger record signal-time prices for every BUY).
        if status == "Filled" and filled == 0:
            filled = int(shares)

        return {
            "order_id": order_id,
            "perm_id": (first or {}).get("perm_id") or (first or {}).get("permId"),
            "status": status,
            "ticker": ticker,
            "side": action,
            "shares": int(shares),
            "filled_shares": filled,
            "avg_fill_price": avg_price,
            # The id the order's executions carry (get_executions).
            "coid": coid,
        }

    def get_order_status(self, order_id) -> dict:
        """Current state of one order, for following a working order after
        place_order's ~10 s poll gave up. Returns
            {order_id, status, filled_shares, avg_fill_price}
        with cumulative fills. Same endpoint and parsing as place_order's
        poll. status is "" when the reply carries none; raises on transport
        errors.

        It answers for the orders the brokerage session knows. Seen
        2026-12-18: asked from a session opened later for an order that had
        filled, the broker answered HTTP 503 "Order <id> is not found"
        (ibind raises ExternalBrokerError). The fill of such an order is in
        the executions (get_executions). # VERIFY: an order that is still
        working when the session is started again; an expired DAY order.
        """
        client = self._ensure()
        # Order endpoints reject a de-established brokerage session.
        self._ensure_brokerage_session(client)
        with self._lock:
            st = client.order_status(str(order_id))
        sd = (st.data if hasattr(st, "data") else st) or {}
        if not isinstance(sd, dict):
            sd = {}
        filled, avg_price = _parse_fill(sd)
        return {
            "order_id": str(order_id),
            "status": sd.get("order_status") or sd.get("status") or "",
            "filled_shares": filled,
            "avg_fill_price": avg_price,
        }

    def cancel_order(self, order_id) -> bool:
        """Ask for the cancel of one order. True when the broker took the
        request; raises when it did not, with what it answered.

        True does not say that the order is cancelled: the reply only
        acknowledges the request, and the caller has to follow the order
        until it ends.

        The reply is read (_cancel_taken). ibind raises for an HTTP error
        only, and IBKR is documented to answer a refused order request with
        HTTP 200 and the error in the body; any body that was not empty
        used to count as success here, an error body included. Seen on the
        live account, 2026-12-22: the reply to a cancel that was then seen
        to cancel the order carried no `error` and either a message with
        "submitted" in it or the order's id (which of the two was not
        written down), and the cancel of an id that is no order is
        answered HTTP 400 "OrderID ... doesn't exist" (ibind raises). An
        accepted cancel whose reply is worded in a way _cancel_taken does
        not know is therefore possible: it would raise here, and the
        ledger would alert and find the order ended on its next check.
        Either way what the broker answered is said (_reply_summary: the
        names of the fields and the message, not the account).
        """
        self._refuse_if_readonly(f"cancel of order {order_id}")
        # The endpoint reads the id -1 as "every open order of the account".
        if str(order_id).strip() in ("", "-1"):
            raise ValueError(f"not an order id to cancel: {order_id!r}")
        client = self._ensure()
        # Order endpoints reject a de-established brokerage session.
        self._ensure_brokerage_session(client)
        with self._lock:
            res = client.cancel_order(str(order_id), account_id=self.account_id)
        data = res.data if hasattr(res, "data") else res
        said = _reply_summary(data)
        if not _cancel_taken(data, order_id):
            raise RuntimeError(
                f"the broker did not take the cancel of order {order_id}; it "
                f"answered {said}")
        # In the log for every cancel (they are rare): the exact wording of
        # the acknowledgement has not been written down yet.
        print(f"IBKR cancel of order {order_id}: taken; the broker answered {said}")
        return True

    # --- state queries ---

    def _position_rows(self, client, fresh: bool) -> list:
        """Raw position rows. fresh=False reads /portfolio/{acct}/positions/0,
        which IBKR documents as cached; fresh=True invalidates that cache and
        reads the uncached /portfolio2/{acct}/positions instead."""
        with self._lock:
            if not fresh:
                res = client.positions(account_id=self.account_id)
            else:
                invalidate = getattr(client, "invalidate_backend_portfolio_cache", None)
                if invalidate is not None:
                    try:
                        invalidate(account_id=self.account_id)
                    except Exception:
                        pass  # best effort; /portfolio2 is uncached anyway
                positions2 = getattr(client, "positions2", None)  # ibind >= 0.1.x
                if positions2 is not None:
                    res = positions2(account_id=self.account_id)
                else:
                    res = client.get(f"portfolio2/{self.account_id}/positions")
        data = res.data if hasattr(res, "data") else res
        if isinstance(data, dict):  # VERIFY: expected a bare list
            data = data.get("positions") or data.get("data") or []
        return [p for p in (data or []) if isinstance(p, dict)]

    @staticmethod
    def _row_qty(p: dict) -> float:
        for key in ("position", "quantity", "qty"):  # VERIFY: /portfolio2 key
            val = p.get(key)
            if val in (None, ""):
                continue
            try:
                return float(val)
            except (TypeError, ValueError):
                continue
        return 0.0

    @staticmethod
    def _row_conid(p: dict) -> Optional[int]:
        cid = p.get("conid") or p.get("conidex")
        if cid in (None, ""):
            return None
        try:
            return int(str(cid).split("@")[0])
        except ValueError:
            return None

    def _row_ticker(self, p: dict) -> str:
        """Our ticker for a position or order row: by conid when we resolved
        that conid ourselves (exact), else from the row's symbol text."""
        cid = self._row_conid(p)
        if cid is not None:
            for ticker, known in self._conid_cache.items():
                if known == cid:
                    return ticker
        return self._ticker_from_position(p)

    def get_positions(self, fresh: bool = False) -> list[dict]:
        client = self._ensure()
        out = []
        for p in self._position_rows(client, fresh):
            qty = self._row_qty(p)
            if qty == 0:
                continue
            out.append({
                "ticker": self._row_ticker(p),
                "shares": int(qty),
                "avg_cost": float(p.get("avgCost") or p.get("avg_cost") or 0),
                "conid": self._row_conid(p),
            })
        return out

    def get_position_shares(self, ticker: str, fresh: bool = True) -> int:
        """Shares of `ticker` held now (uncached read by default).

        Matches rows on the ticker's conid, so it does not depend on how a
        row spells the symbol; falls back to the symbol text when the conid
        cannot be resolved. 0 when not held. Raises if the broker can't be read.
        """
        try:
            conid = self._resolve_conid(ticker)
        except Exception:
            conid = None
        client = self._ensure()
        total = 0.0
        for p in self._position_rows(client, fresh):
            row_conid = self._row_conid(p)
            if conid is not None and row_conid is not None:
                match = row_conid == conid
            else:
                match = self._ticker_from_position(p) == ticker
            if match:
                total += self._row_qty(p)
        return int(total)

    def get_orders(self) -> list[dict]:
        """The broker's order list, each row as
            {order_id, coid, ticker, side, shares, status, filled,
             remaining, avg_fill_price}

        `coid` is the client order id the order was sent under (`order_ref`
        on the row; seen 2026-12-21). It does not single out one row: a
        request the broker refused because the id was taken leaves a row
        with that id too, status Inactive, under an order id of its own that
        answers "not found" to a status read and "doesn't exist" to a
        cancel (seen 2026-12-22). Such a row is not an order.

        `ticker` is ours by the contract id where this adapter resolved
        that id itself, else from the row's symbol and `cashCcy`.
        """
        client = self._ensure()

        def _fetch():
            with self._lock:
                res = client.live_orders(account_id=self.account_id)
            data = res.data if hasattr(res, "data") else res
            # live_orders returns {"orders": [...]} or a bare list.
            return data.get("orders") if isinstance(data, dict) else data

        orders = _fetch()
        if not orders:
            # /iserver/account/orders answers the first call of a session with
            # an empty list while it starts the subscription; the real list
            # comes on the next call. Without the retry, working orders were
            # reported as "No working orders" (2026-12-01).
            time.sleep(1.0)
            orders = _fetch()
        out = []
        for o in (orders or []):
            total = int(float(o.get("totalSize") or o.get("quantity") or 0) or 0)
            filled = int(float(o.get("filledQuantity") or o.get("cumFill") or 0) or 0)
            out.append({
                "order_id": str(o.get("orderId") or o.get("order_id") or ""),
                # The client order id we sent, if the row carries it: it
                # tells our order from another one for the same ticker.
                "coid": str(o.get("order_ref") or o.get("orderRef")
                            or o.get("cOID") or ""),
                "ticker": self._row_ticker(o),
                "side": (o.get("side") or "").upper(),
                "shares": total,
                "status": o.get("status") or o.get("order_status") or "",
                "filled": filled,
                "remaining": max(total - filled, 0),
                "avg_fill_price": float(o.get("avgPrice") or o.get("average_price") or 0) or 0.0,
            })
        return out

    def get_executions(self, days: int = 7) -> list[dict]:
        """The account's executions (fills) of the last `days` days, today
        included; IBKR keeps seven. Each as
            {execution_id, order_id, coid, side, shares, price, time}
        with side "BUY" / "SELL" ("" when the row's side is not one we
        know) and coid the client order id the order was sent under.

        This is how an order can be recognised after its reply was lost and
        it has filled. The order list (get_orders) shows an order that has
        ended only to the brokerage session that placed it: on the live
        account, 2026-12-18, a session opened after an order had filled listed
        no order at all and could not read its status by its id, while these
        rows showed the fill, with the client order id under `order_ref`,
        the order id, size, price and side.

        Requests are at least _EXECUTIONS_MIN_GAP_S apart: asked again
        sooner, this returns the rows of the last answer, or raises if that
        request had none. Raises on transport errors and on a reply that is
        not a list.
        """
        client = self._ensure()
        # An /iserver endpoint: it needs the brokerage session.
        self._ensure_brokerage_session(client)
        span = str(max(1, min(int(days), 7)))
        last = self._executions_last
        if last is not None:
            age = time.monotonic() - last[0]
            if 0 <= age < _EXECUTIONS_MIN_GAP_S:
                if last[2] is not None and last[1] == span:
                    return [dict(r) for r in last[2]]
                raise RuntimeError(
                    f"the executions were asked for {age:.0f} s ago without a "
                    f"usable answer; not asked again within {_EXECUTIONS_MIN_GAP_S:g} s")

        def _fetch():
            with self._lock:
                self._executions_last = (time.monotonic(), span, None)
                res = client.trades(days=span, account_id=self.account_id)
            data = res.data if hasattr(res, "data") else res
            if not isinstance(data, list):
                raise RuntimeError(
                    f"the executions reply is not a list ({type(data).__name__})")
            return data

        rows = _fetch()
        if not rows and self._executions_primed is not client:
            # The first answer of a session, and it is empty: "no
            # executions" needs a second one (see _EXECUTIONS_MIN_GAP_S).
            time.sleep(_EXECUTIONS_MIN_GAP_S)
            rows = _fetch()
        self._executions_primed = client
        out = []
        for r in rows:
            if not isinstance(r, dict):
                continue
            out.append({
                "execution_id": str(r.get("execution_id") or ""),
                "order_id": str(r.get("order_id") or ""),
                "coid": str(r.get("order_ref") or ""),
                "side": _EXECUTION_SIDES.get(str(r.get("side") or "").strip().upper(), ""),
                # The side says which way; the size is a count of shares.
                "shares": abs(int(_number(r.get("size")))),
                "price": _number(r.get("price")),
                "time": str(r.get("trade_time") or ""),
            })
        self._executions_last = (self._executions_last[0], span, out)
        return [dict(r) for r in out]

    def get_quote(self, ticker: str) -> dict:
        """Snapshot quote. Returns {ticker, bid, ask, last, close}."""
        client = self._ensure()
        # The snapshot endpoint rejects a de-established brokerage session the
        # same way orders do, so re-establish before querying.
        self._ensure_brokerage_session(client)
        conid = self._resolve_conid(ticker)
        fields = [_FLD_LAST, _FLD_BID, _FLD_ASK, _FLD_CLOSE]
        row = {}
        with self._lock:
            # First snapshot call can return empty while IBKR primes the feed.
            for _ in range(6):
                res = client.live_marketdata_snapshot(str(conid), fields)
                data = res.data if hasattr(res, "data") else res
                row = (data[0] if isinstance(data, (list, tuple)) and data else data) or {}
                if any(f in row for f in fields):
                    break
                time.sleep(0.5)
        return {
            "ticker": ticker,
            "bid": float(row.get(_FLD_BID) or 0) or 0.0,
            "ask": float(row.get(_FLD_ASK) or 0) or 0.0,
            "last": float(row.get(_FLD_LAST) or 0) or 0.0,
            "close": float(row.get(_FLD_CLOSE) or 0) or 0.0,
        }

    def get_account_summary(self) -> dict:
        """Return key account stats: cash, net liquidation, buying power."""
        client = self._ensure()
        with self._lock:
            res = client.portfolio_summary(account_id=self.account_id)
        data = res.data if hasattr(res, "data") else res
        # Web API summary values are dicts like {"amount": 123.4, ...}. Map to
        # the TWS-API tag names IBKRBroker returned for caller compatibility.
        key_map = {
            "totalcashvalue": "TotalCashValue",
            "netliquidation": "NetLiquidation",
            "buyingpower": "BuyingPower",
            "availablefunds": "AvailableFunds",
        }
        result = {}
        for src, tag in key_map.items():
            val = (data or {}).get(src)
            if isinstance(val, dict):
                val = val.get("amount")
            if val is not None:
                try:
                    result[tag] = float(val)
                except (TypeError, ValueError):
                    pass
        return result
