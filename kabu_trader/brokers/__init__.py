"""Live broker adapters. Import the one you need from this package."""

# broker.type values that select the OAuth Web API adapter (no IB Gateway,
# no interactive login). Anything else is the TWS-API adapter.
WEBAPI_TYPES = ("webapi", "ibkr_webapi", "oauth")


class OrderOutcomeUnknown(Exception):
    """place_order failed in a way that does not say whether the broker has
    the order: the request may have arrived and only the reply was lost (a
    timeout, a dropped connection, a reply that could not be read).

    An adapter raises this instead of the original error so the ledger does
    not treat the order as "not sent" and send it again. `coid` is the
    client order id the request carried, if any: it is how the order can be
    recognised in the broker's order list. `exists` is True when the error
    itself says that an order with this client order id is registered: the
    answer to a second order under an id that was used before.
    """

    def __init__(self, message: str, coid: str = "", exists: bool = False):
        super().__init__(message)
        self.coid = coid or ""
        self.exists = bool(exists)


def is_webapi(broker_cfg) -> bool:
    """True if this `broker` config section selects the Web API adapter."""
    return str((broker_cfg or {}).get("type", "ibkr")).lower() in WEBAPI_TYPES
