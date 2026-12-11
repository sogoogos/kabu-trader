"""Live broker adapters. Import the one you need from this package."""

# broker.type values that select the OAuth Web API adapter (no IB Gateway,
# no interactive login). Anything else is the TWS-API adapter.
WEBAPI_TYPES = ("webapi", "ibkr_webapi", "oauth")


def is_webapi(broker_cfg) -> bool:
    """True if this `broker` config section selects the Web API adapter."""
    return str((broker_cfg or {}).get("type", "ibkr")).lower() in WEBAPI_TYPES
