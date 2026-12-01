"""The basket and order-status cards, built by code from tool results.

Hooks remember the last priced quote and the last found order of a turn; the
runtime turns them into parts. Never from text the model wrote: a variant id
or tracking number it copied could come back corrupted.
"""

import json
import logging
from typing import Any

from strands.hooks import AfterToolCallEvent

from parts import Part, order_status_part, quote_part

logger = logging.getLogger(__name__)

_QUOTE_KEY = "card_quote"
_ORDER_KEY = "card_order_status"
_QUOTE_REQUIRED = ("product", "variant_id", "units_priced", "price_unit", "total_price_gbp")


def capture_cards(event: AfterToolCallEvent) -> None:
    """Remember this turn's last priced quote and last shipped order."""
    name = event.tool_use["name"]
    if name not in ("get_decking_quote", "get_order_status"):
        return
    if event.result["status"] != "success":
        return
    try:
        result = json.loads(event.result["content"][0]["text"])
    except (KeyError, IndexError, ValueError, TypeError):
        return

    if name == "get_decking_quote":
        if not result.get("quote_available") or not result.get("price_available"):
            return
        if any(result.get(key) in (None, "") for key in _QUOTE_REQUIRED):
            return
        logger.info("Quote card for %s: %s", result["product"], result["variant_id"])
        event.agent.state.set(_QUOTE_KEY, result)
    elif result.get("status") == "shipped":
        logger.info("Order card for %s: %s", result.get("order_number"), result["status"])
        event.agent.state.set(_ORDER_KEY, result)


def start_turn(agent: Any) -> None:
    agent.state.delete(_QUOTE_KEY)
    agent.state.delete(_ORDER_KEY)


def turn_cards(agent: Any) -> list[Part]:
    cards = []
    order = agent.state.get(_ORDER_KEY)
    if order is not None:
        cards.append(order_status_part(order))
    quote = agent.state.get(_QUOTE_KEY)
    if quote is not None:
        cards.append(quote_part(quote))
    return cards
