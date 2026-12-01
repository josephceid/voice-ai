import json
import logging

from strands import ToolContext, tool

from products import CHOICE_SEPARATOR, ProductOption, find_product

logger = logging.getLogger(__name__)


@tool(context=True)
def get_product_price(product_name: str, tool_context: ToolContext) -> str:
    """Look up the current live price and stock status for a product by name.

    If the name is broad, returns product_options so the customer can choose one;
    quote against the exact title they pick. Always use this for price and stock
    questions - never state a price from anywhere else. Returns found=false if
    the product can't be matched.

    Args:
        product_name: The product line in compact board-size notation, e.g.
            "standard 3.6m board", "4.8m board", "PremiumBoard Enhanced Grain".
            Never spell out units ("3.6 metres") and never include a colour.
    """
    logger.info("Looking up product price for: %s", product_name)
    try:
        result = find_product(product_name)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Product price lookup failed for: %s", product_name)
        return json.dumps({"found": False, "error": f"lookup failed: {exc}"})

    logger.info(
        "Product lookup for %r: found=%s title=%r options=%d",
        product_name,
        result.found,
        result.product_title,
        len(result.product_options or []),
    )

    # A trade customer's price is not the retail one, and the prompt telling
    # the model not to say a price doesn't reach the option buttons it copies
    # from here - so a trade session is never given a retail price at all.
    trade_session = tool_context.invocation_state.get("trade_session") is True

    next_step = None
    options = result.product_options or []
    if result.found:
        if options and all(option.kind == "range" for option in options):
            next_step = (
                "These are product ranges, each sold in several colours. Ask which range "
                "they want. When they pick one, call get_product_price again with that "
                "range's name to list its colours. Do not ask for the area yet."
            )
        elif options:
            next_step = (
                "Ask the customer to confirm which of these products they want. Do not "
                "ask for the area in this message."
            )
        else:
            next_step = (
                "Confirm this is the product they want. Do not ask for the area in the "
                "same message - ask for it only after they have confirmed the product."
            )

    return json.dumps(
        {
            "found": result.found,
            "next_step": next_step,
            "product_id": result.product_id,
            "product_title": result.product_title,
            "price_gbp": None if trade_session else result.price_gbp,
            "in_stock": result.in_stock,
            "product_options": [
                {
                    "product_id": option.product_id,
                    "title": option.title,
                    "choice": _choice(option, trade_session),
                    "kind": option.kind,
                }
                for option in options
            ]
            or None,
        }
    )


def _choice(option: ProductOption, trade_session: bool) -> str:
    choice = option.choice or option.title
    if option.price_detail and not trade_session:
        return CHOICE_SEPARATOR.join([choice, option.price_detail])
    return choice
