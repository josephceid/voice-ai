"""Builds the structured parts of a bot message (see conversations.py).

Every channel renders parts its own way - the widget as buttons and cards,
email or SMS later as text - so nothing downstream re-parses the model's
prose. The cards are built by code from tool results, never from text the
model wrote, because the model corrupts values it copies.
"""

import re
from typing import Any

Part = dict[str, Any]

_CHOICE_SEPARATOR = " · "
_OPTION = r"<option>[^<]*</option>"
_LIST_JOIN = r"(?:[ \t]*,[ \t]*(?:(?:and|or)[ \t]+)?|[ \t]+(?:and|or)[ \t]+)"
# Mirrors storefront-widget/src/assistantHtml.ts, which tidies the same way
# for chats stored before parts existed.
_INLINE_OPTION_LIST_RE = re.compile(
    rf"[ \t]*:[ \t]*{_OPTION}(?:{_LIST_JOIN}{_OPTION})+[ \t]*([.!?])?", re.IGNORECASE
)
_OPTION_ONLY_LINE_RE = re.compile(
    rf"^[ \t]*(?:[-*•][ \t]*)?{_OPTION}(?:[ \t,]*{_OPTION})*[ \t,.]*$",
    re.IGNORECASE | re.MULTILINE,
)
_BARE_OPTION_RUN_RE = re.compile(rf"[ \t]*{_OPTION}(?:[ \t]*{_OPTION})+", re.IGNORECASE)
_OPTION_AFTER_SENTENCE_RE = re.compile(
    rf"([.!?])[ \t]*{_OPTION}[ \t]*$", re.IGNORECASE | re.MULTILINE
)
_OPTION_TAG_RE = re.compile(r"<option>([\s\S]*?)</option>", re.IGNORECASE)
# Blocks the model may still write out of habit - the cards come from code.
_BLOCK_RE = re.compile(
    r"\s*(?:ORDER_STATUS[\s\S]*?END_ORDER_STATUS|CART_OFFER[\s\S]*?END_CART_OFFER)\s*",
    re.IGNORECASE,
)


def text_part(text: str) -> Part:
    return {"type": "text", "text": text}


def from_model_text(text: str) -> list[Part]:
    """The model's reply as a text part, plus an options part for its <option> tags."""
    without_blocks = _BLOCK_RE.sub("\n\n", text)
    options = [_option(match) for match in _OPTION_TAG_RE.findall(without_blocks)]
    options = [option for option in options if option["label"]]
    clean = _INLINE_OPTION_LIST_RE.sub(lambda m: m.group(1) or ".", without_blocks).replace(
        "\r", ""
    )
    clean = _OPTION_ONLY_LINE_RE.sub("", clean)
    clean = _BARE_OPTION_RUN_RE.sub("", clean)
    clean = _OPTION_AFTER_SENTENCE_RE.sub(r"\1", clean)
    clean = _OPTION_TAG_RE.sub(lambda m: m.group(1).split(_CHOICE_SEPARATOR)[0].strip(), clean)
    clean = re.sub(r"^\s*---\s*$", "", clean, flags=re.MULTILINE)
    clean = re.sub(r"^\s*[-*]\s*$", "", clean, flags=re.MULTILINE)
    clean = re.sub(r"\n[ \t]*(?:\n[ \t]*)+", "\n\n", clean).strip()
    parts = [text_part(clean)] if clean else []
    if options:
        parts.append({"type": "options", "options": options})
    return parts


def _option(raw: str) -> dict[str, Any]:
    value = re.sub(r"\*\*(.+?)\*\*", r"\1", raw).strip()
    label, *details = value.split(_CHOICE_SEPARATOR)
    detail = _CHOICE_SEPARATOR.join(details).strip()
    return {"label": label.strip(), "detail": detail or None}


def quote_part(quote: dict[str, Any]) -> Part:
    """The basket card, from a priced get_decking_quote result."""
    variant = quote.get("variant")
    return {
        "type": "quote",
        "product": quote["product"],
        # Shopify calls a single-variant product's only variant "Default Title".
        "variant": variant if variant and variant != "Default Title" else None,
        "variant_id": quote["variant_id"],
        "product_id": quote.get("product_id"),
        "sku": quote.get("sku"),
        "order_code": quote.get("order_code"),
        "quantity": quote["units_priced"],
        "unit": quote["price_unit"],
        "total_gbp": quote["total_price_gbp"],
        "basis": " ".join(str(quote.get("coverage_note") or "").split()) or None,
        "handle": quote.get("product_handle"),
        "guide_url": quote.get("installation_guide_url"),
    }


def order_status_part(result: dict[str, Any]) -> Part:
    """The order card, from a get_order_status result for a shipped order."""
    delivered = result.get("delivered_date")
    return {
        "type": "order_status",
        "order_number": result["order_number"],
        "status": result["status"],
        "carrier": result.get("carrier"),
        "tracking_number": result.get("tracking_number"),
        "shipped_date": result.get("shipped_date"),
        "delivery_status": result.get("delivery_status"),
        "delivered_date": delivered,
        # Once delivered, the estimate is no longer worth showing.
        "estimated_delivery_date": None if delivered else result.get("estimated_delivery_date"),
    }
