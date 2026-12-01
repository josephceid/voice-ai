import json
from types import SimpleNamespace
from typing import Any

import pytest

from products import ProductOption, ProductResult
from tools import get_product_price as tool_module

RANGES = ProductResult(
    found=True,
    product_id="1",
    product_title="LeafDeck Composite Decking Board - 3.6m - Black",
    price_gbp="29.98",
    product_options=[
        ProductOption(
            product_id="1",
            title="LeafDeck Composite Decking Board - 3.6m",
            choice="LeafDeck Composite Decking Board - 3.6m · 6 colours",
            kind="range",
            price_detail="from £29.98",
        ),
        ProductOption(
            product_id="2",
            title="LeafDeck Composite Wide Decking Board - 3.6m",
            choice="LeafDeck Composite Wide Decking Board - 3.6m · 2 colours",
            kind="range",
            price_detail="from £49.98",
        ),
    ],
)


def _lookup(monkeypatch: pytest.MonkeyPatch, trade_session: bool) -> dict[str, Any]:
    monkeypatch.setattr(tool_module, "find_product", lambda name: RANGES)
    context = SimpleNamespace(invocation_state={"trade_session": trade_session})
    reply = tool_module.get_product_price(product_name="3.6m board", tool_context=context)
    return json.loads(reply)


def test_a_retail_customer_sees_prices_on_the_options(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _lookup(monkeypatch, trade_session=False)

    assert result["price_gbp"] == "29.98"
    assert [o["choice"] for o in result["product_options"]] == [
        "LeafDeck Composite Decking Board - 3.6m · 6 colours · from £29.98",
        "LeafDeck Composite Wide Decking Board - 3.6m · 2 colours · from £49.98",
    ]


def test_a_trade_session_is_never_given_a_retail_price(monkeypatch: pytest.MonkeyPatch) -> None:
    # The model copies each choice onto a button exactly, so a retail price
    # in one would reach a trade customer whatever the prompt says.
    result = _lookup(monkeypatch, trade_session=True)

    assert result["price_gbp"] is None
    assert "£" not in json.dumps(result)
    assert [o["choice"] for o in result["product_options"]] == [
        "LeafDeck Composite Decking Board - 3.6m · 6 colours",
        "LeafDeck Composite Wide Decking Board - 3.6m · 2 colours",
    ]
