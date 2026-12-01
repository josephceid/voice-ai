from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

from websocket_service.review import (
    is_due,
    parse_review,
    quoted_value_gbp,
    review_messages,
    run_reviews,
    transcript_for_review,
)

NOW = datetime(2026, 10, 27, 12, 0, tzinfo=UTC)


def _stamp(minutes_ago: int) -> str:
    return (NOW - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _text(author: str, text: str) -> dict[str, Any]:
    return {"author": author, "parts": [{"type": "text", "text": text}]}


def _quote(
    product: str, total: float, quantity: int = 4, unit: str = "kit", variant: str | None = None
) -> dict[str, Any]:
    return {
        "type": "quote",
        "product": product,
        "variant": variant,
        "variant_id": "123456789",
        "quantity": quantity,
        "unit": unit,
        "total_gbp": total,
    }


def _bot(text: str, *cards: dict[str, Any]) -> dict[str, Any]:
    return {"author": "bot", "parts": [{"type": "text", "text": text}, *cards]}


def test_the_quoted_value_is_each_products_latest_quote_summed() -> None:
    messages = [
        _bot("50 boards.", _quote("Board", 1499.0, 50, "board", "Black")),
        _bot("Make it 60.", _quote("Board", 1798.8, 60, "board", "Black")),
        _bot("4 trims.", _quote("L Trim", 79.92, 4, "trim")),
    ]

    assert quoted_value_gbp(messages) == 1878.72


def test_the_quoted_value_ignores_anything_the_model_wrote_in_prose() -> None:
    # Only code builds quote parts; a customer or the model saying a price
    # is not a quote.
    messages = [_text("customer", "Is it £5000?"), _bot("No quote yet.")]

    assert quoted_value_gbp(messages) is None


def test_the_transcript_reads_like_a_conversation() -> None:
    messages = [
        _text("customer", "Balustrade for 6m please"),
        _bot(
            "4 kits, £1,199.92.",
            {"type": "options", "options": [{"label": "Add the end post", "detail": None}]},
            _quote("LeafRail Balustrade Kit - [Anthracite]", 1199.92),
        ),
        {
            "author": "bot",
            "parts": [{"type": "order_status", "order_number": "1002", "status": "shipped"}],
        },
        _text("storefront", "Added to your basket: 4 kits"),
        _text("agent", "Hi, Sam here"),
    ]

    text = transcript_for_review(messages)

    assert "Customer: Balustrade for 6m please" in text
    assert "[Options offered: Add the end post]" in text
    assert "[Quote shown: 4 kit of LeafRail Balustrade Kit - [Anthracite], £1199.92]" in text
    assert "[Order status card shown: order 1002, shipped]" in text
    assert "Storefront event: Added to your basket" in text
    assert "Staff: Hi, Sam here" in text


def test_a_review_is_held_to_its_schema() -> None:
    review = parse_review(
        {
            "summary": "x" * 500,
            "topic": "made_up",
            "outcome": "answered",
            "needs_human": "yes",  # not a real boolean
            "needs_human_reason": "should be dropped",
            "priority": "urgent",
            "mood": "negative",
            "products": ["Board", "", 3],
        }
    )

    assert len(review["summary"]) == 240
    assert review["topic"] == "other"
    assert review["needs_human"] is False
    assert review["needs_human_reason"] == ""
    assert review["priority"] == "normal"
    assert review["mood"] == "negative"
    assert review["products"] == ["Board"]


def _tool_response(review: dict[str, Any]) -> dict[str, Any]:
    return {
        "output": {
            "message": {"content": [{"toolUse": {"name": "record_review", "input": review}}]}
        }
    }


_GOOD = {
    "summary": "Wanted 25m² of Anthracite boards; quoted, did not add to basket.",
    "topic": "quote",
    "outcome": "quote_given",
    "needs_human": False,
    "priority": "normal",
    "mood": "neutral",
}


def test_the_model_is_forced_to_answer_in_the_reviews_shape() -> None:
    client = MagicMock()
    client.converse.return_value = _tool_response(_GOOD)

    review = review_messages(client, "model", [_text("customer", "hi")])

    kwargs = client.converse.call_args.kwargs
    assert kwargs["toolConfig"]["toolChoice"] == {"tool": {"name": "record_review"}}
    assert review["topic"] == "quote"


def test_a_chat_is_reviewed_only_once_it_has_gone_quiet() -> None:
    chat = {"updated_at": _stamp(3)}

    assert is_due(chat, NOW) is False
    assert is_due({**chat, "updated_at": _stamp(15)}, NOW) is True


def test_a_reviewed_chat_is_reviewed_again_only_if_it_changed() -> None:
    chat = {"updated_at": _stamp(30)}

    assert is_due({**chat, "reviewed_at": _stamp(20)}, NOW) is False
    assert is_due({**chat, "reviewed_at": _stamp(40)}, NOW) is True


def test_a_chat_with_a_human_on_it_is_skipped() -> None:
    chat = {"updated_at": _stamp(30)}

    assert is_due({**chat, "status": "live"}, NOW) is False
    assert is_due({**chat, "status": "pending"}, NOW) is False


def test_the_timestamp_formats_compare_correctly_within_the_same_second() -> None:
    # A review at the same instant must count as after it, or the chat
    # would be reviewed forever.
    assert is_due({"updated_at": _stamp(30), "reviewed_at": _stamp(30)}, NOW) is False


def _messages(by_conversation: dict[str, list[dict[str, Any]]]) -> MagicMock:
    store = MagicMock()
    store.list.side_effect = lambda conversation_id: by_conversation[conversation_id]
    return store


def test_due_chats_are_reviewed_and_stored_without_touching_updated_at() -> None:
    conversations = MagicMock()
    history = [_text("customer", "hi"), _bot("Quote.", _quote("Kit", 299.98))]
    conversations.scan.return_value = {
        "Items": [
            {"conversation_id": "a", "updated_at": _stamp(30)},
            {"conversation_id": "b", "updated_at": _stamp(2)},  # not quiet yet
        ]
    }
    client = MagicMock()
    client.converse.return_value = _tool_response(_GOOD)

    count = run_reviews(conversations, _messages({"a": history}), client, "model", NOW)

    assert count == 1
    update = conversations.update_item.call_args.kwargs
    assert update["Key"] == {"conversation_id": "a"}
    assert "updated_at" not in update["UpdateExpression"]
    assert update["ExpressionAttributeValues"][":review"]["quoted_value_gbp"] == "299.98"


def test_a_chat_where_the_customer_said_nothing_is_not_reviewed() -> None:
    conversations = MagicMock()
    conversations.scan.return_value = {
        "Items": [{"conversation_id": "a", "updated_at": _stamp(30)}]
    }
    client = MagicMock()

    count = run_reviews(conversations, _messages({"a": [_bot("Hi!")]}), client, "model", NOW)

    assert count == 0
    client.converse.assert_not_called()


def test_one_failing_review_does_not_stop_the_rest() -> None:
    conversations = MagicMock()
    item = {"updated_at": _stamp(30)}
    conversations.scan.return_value = {
        "Items": [{**item, "conversation_id": "a"}, {**item, "conversation_id": "b"}]
    }
    history = [_text("customer", "hi")]
    client = MagicMock()
    client.converse.side_effect = [RuntimeError("throttled"), _tool_response(_GOOD)]

    messages = _messages({"a": history, "b": history})
    assert run_reviews(conversations, messages, client, "model", NOW) == 1
    assert conversations.update_item.call_args.kwargs["Key"] == {"conversation_id": "b"}


def test_a_requote_of_the_same_range_in_another_colour_replaces_it() -> None:
    # A real chat priced 45m² in Brown, then 100m² in Black: comparing, not
    # buying both. Summed, it came out at £8,817.
    messages = [
        _bot("x", _quote("LeafDeck Board - 4.8m - [Brown]", 2939.02)),
        _bot("y", _quote("LeafDeck Board - 4.8m - [Black]", 5878.04)),
    ]

    assert quoted_value_gbp(messages) == 5878.04


def test_a_length_is_never_mistaken_for_a_colour() -> None:
    messages = [
        _bot("a", _quote("LeafDeck Board - 3.6m", 1499.0)),
        _bot("b", _quote("LeafDeck Board - 4.8m", 2939.02)),
    ]

    assert quoted_value_gbp(messages) == 4438.02
