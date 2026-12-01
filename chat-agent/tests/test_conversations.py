from typing import Any
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

import conversations
from conversations import ConversationStore, MessageStore, needs_contact


def _condition_failed() -> ClientError:
    return ClientError(
        {"Error": {"Code": "ConditionalCheckFailedException", "Message": ""}}, "UpdateItem"
    )


@pytest.fixture
def table(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    fake = MagicMock()
    resource = MagicMock()
    resource.Table.return_value = fake
    monkeypatch.setattr(conversations.boto3, "resource", lambda *_a, **_k: resource)
    return fake


def test_create_never_overwrites_an_existing_conversation(table: MagicMock) -> None:
    table.put_item.side_effect = _condition_failed()

    ConversationStore("t").create("c1", "web")

    kwargs = table.put_item.call_args.kwargs
    assert kwargs["ConditionExpression"] == "attribute_not_exists(conversation_id)"
    assert kwargs["Item"]["status"] == "bot"
    assert kwargs["Item"]["channel"] == "web"


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("record_storefront_email", ("a@b.com",)),
        ("record_contact_details", ("a@b.com", None, "customer")),
        ("mark_contact_wanted", ()),
        ("record_basket_added", ()),
        ("record_message_at", ("2026-10-31T00:00:00.000000Z",)),
    ],
)
def test_updates_never_create_a_conversation(
    table: MagicMock, method: str, args: tuple[Any, ...]
) -> None:
    # UpdateItem creates a missing item - which would be a conversation with
    # no status - so every update requires the item to exist already.
    table.update_item.side_effect = _condition_failed()

    getattr(ConversationStore("t"), method)("c1", *args)

    assert (
        "attribute_exists(conversation_id)"
        in table.update_item.call_args.kwargs["ConditionExpression"]
    )


def test_other_errors_are_not_swallowed(table: MagicMock) -> None:
    table.update_item.side_effect = ClientError(
        {"Error": {"Code": "ValidationException", "Message": ""}}, "UpdateItem"
    )

    with pytest.raises(ClientError):
        ConversationStore("t").mark_contact_wanted("c1")


def test_mark_pending_only_moves_a_bot_conversation(table: MagicMock) -> None:
    store = ConversationStore("t")
    assert store.mark_pending("c1") is True
    assert ":bot" in table.update_item.call_args.kwargs["ExpressionAttributeValues"]

    table.update_item.side_effect = _condition_failed()
    assert store.mark_pending("c1") is False


def test_message_ids_sort_in_the_order_messages_were_written(table: MagicMock) -> None:
    store = MessageStore("t")
    first = store.append("c1", "customer", [{"type": "text", "text": "a"}], "web")
    second = store.append("c1", "bot", [{"type": "text", "text": "b"}], "web")

    assert first["message_id"] < second["message_id"]
    assert first["created_at"].endswith("Z")


def test_needs_contact_only_when_wanted_and_unreachable() -> None:
    assert not needs_contact({})
    assert needs_contact({"contact_wanted_at": "x"})
    assert not needs_contact({"contact_wanted_at": "x", "contact_phone": "07700 900000"})
