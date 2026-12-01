import json
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from websocket_service.conversations import ConversationStore, MessageStore

_QUOTE = {
    "type": "quote",
    "product": "LeafDeck Composite Decking Board - 3.6m",
    "variant_id": "57255200227668",
    "quantity": 50,
    "unit": "board",
    "total_gbp": 1499.0,
}


def _condition_failed() -> ClientError:
    return ClientError(
        {"Error": {"Code": "ConditionalCheckFailedException", "Message": ""}}, "UpdateItem"
    )


def _fake_table() -> MagicMock:
    return MagicMock()


def _conversation_store() -> tuple[ConversationStore, MagicMock]:
    fake_table = _fake_table()
    with patch("boto3.resource") as fake_resource:
        fake_resource.return_value.Table.return_value = fake_table
        return ConversationStore("t", "eu-west-2"), fake_table


def _message_store() -> tuple[MessageStore, MagicMock]:
    fake_table = _fake_table()
    with patch("boto3.resource") as fake_resource:
        fake_resource.return_value.Table.return_value = fake_table
        return MessageStore("t", "eu-west-2"), fake_table


def test_status_defaults_to_bot_for_a_missing_conversation() -> None:
    store, table = _conversation_store()
    table.get_item.return_value = {}

    assert store.get_status("c1") == "bot"


def test_mark_live_succeeds_only_from_pending() -> None:
    store, table = _conversation_store()

    assert store.mark_live("c1", agent_email="a@example.com", agent_name="Alex") is True
    kwargs = table.update_item.call_args.kwargs
    # "status" is a DynamoDB reserved word, so it is always aliased.
    assert kwargs["ConditionExpression"] == "#status = :pending"
    assert kwargs["ExpressionAttributeNames"] == {"#status": "status"}
    assert kwargs["ExpressionAttributeValues"][":agent_name"] == "Alex"

    table.update_item.side_effect = _condition_failed()
    assert store.mark_live("c1", agent_email="b@example.com", agent_name="Bo") is False


def test_mark_ended_returns_to_bot_without_creating_a_conversation() -> None:
    store, table = _conversation_store()

    store.mark_ended("c1")

    kwargs = table.update_item.call_args.kwargs
    assert kwargs["ExpressionAttributeValues"][":bot"] == "bot"
    assert kwargs["ConditionExpression"] == "attribute_exists(conversation_id)"
    assert "agent_name" not in kwargs["UpdateExpression"]


def test_list_pending_ids() -> None:
    store, table = _conversation_store()
    table.scan.return_value = {"Items": [{"conversation_id": "c1"}, {"conversation_id": "c2"}]}

    assert store.list_pending_ids() == ["c1", "c2"]
    assert table.scan.call_args.kwargs["ExpressionAttributeNames"] == {"#status": "status"}


def test_record_contact_details_writes_only_what_was_given_and_who_gave_it() -> None:
    store, table = _conversation_store()

    store.record_contact_details("c1", "jo@example.com", None, "Sam")

    kwargs = table.update_item.call_args.kwargs
    assert kwargs["ExpressionAttributeValues"][":email"] == "jo@example.com"
    assert kwargs["ExpressionAttributeValues"][":source"] == "Sam"
    assert ":phone" not in kwargs["ExpressionAttributeValues"]
    assert kwargs["ConditionExpression"] == "attribute_exists(conversation_id)"


def test_record_contact_details_with_nothing_to_write_does_not_call_dynamo() -> None:
    store, table = _conversation_store()

    store.record_contact_details("c1", None, None, "customer")

    table.update_item.assert_not_called()


def test_a_message_with_a_priced_quote_is_accepted_by_real_boto3_serialization() -> None:
    """boto3's DynamoDB serializer rejects a Python float outright, before
    any network call - a mocked Table never runs it. This shipped once and
    500'd every chat message (CLAUDE.md), and a quote part's total is a
    float, so this runs a real, uncredentialed Table and stops it only
    after serialization has succeeded."""
    import boto3

    class _StoppedBeforeNetworkCall(Exception):
        pass

    def _stop(**_kwargs: object) -> None:
        raise _StoppedBeforeNetworkCall

    table = boto3.resource(
        "dynamodb",
        region_name="eu-west-2",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    ).Table("fake-table")
    table.meta.client.meta.events.register("before-send.dynamodb.PutItem", _stop)
    with patch("boto3.resource") as fake_resource:
        fake_resource.return_value.Table.return_value = table
        store = MessageStore("fake-table", "eu-west-2")

    with pytest.raises(_StoppedBeforeNetworkCall):
        store.append("c1", "bot", [{"type": "text", "text": "50 boards"}, _QUOTE], "web")


def test_messages_read_back_go_straight_into_json() -> None:
    store, table = _message_store()
    table.query.return_value = {
        "Items": [
            {
                "author": "bot",
                "parts": [{**_QUOTE, "quantity": Decimal("50"), "total_gbp": Decimal("1499.5")}],
            }
        ]
    }

    messages = store.list("c1")

    part = messages[0]["parts"][0]
    assert part["quantity"] == 50 and isinstance(part["quantity"], int)
    assert part["total_gbp"] == 1499.5
    json.dumps(messages)


def test_message_ids_sort_in_the_order_messages_were_written() -> None:
    store, _ = _message_store()

    first = store.append("c1", "customer", [{"type": "text", "text": "a"}], "web")
    second = store.append("c1", "agent", [{"type": "text", "text": "b"}], "web", "Sam")

    assert first["message_id"] < second["message_id"]
    assert second["agent_name"] == "Sam"
