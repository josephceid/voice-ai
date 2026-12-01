from unittest.mock import MagicMock, patch

import pytest

from voice_ai.pipeline.session import SessionStore, Turn


def _store_with_fake_table() -> tuple[SessionStore, MagicMock]:
    fake_table = MagicMock()
    fake_resource = MagicMock()
    fake_resource.Table.return_value = fake_table

    with patch("boto3.resource", return_value=fake_resource):
        store = SessionStore(
            table_name="voice-ai-sessions-dev", region="eu-west-2", ttl_seconds=3600
        )

    return store, fake_table


@pytest.mark.asyncio
async def test_create_session_writes_call_id_and_ttl() -> None:
    store, fake_table = _store_with_fake_table()

    await store.create_session("call-123")

    item = fake_table.put_item.call_args.kwargs["Item"]
    assert item["call_id"] == "call-123"
    assert item["status"] == "in_progress"
    assert isinstance(item["expires_at"], int)
    assert item["transcript"] == []


@pytest.mark.asyncio
async def test_create_session_writes_caller_number_when_given() -> None:
    store, fake_table = _store_with_fake_table()

    await store.create_session("call-123", caller_number="+441234567890")

    item = fake_table.put_item.call_args.kwargs["Item"]
    assert item["caller_number"] == "+441234567890"


@pytest.mark.asyncio
async def test_create_session_omits_caller_number_when_not_given() -> None:
    store, fake_table = _store_with_fake_table()

    await store.create_session("call-123")

    item = fake_table.put_item.call_args.kwargs["Item"]
    assert "caller_number" not in item


def test_record_order_lookup_sync_writes_order_number_and_outcome() -> None:
    store, fake_table = _store_with_fake_table()

    store.record_order_lookup_sync("call-123", order_number="12345", outcome="shipped")

    kwargs = fake_table.update_item.call_args.kwargs
    assert kwargs["Key"] == {"call_id": "call-123"}
    assert kwargs["ExpressionAttributeValues"][":order_number"] == "12345"
    assert kwargs["ExpressionAttributeValues"][":outcome"] == "shipped"


def test_record_quote_sync_writes_the_quote_outcome_only_without_an_order_number() -> None:
    store, fake_table = _store_with_fake_table()

    store.record_quote_sync("call-123")

    kwargs = fake_table.update_item.call_args.kwargs
    assert kwargs["Key"] == {"call_id": "call-123"}
    assert kwargs["ExpressionAttributeValues"] == {":outcome": "quote"}
    # An order lookup on the same call wins - it has a real number to show.
    assert kwargs["ConditionExpression"] == "attribute_not_exists(order_number)"


def test_record_quote_sync_ignores_the_condition_failing() -> None:
    # The expected case when the call already did an order lookup, not an
    # error - it must not propagate into the tool thread as a failure.
    from botocore.exceptions import ClientError

    store, fake_table = _store_with_fake_table()
    fake_table.update_item.side_effect = ClientError(
        {"Error": {"Code": "ConditionalCheckFailedException", "Message": ""}}, "UpdateItem"
    )

    store.record_quote_sync("call-123")


def test_record_quote_sync_propagates_any_other_error() -> None:
    from botocore.exceptions import ClientError

    store, fake_table = _store_with_fake_table()
    fake_table.update_item.side_effect = ClientError(
        {"Error": {"Code": "ResourceNotFoundException", "Message": ""}}, "UpdateItem"
    )

    with pytest.raises(ClientError):
        store.record_quote_sync("call-123")


@pytest.mark.asyncio
async def test_set_recording_key_writes_the_key() -> None:
    store, fake_table = _store_with_fake_table()

    await store.set_recording_key("call-123", "call-123/RE123.wav")

    kwargs = fake_table.update_item.call_args.kwargs
    assert kwargs["Key"] == {"call_id": "call-123"}
    assert kwargs["ExpressionAttributeValues"][":recording_key"] == "call-123/RE123.wav"


@pytest.mark.asyncio
async def test_append_turn_appends_to_the_transcript_list() -> None:
    store, fake_table = _store_with_fake_table()

    await store.append_turn("call-123", Turn(role="user", text="hello"))

    kwargs = fake_table.update_item.call_args.kwargs
    assert kwargs["Key"] == {"call_id": "call-123"}
    turn = kwargs["ExpressionAttributeValues"][":turn"][0]
    assert turn["role"] == "user"
    assert turn["text"] == "hello"


@pytest.mark.asyncio
async def test_end_session_marks_status_completed() -> None:
    store, fake_table = _store_with_fake_table()

    await store.end_session("call-123")

    kwargs = fake_table.update_item.call_args.kwargs
    assert kwargs["ExpressionAttributeValues"][":status"] == "completed"
