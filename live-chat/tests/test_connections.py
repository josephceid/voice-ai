from unittest.mock import MagicMock, patch

from websocket_service.connections import IDLE, ConnectionsStore


def _store_with_fakes(
    management_endpoint: str = "",
) -> tuple[ConnectionsStore, MagicMock, MagicMock]:
    fake_table = MagicMock()
    fake_resource = MagicMock()
    fake_resource.Table.return_value = fake_table
    fake_management_client = MagicMock()

    with (
        patch("boto3.resource", return_value=fake_resource),
        patch("boto3.client", return_value=fake_management_client),
    ):
        store = ConnectionsStore(
            table_name="voice-ai-chat-connections-dev",
            region="eu-west-2",
            management_endpoint=management_endpoint,
            ttl_seconds=3600,
        )
    return store, fake_table, fake_management_client


def test_save_connection_writes_the_expected_item_shape() -> None:
    store, fake_table, _ = _store_with_fakes()

    store.save_connection("conn-1", role="customer", session_id="session-123")

    item = fake_table.put_item.call_args.kwargs["Item"]
    assert item["connection_id"] == "conn-1"
    assert item["role"] == "customer"
    assert item["session_id"] == "session-123"
    assert "staff_email" not in item
    assert "staff_name" not in item


def test_save_connection_includes_staff_fields_for_an_agent() -> None:
    store, fake_table, _ = _store_with_fakes()

    store.save_connection(
        "conn-1", role="agent", session_id=IDLE, staff_email="a@example.com", staff_name="Alex"
    )

    item = fake_table.put_item.call_args.kwargs["Item"]
    assert item["session_id"] == IDLE
    assert item["staff_email"] == "a@example.com"
    assert item["staff_name"] == "Alex"


def test_delete_connection() -> None:
    store, fake_table, _ = _store_with_fakes()

    store.delete_connection("conn-1")

    assert fake_table.delete_item.call_args.kwargs["Key"] == {"connection_id": "conn-1"}


def test_get_connection_returns_none_when_missing() -> None:
    store, fake_table, _ = _store_with_fakes()
    fake_table.get_item.return_value = {}

    assert store.get_connection("conn-1") is None


def test_claim_moves_a_connection_off_the_idle_sentinel() -> None:
    store, fake_table, _ = _store_with_fakes()

    store.claim("conn-1", "session-123")

    kwargs = fake_table.update_item.call_args.kwargs
    assert kwargs["Key"] == {"connection_id": "conn-1"}
    assert kwargs["ExpressionAttributeValues"][":session_id"] == "session-123"


def test_connections_for_session_queries_the_gsi() -> None:
    store, fake_table, _ = _store_with_fakes()
    fake_table.query.return_value = {"Items": [{"connection_id": "conn-1"}]}

    result = store.connections_for_session("session-123")

    assert result == [{"connection_id": "conn-1"}]
    kwargs = fake_table.query.call_args.kwargs
    assert kwargs["IndexName"] == "session_id-index"
    assert kwargs["ExpressionAttributeValues"][":session_id"] == "session-123"


def test_idle_agent_connections_filters_to_role_agent() -> None:
    store, fake_table, _ = _store_with_fakes()
    fake_table.query.return_value = {
        "Items": [
            {"connection_id": "conn-1", "role": "agent", "session_id": IDLE},
            # Shouldn't happen in practice (only agents are ever IDLE), but
            # this proves the filter is real, not just "whatever the GSI
            # query happens to return".
            {"connection_id": "conn-2", "role": "customer", "session_id": IDLE},
        ]
    }

    result = store.idle_agent_connections()

    assert [c["connection_id"] for c in result] == ["conn-1"]


def test_idle_agent_connections_falls_back_to_consistent_table_read() -> None:
    store, fake_table, _ = _store_with_fakes()
    fake_table.query.return_value = {"Items": []}
    fake_table.scan.return_value = {
        "Items": [{"connection_id": "conn-1", "role": "agent", "session_id": IDLE}]
    }

    result = store.idle_agent_connections()

    assert result == [{"connection_id": "conn-1", "role": "agent", "session_id": IDLE}]
    assert fake_table.scan.call_args.kwargs["ConsistentRead"] is True


def test_the_fallback_names_role_through_a_placeholder() -> None:
    # ROLE is a DynamoDB reserved word: the bare name failed validation on
    # every call in the deployed Lambda. The fake table accepts anything, so
    # this checks the request's shape directly.
    store, fake_table, _ = _store_with_fakes()
    fake_table.query.return_value = {"Items": []}
    fake_table.scan.return_value = {"Items": []}

    store.idle_agent_connections()

    kwargs = fake_table.scan.call_args.kwargs
    assert "role" not in kwargs["FilterExpression"].replace("#role", "")
    assert kwargs["ExpressionAttributeNames"] == {"#role": "role"}


def test_post_to_connection_with_no_management_client_is_a_no_op() -> None:
    # No management_endpoint configured (see ConnectionsStore's own
    # comment) - a deliberate no-op for tests/local dev with no real
    # WebSocket API to push to, not a failure.
    store, _fake_table, fake_management_client = _store_with_fakes(management_endpoint="")

    result = store.post_to_connection("conn-1", {"type": "test"})

    assert result is True
    fake_management_client.post_to_connection.assert_not_called()


def test_post_to_connection_sends_the_payload() -> None:
    store, _fake_table, fake_management_client = _store_with_fakes(
        management_endpoint="https://abc123.execute-api.eu-west-2.amazonaws.com/prod"
    )

    result = store.post_to_connection("conn-1", {"type": "test"})

    assert result is True
    kwargs = fake_management_client.post_to_connection.call_args.kwargs
    assert kwargs["ConnectionId"] == "conn-1"
    assert b"test" in kwargs["Data"]


def test_post_to_connection_deletes_the_row_on_gone_exception() -> None:
    from botocore.exceptions import ClientError

    store, fake_table, fake_management_client = _store_with_fakes(
        management_endpoint="https://abc123.execute-api.eu-west-2.amazonaws.com/prod"
    )
    fake_management_client.post_to_connection.side_effect = ClientError(
        {"Error": {"Code": "GoneException", "Message": ""}}, "PostToConnection"
    )

    result = store.post_to_connection("conn-1", {"type": "test"})

    assert result is False
    assert fake_table.delete_item.call_args.kwargs["Key"] == {"connection_id": "conn-1"}


def test_post_to_connection_propagates_any_other_error() -> None:
    import pytest
    from botocore.exceptions import ClientError

    store, _fake_table, fake_management_client = _store_with_fakes(
        management_endpoint="https://abc123.execute-api.eu-west-2.amazonaws.com/prod"
    )
    fake_management_client.post_to_connection.side_effect = ClientError(
        {"Error": {"Code": "InternalServerError", "Message": ""}}, "PostToConnection"
    )

    with pytest.raises(ClientError):
        store.post_to_connection("conn-1", {"type": "test"})


def test_broadcast_posts_to_every_connection() -> None:
    store, _fake_table, fake_management_client = _store_with_fakes(
        management_endpoint="https://abc123.execute-api.eu-west-2.amazonaws.com/prod"
    )

    store.broadcast(
        [{"connection_id": "conn-1"}, {"connection_id": "conn-2"}], {"type": "new_request"}
    )

    assert fake_management_client.post_to_connection.call_count == 2
