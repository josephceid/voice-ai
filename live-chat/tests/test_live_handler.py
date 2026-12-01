import importlib
import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import jwt
import pytest

_TEST_SECRET = "test-secret-value"


@pytest.fixture
def live_module(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Mocks every AWS client before import - live_handler.py builds its
    DynamoDB/Secrets Manager/API Gateway Management API clients at module
    scope for reuse across warm invocations."""
    monkeypatch.setenv(
        "CHAT_LIVE_MANAGEMENT_ENDPOINT", "https://abc123.execute-api.eu-west-2.amazonaws.com/prod"
    )
    monkeypatch.setenv(
        "PORTAL_SESSION_SECRET_ARN",
        "arn:aws:secretsmanager:eu-west-2:123456789012:secret:portal-session-secret",
    )

    fake_secrets_client = MagicMock()
    fake_secrets_client.get_secret_value.return_value = {"SecretString": _TEST_SECRET}
    fake_management_client = MagicMock()
    # One fake per table, so a test sets up connection rows and the
    # conversation it belongs to separately.
    fake_dynamo_table = MagicMock()  # connections
    fake_conversations_table = MagicMock()
    fake_conversations_table.get_item.return_value = {
        "Item": {"conversation_id": "session-123", "channel": "web", "status": "bot"}
    }
    fake_messages_table = MagicMock()
    fake_messages_table.query.return_value = {"Items": []}
    tables = {
        "voice-ai-chat-connections-dev": fake_dynamo_table,
        "voice-ai-conversations-dev": fake_conversations_table,
        "voice-ai-messages-dev": fake_messages_table,
    }
    fake_dynamo_resource = MagicMock()
    fake_dynamo_resource.Table.side_effect = lambda name: tables[name]

    def fake_boto3_client(service_name: str, **kwargs: Any) -> MagicMock:
        if service_name == "secretsmanager":
            return fake_secrets_client
        if service_name == "apigatewaymanagementapi":
            return fake_management_client
        return MagicMock()

    with (
        patch("boto3.client", side_effect=fake_boto3_client),
        patch("boto3.resource", return_value=fake_dynamo_resource),
    ):
        import websocket_service.live_handler as live_mod

        importlib.reload(live_mod)
        live_mod.fake_dynamo_table = fake_dynamo_table  # type: ignore[attr-defined]
        live_mod.fake_conversations_table = fake_conversations_table  # type: ignore[attr-defined]
        live_mod.fake_messages_table = fake_messages_table  # type: ignore[attr-defined]
        live_mod.fake_management_client = fake_management_client  # type: ignore[attr-defined]
        yield live_mod


def _agent_token() -> str:
    return jwt.encode({"email": "a@example.com", "name": "Alex"}, _TEST_SECRET, algorithm="HS256")


def _sent_payloads(live_module: Any) -> list[dict[str, Any]]:
    return [
        json.loads(c.kwargs["Data"])
        for c in live_module.fake_management_client.post_to_connection.call_args_list
    ]


# --- $connect ------------------------------------------------------------


def test_connect_customer_saves_connection_and_returns_200(live_module: Any) -> None:
    event = {
        "requestContext": {"connectionId": "conn-1", "routeKey": "$connect"},
        "queryStringParameters": {"role": "customer", "session_id": "session-123"},
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 200
    item = live_module.fake_dynamo_table.put_item.call_args.kwargs["Item"]
    assert item == {
        "connection_id": "conn-1",
        "role": "customer",
        "session_id": "session-123",
        "connected_at": item["connected_at"],
        "expires_at": item["expires_at"],
    }


def test_connect_customer_without_session_id_returns_400(live_module: Any) -> None:
    event = {
        "requestContext": {"connectionId": "conn-1", "routeKey": "$connect"},
        "queryStringParameters": {"role": "customer"},
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 400


def test_connect_agent_with_a_valid_portal_token_saves_connection(live_module: Any) -> None:
    event = {
        "requestContext": {"connectionId": "conn-1", "routeKey": "$connect"},
        "queryStringParameters": {"role": "agent", "token": _agent_token()},
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 200
    item = live_module.fake_dynamo_table.put_item.call_args.kwargs["Item"]
    assert item["role"] == "agent"
    assert item["session_id"] == live_module.IDLE
    assert item["staff_email"] == "a@example.com"
    assert item["staff_name"] == "Alex"


def test_connect_agent_with_no_token_returns_401(live_module: Any) -> None:
    event = {
        "requestContext": {"connectionId": "conn-1", "routeKey": "$connect"},
        "queryStringParameters": {"role": "agent"},
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 401


def test_connect_agent_with_an_invalid_token_returns_401(live_module: Any) -> None:
    event = {
        "requestContext": {"connectionId": "conn-1", "routeKey": "$connect"},
        "queryStringParameters": {"role": "agent", "token": "not-a-real-token"},
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 401


def test_connect_agent_with_a_token_signed_by_a_different_secret_returns_401(
    live_module: Any,
) -> None:
    wrong_secret_token = jwt.encode(
        {"email": "a@example.com", "name": "Alex"}, "a-different-secret", algorithm="HS256"
    )
    event = {
        "requestContext": {"connectionId": "conn-1", "routeKey": "$connect"},
        "queryStringParameters": {"role": "agent", "token": wrong_secret_token},
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 401


def test_connect_with_no_role_returns_400(live_module: Any) -> None:
    event = {
        "requestContext": {"connectionId": "conn-1", "routeKey": "$connect"},
        "queryStringParameters": {},
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 400


# --- getQueue -------------------------------------------------------------


def test_get_queue_sends_the_current_pending_session_ids(live_module: Any) -> None:
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-agent", "role": "agent", "session_id": live_module.IDLE}
    }
    live_module.fake_conversations_table.scan.return_value = {
        "Items": [{"conversation_id": "session-1"}, {"conversation_id": "session-2"}]
    }
    event = {
        "requestContext": {"connectionId": "conn-agent", "routeKey": "getQueue"},
        "body": json.dumps({}),
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 200
    assert _sent_payloads(live_module) == [
        {"type": "queue_snapshot", "session_ids": ["session-1", "session-2"]}
    ]


def test_get_queue_from_a_non_agent_connection_returns_400(live_module: Any) -> None:
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-cust", "role": "customer", "session_id": "session-123"}
    }
    event = {
        "requestContext": {"connectionId": "conn-cust", "routeKey": "getQueue"},
        "body": json.dumps({}),
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 400


# --- $disconnect -----------------------------------------------------------


def test_disconnect_while_pending_reverts_to_bot_and_notifies_idle_agents(
    live_module: Any,
) -> None:
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-1", "role": "customer", "session_id": "session-123"}
    }
    live_module.fake_conversations_table.get_item.return_value = {
        "Item": {"conversation_id": "session-123", "status": "pending"}
    }
    live_module.fake_dynamo_table.query.return_value = {
        "Items": [{"connection_id": "conn-agent", "role": "agent", "session_id": live_module.IDLE}]
    }
    event = {"requestContext": {"connectionId": "conn-1", "routeKey": "$disconnect"}}

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 200
    assert live_module.fake_dynamo_table.delete_item.call_args.kwargs["Key"] == {
        "connection_id": "conn-1"
    }
    update_kwargs = live_module.fake_conversations_table.update_item.call_args.kwargs
    assert update_kwargs["ExpressionAttributeValues"][":bot"] == "bot"
    assert _sent_payloads(live_module) == [
        {"type": "request_withdrawn", "session_id": "session-123"}
    ]


def test_disconnect_of_customer_while_live_notifies_and_frees_the_agent(live_module: Any) -> None:
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-cust", "role": "customer", "session_id": "session-123"}
    }
    live_module.fake_conversations_table.get_item.return_value = {
        "Item": {"conversation_id": "session-123", "status": "live"}
    }
    live_module.fake_dynamo_table.query.return_value = {
        "Items": [{"connection_id": "conn-agent", "role": "agent", "session_id": "session-123"}]
    }
    event = {"requestContext": {"connectionId": "conn-cust", "routeKey": "$disconnect"}}

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 200
    freed_calls = [
        c
        for c in live_module.fake_dynamo_table.update_item.call_args_list
        if c.kwargs.get("ExpressionAttributeValues", {}).get(":session_id") == live_module.IDLE
    ]
    assert len(freed_calls) == 1
    assert _sent_payloads(live_module) == [{"type": "customer_left", "session_id": "session-123"}]


def test_disconnect_of_agent_while_live_notifies_the_customer(live_module: Any) -> None:
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-agent", "role": "agent", "session_id": "session-123"}
    }
    live_module.fake_conversations_table.get_item.return_value = {
        "Item": {"conversation_id": "session-123", "status": "live"}
    }
    live_module.fake_dynamo_table.query.return_value = {
        "Items": [{"connection_id": "conn-cust", "role": "customer", "session_id": "session-123"}]
    }
    event = {"requestContext": {"connectionId": "conn-agent", "routeKey": "$disconnect"}}

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 200
    assert _sent_payloads(live_module) == [{"type": "chat_ended", "session_id": "session-123"}]


def test_disconnect_of_an_idle_agent_does_nothing(live_module: Any) -> None:
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-agent", "role": "agent", "session_id": live_module.IDLE}
    }
    event = {"requestContext": {"connectionId": "conn-agent", "routeKey": "$disconnect"}}

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 200
    live_module.fake_management_client.post_to_connection.assert_not_called()


# --- claim -------------------------------------------------------------


def test_claim_success_sends_history_notifies_customer_and_other_idle_agents(
    live_module: Any,
) -> None:
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {
            "connection_id": "conn-agent",
            "role": "agent",
            "session_id": live_module.IDLE,
            "staff_email": "a@example.com",
            "staff_name": "Alex",
        }
    }
    live_module.fake_messages_table.query.return_value = {
        "Items": [
            {
                "conversation_id": "session-123",
                "message_id": "2026-10-31T12:00:00.000000Z#00000000",
                "author": "customer",
                "parts": [{"type": "text", "text": "Hi"}],
                "created_at": "2026-10-31T12:00:00.000000Z",
            }
        ]
    }
    live_module.fake_dynamo_table.query.side_effect = [
        {
            "Items": [
                {"connection_id": "conn-agent-2", "role": "agent", "session_id": live_module.IDLE}
            ]
        },
        {
            "Items": [
                {"connection_id": "conn-cust", "role": "customer", "session_id": "session-123"}
            ]
        },
    ]
    event = {
        "requestContext": {"connectionId": "conn-agent", "routeKey": "claim"},
        "body": json.dumps({"session_id": "session-123"}),
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 200
    payloads = _sent_payloads(live_module)
    assert {
        "type": "history",
        "session_id": "session-123",
        "messages": [
            {
                "author": "customer",
                "parts": [{"type": "text", "text": "Hi"}],
                "agent_name": None,
                "created_at": "2026-10-31T12:00:00.000000Z",
            }
        ],
    } in payloads
    live = live_module.fake_conversations_table.update_item.call_args.kwargs
    assert live["ExpressionAttributeValues"][":agent_name"] == "Alex"
    assert {"type": "request_claimed", "session_id": "session-123"} in payloads
    assert {
        "type": "agent_joined",
        "session_id": "session-123",
        "agent_name": "Alex",
    } in payloads


def test_claim_lost_race_notifies_only_the_claiming_agent(live_module: Any) -> None:
    from botocore.exceptions import ClientError

    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-agent", "role": "agent", "session_id": live_module.IDLE}
    }
    live_module.fake_conversations_table.update_item.side_effect = ClientError(
        {"Error": {"Code": "ConditionalCheckFailedException", "Message": ""}}, "UpdateItem"
    )
    event = {
        "requestContext": {"connectionId": "conn-agent", "routeKey": "claim"},
        "body": json.dumps({"session_id": "session-123"}),
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 200
    assert _sent_payloads(live_module) == [{"type": "claim_failed", "session_id": "session-123"}]


def test_claim_from_a_non_agent_connection_returns_400(live_module: Any) -> None:
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-cust", "role": "customer", "session_id": "session-123"}
    }
    event = {
        "requestContext": {"connectionId": "conn-cust", "routeKey": "claim"},
        "body": json.dumps({"session_id": "session-123"}),
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 400


# --- message -------------------------------------------------------------


def test_message_from_customer_is_stored_and_routed_to_the_agent(
    live_module: Any,
) -> None:
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-cust", "role": "customer", "session_id": "session-123"}
    }
    live_module.fake_dynamo_table.query.return_value = {
        "Items": [{"connection_id": "conn-agent", "role": "agent", "session_id": "session-123"}]
    }
    event = {
        "requestContext": {"connectionId": "conn-cust", "routeKey": "message"},
        "body": json.dumps({"text": "Hello!"}),
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 200
    stored = live_module.fake_messages_table.put_item.call_args.kwargs["Item"]
    assert stored["author"] == "customer"
    assert stored["parts"] == [{"type": "text", "text": "Hello!"}]
    assert stored["channel"] == "web"
    assert _sent_payloads(live_module) == [
        {"type": "message", "session_id": "session-123", "role": "user", "text": "Hello!"}
    ]


def test_message_from_agent_is_stored_with_their_name_and_routed_to_the_customer(
    live_module: Any,
) -> None:
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {
            "connection_id": "conn-agent",
            "role": "agent",
            "session_id": "session-123",
            "staff_name": "Alex",
        }
    }
    live_module.fake_dynamo_table.query.return_value = {
        "Items": [{"connection_id": "conn-cust", "role": "customer", "session_id": "session-123"}]
    }
    event = {
        "requestContext": {"connectionId": "conn-agent", "routeKey": "message"},
        "body": json.dumps({"text": "How can I help?"}),
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 200
    stored = live_module.fake_messages_table.put_item.call_args.kwargs["Item"]
    assert stored["author"] == "agent"
    assert stored["agent_name"] == "Alex"
    assert _sent_payloads(live_module) == [
        {
            "type": "message",
            "session_id": "session-123",
            "role": "agent",
            "text": "How can I help?",
            "agent_name": "Alex",
        }
    ]


def test_message_with_empty_text_returns_400(live_module: Any) -> None:
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-cust", "role": "customer", "session_id": "session-123"}
    }
    event = {
        "requestContext": {"connectionId": "conn-cust", "routeKey": "message"},
        "body": json.dumps({"text": "   "}),
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 400


def test_message_from_an_idle_agent_returns_400(live_module: Any) -> None:
    # An agent connection with no claimed session yet - nowhere for a
    # message to go.
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-agent", "role": "agent", "session_id": live_module.IDLE}
    }
    event = {
        "requestContext": {"connectionId": "conn-agent", "routeKey": "message"},
        "body": json.dumps({"text": "hello?"}),
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 400


# --- endChat -------------------------------------------------------------


def test_end_chat_reverts_to_bot_notifies_customer_and_frees_the_agent(live_module: Any) -> None:
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-agent", "role": "agent", "session_id": "session-123"}
    }
    live_module.fake_dynamo_table.query.return_value = {
        "Items": [
            {"connection_id": "conn-agent", "role": "agent", "session_id": "session-123"},
            {"connection_id": "conn-cust", "role": "customer", "session_id": "session-123"},
        ]
    }
    event = {
        "requestContext": {"connectionId": "conn-agent", "routeKey": "endChat"},
        "body": json.dumps({"session_id": "session-123"}),
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 200
    mark_ended_calls = [
        c
        for c in live_module.fake_conversations_table.update_item.call_args_list
        if c.kwargs.get("ExpressionAttributeValues", {}).get(":bot") == "bot"
    ]
    assert len(mark_ended_calls) == 1
    freed_calls = [
        c
        for c in live_module.fake_dynamo_table.update_item.call_args_list
        if c.kwargs.get("ExpressionAttributeValues", {}).get(":session_id") == live_module.IDLE
    ]
    assert len(freed_calls) == 1
    assert _sent_payloads(live_module) == [{"type": "chat_ended", "session_id": "session-123"}]


def test_end_chat_from_a_non_agent_connection_returns_400(live_module: Any) -> None:
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-cust", "role": "customer", "session_id": "session-123"}
    }
    event = {
        "requestContext": {"connectionId": "conn-cust", "routeKey": "endChat"},
        "body": json.dumps({"session_id": "session-123"}),
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 400


# --- ping ------------------------------------------------------------------


def test_ping_returns_200(live_module: Any) -> None:
    event = {"requestContext": {"connectionId": "conn-1", "routeKey": "ping"}, "body": "{}"}

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 200


# --- unknown route / general error handling -------------------------------


def test_unknown_route_returns_400(live_module: Any) -> None:
    event = {"requestContext": {"connectionId": "conn-1", "routeKey": "$something-else"}}

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 400


def test_an_unexpected_exception_returns_500_not_a_crash(
    live_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(event: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("boom")

    monkeypatch.setitem(live_module._ROUTES, "message", _boom)
    event = {
        "requestContext": {"connectionId": "conn-1", "routeKey": "message"},
        "body": json.dumps({"text": "hi"}),
    }

    response = live_module.lambda_handler(event, None)

    assert response["statusCode"] == 500


# --- contact capture -----------------------------------------------------


def _contact_event(body: dict[str, Any]) -> dict[str, Any]:
    return {
        "requestContext": {"connectionId": "conn-1", "routeKey": "contact"},
        "body": json.dumps({"action": "contact", **body}),
    }


def _as_customer_connection(live_module: Any) -> None:
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-1", "role": "customer", "session_id": "session-123"}
    }


def test_contact_from_a_customer_is_stored(live_module: Any) -> None:
    _as_customer_connection(live_module)

    response = live_module.lambda_handler(
        _contact_event({"email": "Jo@Example.com", "phone": "07700 900123"}), None
    )

    assert response["statusCode"] == 200
    written = [
        c.kwargs
        for c in live_module.fake_conversations_table.update_item.call_args_list
        if "contact_email" in c.kwargs.get("UpdateExpression", "")
    ]
    assert len(written) == 1
    # Normalized server-side rather than trusted as sent - this route is
    # reachable by anything that can open the socket.
    assert written[0]["ExpressionAttributeValues"][":email"] == "jo@example.com"
    assert written[0]["ExpressionAttributeValues"][":phone"] == "07700 900123"


def test_an_agent_can_correct_it_and_is_recorded_as_the_source(live_module: Any) -> None:
    # Customers mistype their own email, they do it while asking for
    # help, and the agent is the one who can see it. Allowed, but never
    # anonymous: "corrected by Sam" is what makes it readable later.
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {
            "connection_id": "conn-1",
            "role": "agent",
            "session_id": "session-123",
            "staff_name": "Sam",
        }
    }

    response = live_module.lambda_handler(_contact_event({"email": "jo@example.com"}), None)

    assert response["statusCode"] == 200
    written = [
        c.kwargs
        for c in live_module.fake_conversations_table.update_item.call_args_list
        if "contact_email" in c.kwargs.get("UpdateExpression", "")
    ]
    assert written[0]["ExpressionAttributeValues"][":source"] == "Sam"


def test_a_customer_write_is_recorded_as_the_customer(live_module: Any) -> None:
    _as_customer_connection(live_module)

    live_module.lambda_handler(_contact_event({"email": "jo@example.com"}), None)

    written = [
        c.kwargs
        for c in live_module.fake_conversations_table.update_item.call_args_list
        if "contact_email" in c.kwargs.get("UpdateExpression", "")
    ]
    assert written[0]["ExpressionAttributeValues"][":source"] == "customer"


def test_contact_from_an_idle_agent_connection_is_refused(live_module: Any) -> None:
    # No session to attach it to - an agent watching the queue.
    live_module.fake_dynamo_table.get_item.return_value = {
        "Item": {"connection_id": "conn-1", "role": "agent", "session_id": live_module.IDLE}
    }

    response = live_module.lambda_handler(_contact_event({"email": "jo@example.com"}), None)

    assert response["statusCode"] == 400


@pytest.mark.parametrize(
    "body",
    [
        {"email": "not-an-email"},
        {"phone": "12"},
        {"email": "", "phone": ""},
        {},
        {"email": 12345},
        {"email": "a" * 250 + "@example.com"},
    ],
)
def test_contact_with_nothing_usable_is_refused(live_module: Any, body: dict[str, Any]) -> None:
    _as_customer_connection(live_module)

    response = live_module.lambda_handler(_contact_event(body), None)

    assert response["statusCode"] == 400


def test_an_empty_box_is_not_written_as_an_empty_value(live_module: Any) -> None:
    # The widget sends "" for whichever box was left blank. An empty
    # string is truthy enough to slip past the pattern checks (they are
    # guarded on the value being non-empty) and land in DynamoDB as a
    # real, empty value that reads as "they gave us a blank phone".
    _as_customer_connection(live_module)

    response = live_module.lambda_handler(
        _contact_event({"email": "jo@example.com", "phone": ""}), None
    )

    assert response["statusCode"] == 200
    written = [
        c.kwargs
        for c in live_module.fake_conversations_table.update_item.call_args_list
        if "contact_email" in c.kwargs.get("UpdateExpression", "")
    ]
    assert ":phone" not in written[0]["ExpressionAttributeValues"]
    assert "contact_phone" not in written[0]["UpdateExpression"]


def test_a_usable_phone_survives_an_unusable_email(live_module: Any) -> None:
    _as_customer_connection(live_module)

    response = live_module.lambda_handler(
        _contact_event({"email": "nonsense", "phone": "+44 (0)7700 900123"}), None
    )

    assert response["statusCode"] == 200
    written = [
        c.kwargs
        for c in live_module.fake_conversations_table.update_item.call_args_list
        if "contact_phone" in c.kwargs.get("UpdateExpression", "")
    ]
    assert written[0]["ExpressionAttributeValues"][":phone"] == "+44 (0)7700 900123"
    assert ":email" not in written[0]["ExpressionAttributeValues"]


def test_the_keep_active_ping_returns_without_touching_anything(live_module: Any) -> None:
    response = live_module.lambda_handler({"keep_active": True}, None)

    assert response == {"statusCode": 200}
    live_module.fake_dynamo_table.put_item.assert_not_called()
    live_module.fake_management_client.post_to_connection.assert_not_called()
