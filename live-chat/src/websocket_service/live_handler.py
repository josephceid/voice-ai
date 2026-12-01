"""Lambda entry point for the live agent handoff's WebSocket API
(infra/infra/chat_stack.py's WebSocketApi). The Strands chat starts a
handoff (strands/tools/request_live_agent.py); this carries the live
conversation from then on.

Two independent kinds of connection share this one Lambda and one
connections table (connections.py): a customer's widget
(role=customer, unauthenticated, keyed by session_id - same trust model
as the Strands chat's own endpoint) and a portal "Live Chat" tab (role=agent, authenticated by
re-verifying the same session JWT web/lib/auth.ts already issues - there's
no second auth scheme to build or maintain here, "signed into the portal"
already means "allowed to act as an agent" in this app).

Routes ($connect/$disconnect are API Gateway's own reserved route names;
the others are chosen by this app and selected via `$request.body.action`
in chat_stack.py's route configuration):
    $connect     - a new WebSocket connection, customer or agent
    $disconnect  - a connection closed, cleanly or not
    getQueue     - an agent asking for the current pending-request queue
    message      - either side sending a chat message
    claim        - an agent accepting a pending request
    endChat      - an agent ending a live chat, reverting to the bot

conversations.py's status only ever advances in response to one of
these events, never a background sweep - there is no DynamoDB Streams/cron
anywhere in this codebase, and this feature deliberately doesn't add the
first one (see conversations.py's own comments on mark_live/mark_ended for
the reasoning).
"""

import json
import logging
from typing import Any

from websocket_service.config import LiveChatSettings
from websocket_service.connections import IDLE, ConnectionsStore
from websocket_service.contact import clean_email, clean_phone
from websocket_service.conversations import ConversationStore, MessageStore, text_part
from websocket_service.logging_utils import configure_logging, log_with_fields

logger = logging.getLogger(__name__)

configure_logging()
_settings = LiveChatSettings()
_connections = ConnectionsStore(
    table_name=_settings.chat_connections_table_name,
    region=_settings.aws_region,
    management_endpoint=_settings.chat_live_management_endpoint,
    ttl_seconds=_settings.chat_connection_ttl_seconds,
)
# The live chat protocol calls a conversation's id `session_id`; it is
# the conversation_id in both tables.
_conversations = ConversationStore(
    table_name=_settings.conversations_table_name, region=_settings.aws_region
)
_messages = MessageStore(table_name=_settings.messages_table_name, region=_settings.aws_region)


def _response(status_code: int, body: dict[str, Any] | None = None) -> dict[str, Any]:
    response: dict[str, Any] = {"statusCode": status_code}
    if body is not None:
        response["body"] = json.dumps(body)
    return response


def _verify_agent_token(token: str) -> dict[str, str] | None:
    """Verifies the portal's own session JWT (web/lib/auth.ts's
    signSessionCookie) - same secret, same HS256 algorithm - so a signed-in
    staff member's existing session cookie is all that's needed to connect
    as an agent. Returns {"email": ..., "name": ...} on success, None on
    any failure (expired, malformed, wrong signature) - deliberately not
    distinguished, matching verifySessionCookie's own "all treated the
    same, as not logged in" behaviour."""
    import boto3
    import jwt as pyjwt

    secrets_client = boto3.client("secretsmanager", region_name=_settings.aws_region)
    secret_value = secrets_client.get_secret_value(SecretId=_settings.portal_session_secret_arn)[
        "SecretString"
    ]
    try:
        payload = pyjwt.decode(token, secret_value, algorithms=["HS256"])
    except pyjwt.PyJWTError:
        return None
    email = payload.get("email")
    name = payload.get("name")
    if not isinstance(email, str) or not isinstance(name, str):
        return None
    return {"email": email, "name": name}


def _handle_connect(event: dict[str, Any]) -> dict[str, Any]:
    connection_id = event["requestContext"]["connectionId"]
    params = event.get("queryStringParameters") or {}
    role = params.get("role")

    if role == "customer":
        session_id = params.get("session_id")
        if not session_id:
            return _response(400)
        _connections.save_connection(connection_id, role="customer", session_id=session_id)
        return _response(200)

    if role == "agent":
        token = params.get("token")
        if not token:
            return _response(401)
        identity = _verify_agent_token(token)
        if identity is None:
            return _response(401)
        _connections.save_connection(
            connection_id,
            role="agent",
            session_id=IDLE,
            staff_email=identity["email"],
            staff_name=identity["name"],
        )
        return _response(200)

    return _response(400)


def _end_live_session(session_id: str, ended_by: str) -> None:
    """Reverts a "pending" or "live" session to "bot" and notifies whoever
    isn't the one who caused it - used from both an explicit endChat action
    and a disconnect that happens mid-handoff. `ended_by` is "customer" or
    "agent": the side that triggered this, so it's never notified of its
    own action (and, if it's the customer, was likely never connected
    anyway - they're the one who just left)."""
    _conversations.mark_ended(session_id)
    for connection in _connections.connections_for_session(session_id):
        if connection.get("role") == "agent":
            # Frees the agent's own connection back onto the idle queue so
            # they can accept a new request immediately, whether this was
            # their own explicit "End chat" or the customer disconnecting
            # on them.
            _connections.claim(connection["connection_id"], IDLE)
            if ended_by != "agent":
                _connections.post_to_connection(
                    connection["connection_id"],
                    {"type": "customer_left", "session_id": session_id},
                )
        elif connection.get("role") == "customer" and ended_by != "customer":
            _connections.post_to_connection(
                connection["connection_id"], {"type": "chat_ended", "session_id": session_id}
            )


def _handle_disconnect(event: dict[str, Any]) -> dict[str, Any]:
    connection_id = event["requestContext"]["connectionId"]
    connection = _connections.get_connection(connection_id)
    _connections.delete_connection(connection_id)
    if connection is None:
        return _response(200)

    role = connection.get("role")
    session_id = connection.get("session_id")
    if not session_id or session_id == IDLE or role not in ("customer", "agent"):
        # An agent connection that never claimed anything (or a malformed
        # row) - nothing to revert or notify.
        return _response(200)

    status = _conversations.get_status(session_id)
    if role == "customer" and status == "pending":
        # Self-cleaning queue: the customer left before anyone claimed
        # their request, so there's no reason to keep showing it to idle
        # agents. No expiry job needed - this event is the only signal
        # that matters.
        _conversations.mark_ended(session_id)
        _connections.broadcast(
            _connections.idle_agent_connections(),
            {"type": "request_withdrawn", "session_id": session_id},
        )
    elif status == "live":
        _end_live_session(session_id, ended_by=role)
    return _response(200)


def _handle_get_queue(event: dict[str, Any]) -> dict[str, Any]:
    """Sent once by the portal client right after its socket opens (not
    pushed from $connect itself - posting to a connection from inside its
    own $connect handler is a disputed pattern across real AWS examples,
    since the connection may not be considered fully established from the
    Management API's own point of view until $connect actually returns;
    a normal message route like this one, after the connection is
    unambiguously open, has none of that ambiguity - every other route
    here already relies on exactly this).

    Real gap this closes, not hypothetical: a customer's "new_request"
    broadcast (the Strands chat's request_live_agent) is a one-time push
    to whichever agent connections are idle *at that exact moment* - an
    agent whose connection wasn't open yet (the first time anyone opens
    the portal's Live Chat page, or a connection that happened to be
    reconnecting right then) had no way to ever learn about that request
    otherwise, since nothing else re-sends it.
    """
    connection_id = event["requestContext"]["connectionId"]
    connection = _connections.get_connection(connection_id)
    if connection is None or connection.get("role") != "agent":
        return _response(400)

    _connections.post_to_connection(
        connection_id,
        {"type": "queue_snapshot", "session_ids": _conversations.list_pending_ids()},
    )
    return _response(200)


def _handle_claim(event: dict[str, Any]) -> dict[str, Any]:
    connection_id = event["requestContext"]["connectionId"]
    body = json.loads(event.get("body") or "{}")
    session_id = body.get("session_id")
    connection = _connections.get_connection(connection_id)
    if not session_id or connection is None or connection.get("role") != "agent":
        return _response(400)

    agent_email = connection.get("staff_email", "")
    agent_name = connection.get("staff_name", "")
    if not _conversations.mark_live(session_id, agent_email=agent_email, agent_name=agent_name):
        # Lost the race - someone else already claimed it. Reply only to
        # this connection so their own queue UI can refresh; nothing else
        # about the world has changed from their action.
        _connections.post_to_connection(
            connection_id, {"type": "claim_failed", "session_id": session_id}
        )
        return _response(200)

    _connections.claim(connection_id, session_id)
    # Everything said so far - the bot conversation too, not just messages
    # since the handoff - so the agent starts with the whole context.
    history = [
        {
            "author": message["author"],
            "parts": message.get("parts", []),
            "agent_name": message.get("agent_name"),
            "created_at": message["created_at"],
        }
        for message in _messages.list(session_id)
    ]
    _connections.post_to_connection(
        connection_id, {"type": "history", "session_id": session_id, "messages": history}
    )
    for other in _connections.idle_agent_connections():
        _connections.post_to_connection(
            other["connection_id"], {"type": "request_claimed", "session_id": session_id}
        )
    for customer_connection in _connections.connections_for_session(session_id):
        if customer_connection.get("role") == "customer":
            _connections.post_to_connection(
                customer_connection["connection_id"],
                {"type": "agent_joined", "session_id": session_id, "agent_name": agent_name},
            )
    return _response(200)


def _handle_message(event: dict[str, Any]) -> dict[str, Any]:
    connection_id = event["requestContext"]["connectionId"]
    body = json.loads(event.get("body") or "{}")
    text = body.get("text")
    connection = _connections.get_connection(connection_id)
    if not isinstance(text, str) or not text.strip() or connection is None:
        return _response(400)

    session_id = connection.get("session_id")
    connection_role = connection.get("role")
    if not session_id or session_id == IDLE or connection_role not in ("customer", "agent"):
        return _response(400)

    # Stored under the conversation's own channel: a human taking over an
    # email conversation still replies by email. The Strands chat hands an
    # agent's messages back to the bot as context once the chat reverts.
    channel = _conversations.get(session_id).get("channel", "web")
    message = _messages.append(
        session_id,
        connection_role,
        [text_part(text)],
        channel,
        agent_name=connection.get("staff_name") if connection_role == "agent" else None,
    )
    _conversations.record_message_at(session_id, message["created_at"])
    # The frames keep the live chat protocol's own role names.
    turn_role = "user" if connection_role == "customer" else "agent"

    other_connection_role = "agent" if connection_role == "customer" else "customer"
    for other in _connections.connections_for_session(session_id):
        if other.get("role") == other_connection_role:
            _connections.post_to_connection(
                other["connection_id"],
                {
                    "type": "message",
                    "session_id": session_id,
                    "role": turn_role,
                    "text": text,
                    **(
                        {"agent_name": connection.get("staff_name")}
                        if turn_role == "agent" and connection.get("staff_name")
                        else {}
                    ),
                },
            )
    return _response(200)


def _handle_typing(event: dict[str, Any]) -> dict[str, Any]:
    connection_id = event["requestContext"]["connectionId"]
    body = json.loads(event.get("body") or "{}")
    connection = _connections.get_connection(connection_id)
    session_id = connection.get("session_id") if connection else None
    if connection is None or connection.get("role") != "agent" or not session_id:
        return _response(400)

    is_typing = bool(body.get("is_typing"))
    for other in _connections.connections_for_session(session_id):
        if other.get("role") == "customer":
            _connections.post_to_connection(
                other["connection_id"],
                {
                    "type": "typing",
                    "session_id": session_id,
                    "role": "agent",
                    "is_typing": is_typing,
                },
            )
    return _response(200)


# Re-validated here rather than trusting the widget - this endpoint is
# reachable by anything that can open the socket - with the same rules as
# the bot-mode contact form (contact.py).


def _handle_contact(event: dict[str, Any]) -> dict[str, Any]:
    """How to reach this customer - from the customer, or corrected by
    the agent handling them.

    Both sides may write it, and `contact_source` records which. An
    earlier version refused agents outright, on the grounds that an
    agent writing details on someone's behalf would be
    indistinguishable from the customer having given them - the concern
    was right, but refusing was the wrong answer to it. Customers
    mistype their own email, they do it while asking for help, and the
    person who can see the mistake is the agent. Recording the source
    keeps the provenance the refusal was protecting.
    """
    connection_id = event["requestContext"]["connectionId"]
    body = json.loads(event.get("body") or "{}")
    connection = _connections.get_connection(connection_id)
    session_id = connection.get("session_id") if connection else None
    role = connection.get("role") if connection else None
    if connection is None or role not in ("customer", "agent") or not session_id:
        return _response(400)
    if session_id == IDLE:
        return _response(400)
    # The staff name, not just "agent": "corrected by Sam" is what makes
    # this useful to whoever reads the case next week.
    source = "customer" if role == "customer" else (connection.get("staff_name") or "agent")

    # The widget sends "" for whichever box was left blank; both cleaners
    # return None for that rather than an empty value to store.
    email = clean_email(body.get("email"))
    phone = clean_phone(body.get("phone"))
    if not email and not phone:
        return _response(400)

    _conversations.record_contact_details(session_id, email, phone, source)
    # Push it to the OTHER party's connections, so an agent's panel fills
    # in while the customer types rather than on their next page load.
    # An agent's own correction is echoed back to them by their own
    # client, so it deliberately is not sent here.
    other_role = "agent" if role == "customer" else "customer"
    for other in _connections.connections_for_session(session_id):
        if other.get("role") == other_role:
            _connections.post_to_connection(
                other["connection_id"],
                {
                    "type": "contact_details",
                    "session_id": session_id,
                    "email": email,
                    "phone": phone,
                },
            )
    return _response(200)


def _handle_ping(event: dict[str, Any]) -> dict[str, Any]:
    """No-op the portal client sends periodically (LiveChatClient.tsx)
    purely to keep real traffic flowing on this connection. API Gateway's
    WebSocket APIs enforce a hard, non-configurable 10-minute idle
    timeout - an agent sitting on the queue between requests, with no
    messages and no claims for that long, would otherwise get silently
    disconnected mid-shift with nothing to reconnect it, and the customer-
    facing symptom is "no one available" even though a staff member has
    the portal open and believes they're online. Confirmed live: the
    connections table was empty and this exact route didn't exist yet."""
    return _response(200)


def _handle_end_chat(event: dict[str, Any]) -> dict[str, Any]:
    connection_id = event["requestContext"]["connectionId"]
    body = json.loads(event.get("body") or "{}")
    session_id = body.get("session_id")
    connection = _connections.get_connection(connection_id)
    if not session_id or connection is None or connection.get("role") != "agent":
        return _response(400)

    _end_live_session(session_id, ended_by="agent")
    return _response(200)


_ROUTES = {
    "$connect": _handle_connect,
    "$disconnect": _handle_disconnect,
    "getQueue": _handle_get_queue,
    "claim": _handle_claim,
    "message": _handle_message,
    "typing": _handle_typing,
    # Every key here also needs a matching route in
    # infra/infra/chat_stack.py's WebSocket API, or API Gateway drops the
    # frame before this Lambda runs - see that file's own comment.
    "contact": _handle_contact,
    "endChat": _handle_end_chat,
    "ping": _handle_ping,
}


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    # chat_stack.py's daily schedule, which exists only so the function is
    # invoked often enough never to go Inactive. Nothing else to do.
    if event.get("keep_active") is True:
        return {"statusCode": 200}
    route_key = event.get("requestContext", {}).get("routeKey", "$default")
    handler = _ROUTES.get(route_key)
    if handler is None:
        log_with_fields(logger, logging.WARNING, "Unknown WebSocket route", route_key=route_key)
        return _response(400)

    try:
        return handler(event)
    except Exception as exc:  # noqa: BLE001 - logged, never left to crash the connection
        log_with_fields(
            logger,
            logging.WARNING,
            "Live chat WebSocket handler failed",
            route_key=route_key,
            exception_type=type(exc).__name__,
            exception_str=str(exc),
        )
        return _response(500)
