"""The web widget's channel adapter: its POST /chat in, parts out."""

import base64
import json
import logging
import os
import uuid
from typing import Any

import boto3

from contact import clean_email, clean_phone
from conversation_service import (
    handle_customer_message,
    record_basket_added,
    record_contact,
)
from conversations import Part

logger = logging.getLogger()
logger.setLevel(logging.INFO)

_CHANNEL = "web"
_MAX_MESSAGE_LENGTH = 2000
_MAX_EVENT_TEXT = 600

_agentcore = boto3.client("bedrock-agentcore")


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    body = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode()
    try:
        request = json.loads(body)
        # The widget calls it session_id; it is the conversation's id.
        conversation_id = str(uuid.UUID(request["session_id"]))
    except (ValueError, KeyError, TypeError):
        return _response(400, {"error": "a valid session_id is required"})

    if request.get("event") is not None:
        return _storefront_event(conversation_id, request)

    message = request.get("message")
    if not isinstance(message, str) or not message.strip():
        return _response(400, {"error": "message is required"})

    reply = handle_customer_message(
        conversation_id,
        _CHANNEL,
        message.strip()[:_MAX_MESSAGE_LENGTH],
        ask_agent=_ask_agent,
        storefront_email=clean_email(request.get("storefront_email")),
        # Exactly True: it only changes the agent's wording, never a price.
        trade_session=request.get("trade_session") is True,
    )
    return _response(
        200,
        {
            "message": {"parts": reply.parts} if reply.parts is not None else None,
            "handoff_status": reply.status,
            "needs_contact": reply.needs_contact,
        },
    )


def _storefront_event(conversation_id: str, request: dict[str, Any]) -> dict[str, Any]:
    kind = request.get("event")
    if kind == "contact":
        email, phone = clean_email(request.get("email")), clean_phone(request.get("phone"))
        if email is None and phone is None:
            return _response(400, {"error": "a usable email or phone is required"})
        record_contact(conversation_id, _CHANNEL, email, phone)
        return _response(200, {"recorded": True})

    if kind == "basket_added":
        text = request.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > _MAX_EVENT_TEXT:
            return _response(400, {"error": "event text is required"})
        record_basket_added(conversation_id, _CHANNEL, text.strip())
        return _response(200, {"recorded": True})

    return _response(400, {"error": "unknown event"})


def _ask_agent(conversation_id: str, channel: str, message: str, trade_session: bool) -> list[Part]:
    response = _agentcore.invoke_agent_runtime(
        agentRuntimeArn=os.environ["AGENT_RUNTIME_ARN"],
        runtimeSessionId=conversation_id,
        payload=json.dumps(
            {
                "message": message,
                "conversation_id": conversation_id,
                "channel": channel,
                "trade_session": trade_session,
            }
        ).encode(),
        contentType="application/json",
        accept="application/json",
    )
    return json.loads(response["response"].read())["parts"]


def _response(status: int, body: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }
