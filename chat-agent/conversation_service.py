"""What happens when a customer says something, on any channel.

Channel adapters (proxy.py for the web widget today) parse their own wire
format and call this. It stores the conversation and its messages, keeps the
bot out of a conversation a human has, and asks the agent for a reply.
Imports nothing from strands-agents, so the adapters' Lambdas stay small.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from contact import email_in_text
from conversations import Part, conversations, message_text, messages, needs_contact
from parts import text_part

logger = logging.getLogger(__name__)

_FALLBACK_REPLY = "Sorry, I'm having trouble answering right now. Please try again in a moment."

# (conversation_id, channel, message, trade_session) -> the bot message's parts
AskAgent = Callable[[str, str, str, bool], list[Part]]


@dataclass
class Reply:
    # None while a human has the conversation - the bot stays quiet.
    parts: list[Part] | None
    status: str
    needs_contact: bool


def handle_customer_message(
    conversation_id: str,
    channel: str,
    text: str,
    ask_agent: AskAgent,
    storefront_email: str | None = None,
    trade_session: bool = False,
) -> Reply:
    store = conversations()
    store.create(conversation_id, channel)
    if storefront_email is not None:
        store.record_storefront_email(conversation_id, storefront_email)

    conversation = store.get(conversation_id)
    history = messages().list(conversation_id)
    customer_message = messages().append(conversation_id, "customer", [text_part(text)], channel)
    store.record_message_at(conversation_id, customer_message["created_at"])

    status = conversation.get("status", "bot")
    if status != "bot":
        logger.info("Conversation %s is %s, not calling the agent", conversation_id, status)
        return Reply(parts=None, status=status, needs_contact=needs_contact(conversation))

    # Found in the customer's own words, never copied by the model.
    typed_email = email_in_text(text)
    if typed_email is not None:
        store.record_contact_details(conversation_id, typed_email, None, "chat message")

    note = _handback_note(history)
    try:
        parts = ask_agent(
            conversation_id, channel, f"{note}\n\n{text}" if note else text, trade_session
        )
    except Exception:  # noqa: BLE001
        logger.exception("Agent call failed for conversation %s", conversation_id)
        parts = [text_part(_FALLBACK_REPLY)]
    bot_message = messages().append(conversation_id, "bot", parts, channel)
    store.record_message_at(conversation_id, bot_message["created_at"])

    conversation = store.get(conversation_id)
    reply = Reply(
        parts=parts,
        status=conversation.get("status", "bot"),
        needs_contact=needs_contact(conversation),
    )
    logger.info(
        "Replied to conversation %s, status=%s needs_contact=%s",
        conversation_id,
        reply.status,
        reply.needs_contact,
    )
    return reply


def record_contact(
    conversation_id: str, channel: str, email: str | None, phone: str | None
) -> None:
    """Contact details the customer typed into a form."""
    conversations().create(conversation_id, channel)
    conversations().record_contact_details(conversation_id, email, phone, "customer")
    logger.info("Recorded contact details for conversation %s", conversation_id)


def record_basket_added(conversation_id: str, channel: str, text: str) -> None:
    """The storefront reporting a basket add - on the transcript for staff."""
    conversations().create(conversation_id, channel)
    messages().append(conversation_id, "storefront", [text_part(text)], channel)
    conversations().record_basket_added(conversation_id)
    logger.info("Recorded basket add for conversation %s", conversation_id)


def _handback_note(history: list[dict[str, Any]]) -> str | None:
    """What a team member and the customer said since the bot last replied."""
    last_bot = max((i for i, m in enumerate(history) if m["author"] == "bot"), default=-1)
    since = [m for m in history[last_bot + 1 :] if m["author"] in ("agent", "customer")]
    if not any(m["author"] == "agent" for m in since):
        return None
    lines = "\n".join(
        f"{'Team member' if m['author'] == 'agent' else 'Customer'}: {message_text(m)}"
        for m in since
    )
    return (
        "[The live chat with a team member has ended and the customer is back "
        f"with you. What was said:\n{lines}]"
    )
