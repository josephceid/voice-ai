"""An AI review of each finished storefront chat, for the staff portal.

Runs on a schedule (chat_stack.py's ChatReviewFunction), never inside a
customer's request: it reviews conversations that have gone quiet for
QUIET_MINUTES, so it judges what actually happened rather than a
conversation still in progress, and it never slows a reply down.

Why it exists: a case used to be summarised as "Quote requested" or
"General enquiry", classified by whichever tool happened to run, and
opened for every quote and every lookup miss - so the portal's queue was
a log of the bot's activity, and staff had to open each case to learn
anything. The review gives each conversation a one-line summary, a topic,
and a verdict on whether a person actually needs to act.

Two kinds of field, deliberately kept apart:

- JUDGEMENTS the model makes - summary, topic, outcome, whether a person
  is needed and why, priority, mood, next step. These are what a model is
  good at, and the portal labels them as the assistant's view.
- FACTS code works out - the quoted value (from the quote parts code
  itself built, never the model's prose), whether it went in the basket,
  how to reach the customer. A model asked for these would
  sometimes invent them, which this project has measured repeatedly.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic_settings import BaseSettings

from websocket_service.conversations import MessageStore
from websocket_service.logging_utils import configure_logging, log_with_fields

logger = logging.getLogger(__name__)

# How long a chat must have been quiet before it is reviewed - long
# enough that the customer has almost certainly finished.
QUIET_MINUTES = 10
# Bounded, so one run can never take longer than its Lambda timeout.
MAX_PER_RUN = 25

TOPICS = (
    "order_status",
    "delivery_problem",
    "damaged_or_missing",
    "returns_refund",
    "quote",
    "product_question",
    "installation",
    "trade_account",
    "complaint",
    "other",
)
OUTCOMES = ("answered", "quote_given", "handed_to_team", "unresolved", "abandoned")
PRIORITIES = ("low", "normal", "high")
MOODS = ("positive", "neutral", "negative")

_SYSTEM_PROMPT = """You review a finished chat between a customer and the Greenleaf Gardens \
website assistant (Greenleaf Gardens sells composite decking, cladding, fencing, balustrade, \
artificial grass and garden products in the UK). Staff read your review in their support \
portal to decide what needs a person. Call record_review once.

needs_human is TRUE only if a member of staff must act: the customer asked for a person; a \
question or problem was left unanswered; the assistant said the team would confirm or get back \
to them; there is a delivery, damage, missing-item, refund or complaint issue staff must handle; \
or the customer is clearly unhappy. It is FALSE when the assistant fully dealt with it - \
including when it gave a quote, which on its own is not a reason, and when the customer simply \
left after getting an answer.

Write the summary for a busy colleague: what the customer wanted and what happened, with \
products, sizes and order numbers where given. Never invent details the chat does not contain."""

_REVIEW_TOOL = {
    "toolSpec": {
        "name": "record_review",
        "description": "Record the review of this chat.",
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "One or two sentences, at most 200 characters.",
                    },
                    "topic": {"type": "string", "enum": list(TOPICS)},
                    "products": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Products discussed, as named in the chat. At most 5.",
                    },
                    "outcome": {"type": "string", "enum": list(OUTCOMES)},
                    "needs_human": {"type": "boolean"},
                    "needs_human_reason": {
                        "type": "string",
                        "description": "Why a person must act. Empty if needs_human is false.",
                    },
                    "priority": {"type": "string", "enum": list(PRIORITIES)},
                    "mood": {"type": "string", "enum": list(MOODS)},
                    "next_step": {
                        "type": "string",
                        "description": "What staff should do next, at most 120 characters. "
                        "Empty if nothing.",
                    },
                },
                "required": [
                    "summary",
                    "topic",
                    "outcome",
                    "needs_human",
                    "priority",
                    "mood",
                ],
            }
        },
    }
}


def _range_key(product: str) -> str:
    """The product line without its colour - the same rule as the widget's
    estimate (storefront-widget/src/estimate.ts's rangeKey): strip one
    trailing colour, bracketed or after a final " - ", but never a segment
    with a digit in it, so "... Board - 3.6m" keeps its length. Older
    quote blocks also carried Shopify's "- Default Title" for a
    single-variant product, which named one trim twice."""
    title = re.sub(r"\s*-\s*Default Title\s*$", "", product.strip())
    bracketed = re.search(r"\s*-?\s*\[[^\]]*\]\s*$", title)
    if bracketed:
        return title[: bracketed.start()].rstrip(" -").lower()
    head, sep, tail = title.rpartition(" - ")
    if sep and head and not re.search(r"\d", tail):
        return head.strip().lower()
    return title.lower()


def _parts(message: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    return [p for p in message.get("parts", []) if p.get("type") == kind]


def quoted_value_gbp(messages: list[dict[str, Any]]) -> float | None:
    """The retail value of what was quoted: each product LINE's latest
    quote, summed. A re-quote of the same line replaces it, as the widget's
    estimate does - a customer pricing 45m² in Brown and then 100m² in
    Black is comparing, not buying both (counted as both, a real chat came
    out at £8,817). From quote parts only, which code builds from the quote
    tool's own result; never from the model's prose."""
    latest: dict[str, float] = {}
    for message in messages:
        if message.get("author") != "bot":
            continue
        for quote in _parts(message, "quote"):
            try:
                latest[_range_key(str(quote["product"]))] = float(quote["total_gbp"])
            except (KeyError, TypeError, ValueError):
                continue
    return round(sum(latest.values()), 2) if latest else None


_SPEAKERS = {
    "customer": "Customer",
    "bot": "Assistant",
    "agent": "Staff",
    "storefront": "Storefront event",
}


def _readable(part: dict[str, Any]) -> str:
    kind = part.get("type")
    if kind == "text":
        return str(part.get("text", ""))
    if kind == "options":
        labels = ", ".join(str(o.get("label")) for o in part.get("options", []))
        return f"[Options offered: {labels}]"
    if kind == "quote":
        product = part.get("product")
        if part.get("variant"):
            product = f"{product} - {part['variant']}"
        return (
            f"[Quote shown: {part.get('quantity')} {part.get('unit')} of {product}, "
            f"£{part.get('total_gbp')}]"
        )
    if kind == "order_status":
        return f"[Order status card shown: order {part.get('order_number')}, {part.get('status')}]"
    return ""


def transcript_for_review(messages: list[dict[str, Any]]) -> str:
    """The chat as a person would read it: cards become a plain line."""
    lines = []
    for message in messages:
        text = "\n".join(r for r in (_readable(p) for p in message.get("parts", [])) if r)
        text = re.sub(r"\n{2,}", "\n", text).strip()
        if text:
            lines.append(f"{_SPEAKERS.get(str(message.get('author')), 'Unknown')}: {text}")
    return "\n".join(lines)


def _choice(value: object, allowed: tuple[str, ...], default: str) -> str:
    return value if isinstance(value, str) and value in allowed else default


def _text(value: object, limit: int) -> str:
    return value.strip()[:limit] if isinstance(value, str) else ""


def parse_review(tool_input: dict[str, Any]) -> dict[str, Any]:
    """The model's review, held to its schema: an unknown enum value falls
    back to a safe default rather than reaching the portal."""
    products = tool_input.get("products")
    needs_human = tool_input.get("needs_human") is True
    return {
        "summary": _text(tool_input.get("summary"), 240),
        "topic": _choice(tool_input.get("topic"), TOPICS, "other"),
        "products": [_text(p, 80) for p in products if _text(p, 80)][:5]
        if isinstance(products, list)
        else [],
        "outcome": _choice(tool_input.get("outcome"), OUTCOMES, "unresolved"),
        "needs_human": needs_human,
        "needs_human_reason": _text(tool_input.get("needs_human_reason"), 200)
        if needs_human
        else "",
        "priority": _choice(tool_input.get("priority"), PRIORITIES, "normal"),
        "mood": _choice(tool_input.get("mood"), MOODS, "neutral"),
        "next_step": _text(tool_input.get("next_step"), 140),
    }


def review_messages(client: Any, model_id: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    """One forced tool call: the model has to answer in record_review's
    shape, not in prose."""
    response = client.converse(
        modelId=model_id,
        system=[{"text": _SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": transcript_for_review(messages)}]}],
        toolConfig={"tools": [_REVIEW_TOOL], "toolChoice": {"tool": {"name": "record_review"}}},
        inferenceConfig={"maxTokens": 600},
    )
    for block in response["output"]["message"]["content"]:
        if "toolUse" in block:
            return parse_review(block["toolUse"].get("input") or {})
    raise ValueError("the model did not call record_review")


def _stamp(moment: datetime) -> str:
    """The stores' own timestamp format (conversations.py's now_iso).
    These are compared as STRINGS, which only orders correctly in one
    format: datetime.isoformat()'s "...02.16+00:00" sorts before
    "...02.000000Z" for the same second."""
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def is_due(item: dict[str, Any], now: datetime) -> bool:
    """Quiet for QUIET_MINUTES, changed since its last review, and not with
    a live agent right now. Whether the customer said anything is checked
    once its messages are loaded."""
    updated_at = item.get("updated_at")
    if not isinstance(updated_at, str):
        return False
    if updated_at > _stamp(now - timedelta(minutes=QUIET_MINUTES)):
        return False
    reviewed_at = item.get("reviewed_at")
    if isinstance(reviewed_at, str) and reviewed_at >= updated_at:
        return False
    return item.get("status") not in ("pending", "live")


class ReviewSettings(BaseSettings):
    aws_region: str = "eu-west-2"
    conversations_table_name: str = "voice-ai-conversations-dev"
    messages_table_name: str = "voice-ai-messages-dev"
    bedrock_model_id: str = "eu.anthropic.claude-sonnet-5"
    bedrock_region: str = "eu-west-2"


def run_reviews(
    conversations: Any, messages: MessageStore, client: Any, model_id: str, now: datetime
) -> int:
    """Review every due conversation, up to MAX_PER_RUN. A failure on one
    is logged and skipped - it is retried on the next run."""
    cutoff = _stamp(now - timedelta(minutes=QUIET_MINUTES))
    scan_kwargs: dict[str, Any] = {
        # A Scan is fine at this table's size (one item per conversation,
        # TTL'd at 90 days); a GSI on a "needs review" flag is the move if
        # it grows.
        "FilterExpression": "updated_at < :cutoff AND "
        "(attribute_not_exists(reviewed_at) OR reviewed_at < updated_at)",
        "ExpressionAttributeValues": {":cutoff": cutoff},
    }
    reviewed = 0
    while reviewed < MAX_PER_RUN:
        page = conversations.scan(**scan_kwargs)
        for item in page.get("Items", []):
            if reviewed >= MAX_PER_RUN:
                break
            if not is_due(item, now):
                continue
            conversation_id = item["conversation_id"]
            history = messages.list(conversation_id)
            if not any(m.get("author") == "customer" for m in history):
                continue
            try:
                review = review_messages(client, model_id, history)
            except Exception as exc:  # noqa: BLE001 - one bad conversation must not stop the rest
                log_with_fields(
                    logger,
                    logging.WARNING,
                    "Chat review failed",
                    conversation_id=conversation_id,
                    exception_type=type(exc).__name__,
                    exception_str=str(exc),
                )
                continue
            value = quoted_value_gbp(history)
            if value is not None:
                review["quoted_value_gbp"] = str(value)
            # updated_at is NOT touched: the review is about the
            # conversation, and bumping it would make it look changed and
            # due again on the next run.
            conversations.update_item(
                Key={"conversation_id": conversation_id},
                UpdateExpression="SET review = :review, reviewed_at = :at",
                ExpressionAttributeValues={":review": review, ":at": _stamp(now)},
            )
            reviewed += 1
        if "LastEvaluatedKey" not in page:
            break
        scan_kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]
    return reviewed


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    import boto3

    configure_logging()
    settings = ReviewSettings()
    conversations = boto3.resource("dynamodb", region_name=settings.aws_region).Table(
        settings.conversations_table_name
    )
    messages = MessageStore(settings.messages_table_name, settings.aws_region)
    client = boto3.client("bedrock-runtime", region_name=settings.bedrock_region)
    started = time.monotonic()
    count = run_reviews(
        conversations, messages, client, settings.bedrock_model_id, datetime.now(UTC)
    )
    log_with_fields(
        logger,
        logging.INFO,
        "Chat reviews finished",
        reviewed=count,
        duration_ms=round((time.monotonic() - started) * 1000),
    )
    return {"reviewed": count}
