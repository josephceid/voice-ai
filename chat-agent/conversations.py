"""Conversations and their messages - the channel-neutral model every channel
writes to. websocket-service/ and web/ read and write the same items, so the
field names are a contract (see CLAUDE.md)."""

import logging
import os
import secrets
import time
from datetime import UTC, datetime
from decimal import Decimal
from functools import cache
from typing import Any

import boto3
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)

_TTL_SECONDS = 60 * 60 * 24 * 90

Part = dict[str, Any]


def now_iso() -> str:
    # The ...Z form, so timestamps compare correctly as strings.
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_message_id() -> str:
    """Sorts chronologically; the suffix separates two in the same microsecond."""
    return f"{now_iso()}#{secrets.token_hex(4)}"


class ConversationStore:
    def __init__(self, table_name: str) -> None:
        self.table = boto3.resource("dynamodb").Table(table_name)

    def create(self, conversation_id: str, channel: str) -> None:
        now = now_iso()
        try:
            self.table.put_item(
                Item={
                    "conversation_id": conversation_id,
                    "channel": channel,
                    "status": "bot",
                    "created_at": now,
                    "updated_at": now,
                    "expires_at": int(time.time()) + _TTL_SECONDS,
                },
                ConditionExpression="attribute_not_exists(conversation_id)",
            )
            logger.info("Created %s conversation %s", channel, conversation_id)
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise

    def get(self, conversation_id: str) -> dict[str, Any]:
        return self.table.get_item(Key={"conversation_id": conversation_id}).get("Item") or {}

    def record_message_at(self, conversation_id: str, at: str) -> None:
        self._update_if_exists(conversation_id, "SET last_message_at = :at", {":at": at})

    def record_storefront_email(self, conversation_id: str, email: str) -> None:
        """The signed-in customer's email - first write wins. A claim, not proof."""
        self._update_if_exists(
            conversation_id,
            "SET storefront_email = :email",
            {":email": email},
            extra_condition="attribute_not_exists(storefront_email)",
        )

    def record_contact_details(
        self, conversation_id: str, email: str | None, phone: str | None, source: str
    ) -> None:
        """What someone typed to be reached on - last write wins."""
        if email is None and phone is None:
            return
        updates = ["contact_source = :source"]
        values: dict[str, Any] = {":source": source}
        if email is not None:
            updates.append("contact_email = :email")
            values[":email"] = email
        if phone is not None:
            updates.append("contact_phone = :phone")
            values[":phone"] = phone
        self._update_if_exists(conversation_id, f"SET {', '.join(updates)}", values)

    def mark_contact_wanted(self, conversation_id: str) -> None:
        """The team has to come back to this customer."""
        self._update_if_exists(conversation_id, "SET contact_wanted_at = :now", {":now": now_iso()})

    def record_basket_added(self, conversation_id: str) -> None:
        self._update_if_exists(conversation_id, "SET basket_added_at = :now", {":now": now_iso()})

    def mark_pending(self, conversation_id: str) -> bool:
        try:
            self.table.update_item(
                Key={"conversation_id": conversation_id},
                UpdateExpression="SET #status = :pending, updated_at = :updated_at",
                ConditionExpression="attribute_exists(conversation_id) AND #status = :bot",
                ExpressionAttributeNames={"#status": "status"},
                ExpressionAttributeValues={
                    ":pending": "pending",
                    ":bot": "bot",
                    ":updated_at": now_iso(),
                },
            )
            return True
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise
            return False

    def _update_if_exists(
        self,
        conversation_id: str,
        update: str,
        values: dict[str, Any],
        extra_condition: str | None = None,
    ) -> None:
        # UpdateItem creates a missing item, which would leave one with no status.
        condition = "attribute_exists(conversation_id)"
        if extra_condition:
            condition = f"{condition} AND {extra_condition}"
        try:
            self.table.update_item(
                Key={"conversation_id": conversation_id},
                UpdateExpression=f"{update}, updated_at = :updated_at",
                ExpressionAttributeValues={**values, ":updated_at": now_iso()},
                ConditionExpression=condition,
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise


def needs_contact(conversation: dict[str, Any]) -> bool:
    """The team has to come back to this customer and has no way to."""
    if not conversation.get("contact_wanted_at"):
        return False
    return not any(
        conversation.get(key) for key in ("storefront_email", "contact_email", "contact_phone")
    )


class MessageStore:
    def __init__(self, table_name: str) -> None:
        self.table = boto3.resource("dynamodb").Table(table_name)

    def append(
        self, conversation_id: str, author: str, parts: list[Part], channel: str
    ) -> dict[str, Any]:
        message_id = new_message_id()
        item = {
            "conversation_id": conversation_id,
            "message_id": message_id,
            "author": author,
            "channel": channel,
            "parts": parts,
            "created_at": message_id.split("#", 1)[0],
            "expires_at": int(time.time()) + _TTL_SECONDS,
        }
        self.table.put_item(Item={**item, "parts": _to_dynamo(parts)})
        return item

    def list(self, conversation_id: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        kwargs: dict[str, Any] = {
            "KeyConditionExpression": Key("conversation_id").eq(conversation_id)
        }
        while True:
            response = self.table.query(**kwargs)
            items.extend(_from_dynamo(item) for item in response.get("Items", []))
            if "LastEvaluatedKey" not in response:
                return items
            kwargs["ExclusiveStartKey"] = response["LastEvaluatedKey"]


def message_text(message: dict[str, Any]) -> str:
    """The plain text of a message, ignoring cards."""
    return "\n".join(p["text"] for p in message.get("parts", []) if p.get("type") == "text")


@cache
def conversations() -> ConversationStore:
    return ConversationStore(os.environ["CONVERSATIONS_TABLE_NAME"])


@cache
def messages() -> MessageStore:
    return MessageStore(os.environ["MESSAGES_TABLE_NAME"])


def _to_dynamo(value: Any) -> Any:
    """Floats as Decimal - boto3's DynamoDB serializer rejects a float."""
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, dict):
        return {k: _to_dynamo(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_dynamo(v) for v in value]
    return value


def _from_dynamo(value: Any) -> Any:
    """Numbers back from Decimal, so a message can go straight into JSON."""
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, dict):
        return {k: _from_dynamo(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_dynamo(v) for v in value]
    return value
