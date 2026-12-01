"""Conversations and their messages, persisted to DynamoDB (both tables are
defined in infra/infra/voice_infra_stack.py). The Strands chat
(strands/conversations.py) writes the same items, so field names, authors
and part types are a shared contract - see CLAUDE.md.
"""

import secrets
import time
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, cast

_TTL_SECONDS = 60 * 60 * 24 * 90

Part = dict[str, Any]


def now_iso() -> str:
    # One format for every writer: timestamps are compared as strings, and
    # mixing "...:00Z" with "...:00.123456Z" sorts wrongly within a second.
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class ConversationStore:
    def __init__(self, table_name: str, region: str) -> None:
        import boto3

        self._table = boto3.resource("dynamodb", region_name=region).Table(table_name)

    def get(self, conversation_id: str) -> dict[str, Any]:
        response = self._table.get_item(Key={"conversation_id": conversation_id})
        return cast("dict[str, Any]", response.get("Item") or {})

    def get_status(self, conversation_id: str) -> str:
        return cast("str", self.get(conversation_id).get("status", "bot"))

    def record_message_at(self, conversation_id: str, at: str) -> None:
        self._update_if_exists(conversation_id, "SET last_message_at = :at", {":at": at})

    def record_contact_details(
        self, conversation_id: str, email: str | None, phone: str | None, source: str
    ) -> None:
        """Store how to reach this customer.

        Separate fields from `storefront_email`, deliberately: that one is
        what Shopify says the signed-in customer's address is, these are
        what someone typed into a box. Last write wins, so a corrected typo
        replaces the first entry. `source` is "customer", or the staff name
        when an agent corrected it - whose word it is matters to whoever
        reads it later.
        """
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

    # --- Live agent handoff: status bot -> pending -> live -> bot ---------

    def mark_live(self, conversation_id: str, agent_email: str, agent_name: str) -> bool:
        """Conditional on "pending": two staff members accepting the same
        request at once - the first wins, everyone else gets False."""
        from botocore.exceptions import ClientError

        try:
            self._table.update_item(
                Key={"conversation_id": conversation_id},
                UpdateExpression=(
                    "SET #status = :live, agent_email = :agent_email, "
                    "agent_name = :agent_name, updated_at = :updated_at"
                ),
                ConditionExpression="#status = :pending",
                ExpressionAttributeNames={"#status": "status"},
                ExpressionAttributeValues={
                    ":live": "live",
                    ":pending": "pending",
                    ":agent_email": agent_email,
                    ":agent_name": agent_name,
                    ":updated_at": now_iso(),
                },
            )
            return True
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise
            return False

    def mark_ended(self, conversation_id: str) -> None:
        """Back to the bot, from an agent's "End chat" or a customer leaving.

        Keeps agent_name: the portal shows who handled a conversation."""
        self._update_if_exists(
            conversation_id,
            "SET #status = :bot",
            {":bot": "bot"},
            names={"#status": "status"},
        )

    def list_pending_ids(self) -> list[str]:
        """Every conversation waiting for an agent - sent to an agent when
        they connect, since the one-time "new_request" broadcast missed
        anyone who wasn't connected yet. A filtered Scan: fine at this
        table's size."""
        response = self._table.scan(
            FilterExpression="#status = :pending",
            ProjectionExpression="conversation_id",
            ExpressionAttributeNames={"#status": "status"},
            ExpressionAttributeValues={":pending": "pending"},
        )
        return [cast("str", item["conversation_id"]) for item in response.get("Items", [])]

    def _update_if_exists(
        self,
        conversation_id: str,
        update: str,
        values: dict[str, Any],
        names: dict[str, str] | None = None,
    ) -> None:
        # UpdateItem creates a missing item - a conversation with no status
        # or channel - so every update requires it to exist already.
        from botocore.exceptions import ClientError

        kwargs: dict[str, Any] = {
            "Key": {"conversation_id": conversation_id},
            "UpdateExpression": f"{update}, updated_at = :updated_at",
            "ExpressionAttributeValues": {**values, ":updated_at": now_iso()},
            "ConditionExpression": "attribute_exists(conversation_id)",
        }
        if names:
            kwargs["ExpressionAttributeNames"] = names
        try:
            self._table.update_item(**kwargs)
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise


class MessageStore:
    def __init__(self, table_name: str, region: str) -> None:
        import boto3

        self._table = boto3.resource("dynamodb", region_name=region).Table(table_name)

    def append(
        self,
        conversation_id: str,
        author: str,
        parts: list[Part],
        channel: str,
        agent_name: str | None = None,
    ) -> dict[str, Any]:
        created_at = now_iso()
        item: dict[str, Any] = {
            "conversation_id": conversation_id,
            # Sorts chronologically; the suffix separates two in one microsecond.
            "message_id": f"{created_at}#{secrets.token_hex(4)}",
            "author": author,
            "channel": channel,
            "parts": parts,
            "created_at": created_at,
            "expires_at": int(time.time()) + _TTL_SECONDS,
        }
        if agent_name:
            item["agent_name"] = agent_name
        self._table.put_item(Item={**item, "parts": _to_dynamo(parts)})
        return item

    def list(self, conversation_id: str) -> list[dict[str, Any]]:
        from boto3.dynamodb.conditions import Key

        items: list[dict[str, Any]] = []
        kwargs: dict[str, Any] = {
            "KeyConditionExpression": Key("conversation_id").eq(conversation_id)
        }
        while True:
            response = self._table.query(**kwargs)
            items.extend(_from_dynamo(item) for item in response.get("Items", []))
            if "LastEvaluatedKey" not in response:
                return items
            kwargs["ExclusiveStartKey"] = response["LastEvaluatedKey"]


def text_part(text: str) -> Part:
    return {"type": "text", "text": text}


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
