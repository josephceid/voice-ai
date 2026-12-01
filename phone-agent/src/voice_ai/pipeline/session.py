"""Per-call session state, persisted to DynamoDB (call_id partition key,
TTL'd via `expires_at` - see infra/infra/voice_infra_stack.py)."""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Turn:
    role: str
    text: str
    at: float = field(default_factory=time.time)


# Constant partition-key value for the sessions table's "sessions-by-date"
# GSI (infra/infra/voice_infra_stack.py). Every session carries the same
# value so the portal can Query them all in started_at order rather than
# Scanning the table and sorting in memory. Changing this string orphans
# every row written before the change from that index, so don't - see the
# index's own comment for the sharding option if the write rate ever makes
# one partition a problem.
_LIST_PARTITION = "session"


class SessionStore:
    def __init__(self, table_name: str, region: str, ttl_seconds: int) -> None:
        import boto3

        self._table = boto3.resource("dynamodb", region_name=region).Table(table_name)
        self._ttl_seconds = ttl_seconds

    async def create_session(self, call_id: str, caller_number: str | None = None) -> None:
        now = time.time()
        item: dict[str, Any] = {
            "call_id": call_id,
            "status": "in_progress",
            "started_at": _iso(now),
            "expires_at": int(now) + self._ttl_seconds,
            "transcript": [],
            # Indexed, not displayed - see _LIST_PARTITION.
            "gsi_list_pk": _LIST_PARTITION,
        }
        if caller_number:
            item["caller_number"] = caller_number
        await asyncio.to_thread(self._table.put_item, Item=item)

    async def append_turn(self, call_id: str, turn: Turn) -> None:
        await asyncio.to_thread(
            self._table.update_item,
            Key={"call_id": call_id},
            UpdateExpression="SET transcript = list_append(transcript, :turn)",
            ExpressionAttributeValues={
                ":turn": [{"role": turn.role, "text": turn.text, "at": _iso(turn.at)}]
            },
        )

    async def end_session(self, call_id: str) -> None:
        await asyncio.to_thread(
            self._table.update_item,
            Key={"call_id": call_id},
            UpdateExpression="SET #s = :status, ended_at = :ended_at",
            ExpressionAttributeNames={"#s": "status"},
            ExpressionAttributeValues={":status": "completed", ":ended_at": _iso(time.time())},
        )

    def record_order_lookup_sync(self, call_id: str, order_number: str, outcome: str) -> None:
        """Plain sync boto3 call, deliberately NOT asyncio.to_thread-wrapped
        like this class's other methods: invoked from
        the session's tool-dispatch thread (pipeline/speech_to_speech.py) via
        pipeline/tools.py's _get_order_status, which is already off the
        asyncio event loop - same reasoning as CallbackStore.log_callback_request.
        `outcome` is OrderStatusResult.status (shipped/processing/not_found)."""
        self._table.update_item(
            Key={"call_id": call_id},
            UpdateExpression="SET order_number = :order_number, outcome = :outcome",
            ExpressionAttributeValues={":order_number": order_number, ":outcome": outcome},
        )

    def record_quote_sync(self, call_id: str) -> None:
        """Records that the caller was given a material quote, so the portal's
        Calls page can label the call instead of falling back to "Unknown
        order" - a quote call has no order number at all. Same sync-not-async
        reasoning as record_order_lookup_sync above (called from the tool
        thread).

        Conditional on there being no order_number yet, so a call that does
        both a quote and an order lookup keeps the order-status outcome: that
        one carries a real number the portal can display, which is strictly
        more informative than "Quote requested". The reverse order needs no
        condition - record_order_lookup_sync writes unconditionally and so
        overwrites a quote outcome set earlier in the same call."""
        from botocore.exceptions import ClientError

        try:
            self._table.update_item(
                Key={"call_id": call_id},
                UpdateExpression="SET outcome = :outcome",
                ConditionExpression="attribute_not_exists(order_number)",
                ExpressionAttributeValues={":outcome": "quote"},
            )
        except ClientError as exc:
            # The condition failing is the expected "an order lookup already
            # claimed this row" case, not an error - anything else is real.
            if exc.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise

    async def set_recording_key(self, call_id: str, recording_key: str) -> None:
        await asyncio.to_thread(
            self._table.update_item,
            Key={"call_id": call_id},
            UpdateExpression="SET recording_key = :recording_key",
            ExpressionAttributeValues={":recording_key": recording_key},
        )


def _iso(epoch_seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch_seconds))
