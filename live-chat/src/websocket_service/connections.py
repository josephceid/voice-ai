"""Tracks open WebSocket connections for the live agent handoff feature.

live_handler.py (the WebSocket Lambda) owns the full connect/disconnect/
message lifecycle. The Strands chat reads the same table (strands/tools/
request_live_agent.py) to find idle agents and nudge them when a new
request comes in. See infra/infra/chat_stack.py's connections
table for the schema this wraps - one row per open connection, a
`session_id-index` GSI doing double duty (routing a message to "the other
party in this session", and listing every currently-idle agent via the
IDLE sentinel below) so nothing here ever needs a table Scan.
"""

import json
import logging
import time
from typing import Any, cast

from websocket_service.logging_utils import log_with_fields

logger = logging.getLogger(__name__)

# Sentinel session_id for an agent connection that hasn't claimed a
# session yet (still watching the portal's queue). Not a real chat
# session id - those are UUIDs from storefront-widget/widget.js's
# crypto.randomUUID() - so this can never collide with one.
IDLE = "__idle__"


class ConnectionsStore:
    def __init__(
        self, table_name: str, region: str, management_endpoint: str, ttl_seconds: int
    ) -> None:
        import boto3

        self._table = boto3.resource("dynamodb", region_name=region).Table(table_name)
        # None in tests/local dev where no real WebSocket API exists yet -
        # post_to_connection below treats that as a no-op rather than
        # failing, since "there's no live infra to push to" isn't a bug in
        # any context that constructs this without a real endpoint.
        self._management_client = (
            boto3.client(
                "apigatewaymanagementapi", region_name=region, endpoint_url=management_endpoint
            )
            if management_endpoint
            else None
        )
        self._ttl_seconds = ttl_seconds

    def save_connection(
        self,
        connection_id: str,
        role: str,
        session_id: str,
        staff_email: str | None = None,
        staff_name: str | None = None,
    ) -> None:
        item: dict[str, Any] = {
            "connection_id": connection_id,
            "role": role,
            "session_id": session_id,
            "connected_at": int(time.time()),
            # TTL safety net only, not relied on for correctness - every
            # real connection is cleaned up explicitly on $disconnect.
            # This just bounds how long a row from an ungraceful
            # disconnect (browser crash, lost network) can linger.
            "expires_at": int(time.time()) + self._ttl_seconds,
        }
        if staff_email:
            item["staff_email"] = staff_email
        if staff_name:
            item["staff_name"] = staff_name
        self._table.put_item(Item=item)

    def delete_connection(self, connection_id: str) -> None:
        self._table.delete_item(Key={"connection_id": connection_id})

    def get_connection(self, connection_id: str) -> dict[str, Any] | None:
        response = self._table.get_item(Key={"connection_id": connection_id})
        return cast("dict[str, Any] | None", response.get("Item"))

    def claim(self, connection_id: str, session_id: str) -> None:
        # Moves an agent's connection row from IDLE to a real session id
        # once they've claimed a pending request - the session_id-index
        # GSI picks this up for free (it just reflects the attribute's
        # current value), no separate idle/claimed flag to keep in sync.
        self._table.update_item(
            Key={"connection_id": connection_id},
            UpdateExpression="SET session_id = :session_id",
            ExpressionAttributeValues={":session_id": session_id},
        )

    def connections_for_session(self, session_id: str) -> list[dict[str, Any]]:
        response = self._table.query(
            IndexName="session_id-index",
            KeyConditionExpression="session_id = :session_id",
            ExpressionAttributeValues={":session_id": session_id},
        )
        return cast("list[dict[str, Any]]", response.get("Items", []))

    def idle_agent_connections(self) -> list[dict[str, Any]]:
        indexed = [c for c in self.connections_for_session(IDLE) if c.get("role") == "agent"]
        if indexed:
            return indexed

        # The GSI is eventually consistent. After an agent ends a chat,
        # claim() has already written __idle__ to the base table, but the
        # GSI can briefly still show the old session id. A strongly
        # consistent fallback prevents a customer testing immediately
        # after End chat from being told that nobody is available.
        response = self._table.scan(
            ConsistentRead=True,
            # "#role", not "role": ROLE is a DynamoDB reserved word, and the
            # bare name failed validation on every call - found live, as a
            # callback logged "lookup_failed" where "no_agents" was true. A
            # MagicMock table accepts anything, so no unit test caught it.
            FilterExpression="#role = :agent AND session_id = :idle",
            ExpressionAttributeNames={"#role": "role"},
            ExpressionAttributeValues={":agent": "agent", ":idle": IDLE},
        )
        items = response.get("Items", [])
        return cast("list[dict[str, Any]]", items) if isinstance(items, list) else []

    def post_to_connection(self, connection_id: str, payload: dict[str, Any]) -> bool:
        """Pushes a JSON payload to one open connection. Returns False (and
        deletes the now-stale row) if the connection is gone - the standard
        API Gateway WebSocket pattern, since $disconnect isn't guaranteed to
        fire for every closed connection (a crashed tab, a dropped network).
        Returns True without doing anything if this store has no
        management_endpoint configured (see __init__) - a deliberate no-op
        for contexts with no real WebSocket API to push to, not a failure."""
        if self._management_client is None:
            return True

        from botocore.exceptions import ClientError

        try:
            self._management_client.post_to_connection(
                ConnectionId=connection_id, Data=json.dumps(payload).encode("utf-8")
            )
            return True
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "GoneException":
                log_with_fields(
                    logger,
                    logging.INFO,
                    "WebSocket connection gone, removing stale row",
                    connection_id=connection_id,
                )
                self.delete_connection(connection_id)
                return False
            raise

    def broadcast(self, connections: list[dict[str, Any]], payload: dict[str, Any]) -> None:
        for connection in connections:
            self.post_to_connection(connection["connection_id"], payload)
