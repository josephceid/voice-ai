import json
import logging
import os
import time
from functools import cache
from typing import Any, cast

import boto3
from strands import ToolContext, tool

from conversations import conversations

logger = logging.getLogger(__name__)


@tool(context=True)
def request_live_agent(tool_context: ToolContext) -> str:
    """Ask for a human team member to take over this chat."""
    conversation_id = tool_context.invocation_state["conversation_id"]
    channel = tool_context.invocation_state.get("channel", "web")
    logger.info("Live agent requested for conversation %s", conversation_id)
    try:
        idle_agents = _connections_store().idle_agent_connections()
    except Exception:  # noqa: BLE001
        logger.exception("Could not read idle agents for conversation %s", conversation_id)
        return _unavailable(conversation_id, channel, "lookup_failed")

    logger.info("Found %d idle agents for conversation %s", len(idle_agents), conversation_id)
    if not idle_agents:
        return _unavailable(conversation_id, channel, "no_agents")

    try:
        conversations().create(conversation_id, channel)
        if not conversations().mark_pending(conversation_id):
            logger.info("Conversation %s is already pending or live", conversation_id)
            return json.dumps({"connecting": True, "already_pending": True})
        # "session_id" is the live chat protocol's name for the conversation.
        _connections_store().broadcast(
            idle_agents, {"type": "new_request", "session_id": conversation_id}
        )
    except Exception:  # noqa: BLE001
        logger.exception("Could not start the handoff for conversation %s", conversation_id)
        return _unavailable(conversation_id, channel, "handoff_failed")

    logger.info("Handoff started for conversation %s", conversation_id)
    tool_context.agent.state.set("handoff_started", True)
    return json.dumps({"connecting": True})


def _unavailable(conversation_id: str, channel: str, reason: str) -> str:
    """No one can take the chat, so the team has to come back to the customer -
    which makes the widget ask how to reach them."""
    logger.info("No live agent for conversation %s: %s", conversation_id, reason)
    try:
        conversations().create(conversation_id, channel)
        conversations().mark_contact_wanted(conversation_id)
    except Exception:  # noqa: BLE001
        logger.exception("Could not mark contact wanted for conversation %s", conversation_id)
    return json.dumps({"connecting": False, "reason": reason})


IDLE = "__idle__"


class ConnectionsStore:
    def __init__(self, table_name: str, management_endpoint: str, ttl_seconds: int) -> None:
        self.table = boto3.resource("dynamodb").Table(table_name)
        self.management_client = (
            boto3.client("apigatewaymanagementapi", endpoint_url=management_endpoint)
            if management_endpoint
            else None
        )
        self.ttl_seconds = ttl_seconds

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
            "expires_at": int(time.time()) + self.ttl_seconds,
        }
        if staff_email:
            item["staff_email"] = staff_email
        if staff_name:
            item["staff_name"] = staff_name
        self.table.put_item(Item=item)

    def delete_connection(self, connection_id: str) -> None:
        self.table.delete_item(Key={"connection_id": connection_id})

    def get_connection(self, connection_id: str) -> dict[str, Any] | None:
        response = self.table.get_item(Key={"connection_id": connection_id})
        return cast("dict[str, Any] | None", response.get("Item"))

    def claim(self, connection_id: str, session_id: str) -> None:
        self.table.update_item(
            Key={"connection_id": connection_id},
            UpdateExpression="SET session_id = :session_id",
            ExpressionAttributeValues={":session_id": session_id},
        )

    def connections_for_session(self, session_id: str) -> list[dict[str, Any]]:
        response = self.table.query(
            IndexName="session_id-index",
            KeyConditionExpression="session_id = :session_id",
            ExpressionAttributeValues={":session_id": session_id},
        )
        return cast("list[dict[str, Any]]", response.get("Items", []))

    def idle_agent_connections(self) -> list[dict[str, Any]]:
        indexed = [c for c in self.connections_for_session(IDLE) if c.get("role") == "agent"]
        if indexed:
            return indexed

        logger.info("No idle agents in the index, falling back to a table scan")
        response = self.table.scan(
            FilterExpression="#role = :agent AND session_id = :idle",
            ExpressionAttributeNames={"#role": "role"},
            ExpressionAttributeValues={":agent": "agent", ":idle": IDLE},
        )
        items = response.get("Items", [])
        return cast("list[dict[str, Any]]", items) if isinstance(items, list) else []

    def post_to_connection(self, connection_id: str, payload: dict[str, Any]) -> bool:
        if self.management_client is None:
            logger.warning(
                "No WebSocket management endpoint, not sending %s to connection %s",
                payload.get("type"),
                connection_id,
            )
            return True

        from botocore.exceptions import ClientError

        try:
            self.management_client.post_to_connection(
                ConnectionId=connection_id, Data=json.dumps(payload).encode("utf-8")
            )
            logger.info("Sent %s to connection %s", payload.get("type"), connection_id)
            return True
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "GoneException":
                logger.warning("Connection %s is gone, removing stale row", connection_id)
                self.delete_connection(connection_id)
                return False
            raise

    def broadcast(self, connections: list[dict[str, Any]], payload: dict[str, Any]) -> None:
        logger.info("Broadcasting %s to %d connections", payload.get("type"), len(connections))
        for connection in connections:
            self.post_to_connection(connection["connection_id"], payload)


@cache
def _connections_store() -> ConnectionsStore:
    return ConnectionsStore(
        table_name=os.environ["CHAT_CONNECTIONS_TABLE_NAME"],
        management_endpoint=os.environ["CHAT_LIVE_MANAGEMENT_ENDPOINT"],
        ttl_seconds=60 * 60 * 24,
    )
