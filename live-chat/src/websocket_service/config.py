"""Settings for the live-handoff WebSocket Lambda (live_handler.py)."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class LiveChatSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="")

    aws_region: str = "eu-west-2"
    environment: str = "dev"

    conversations_table_name: str = "voice-ai-conversations-dev"
    messages_table_name: str = "voice-ai-messages-dev"
    chat_connections_table_name: str = "voice-ai-chat-connections-dev"
    # A safety net for a connection that never sends $disconnect (crashed
    # tab, dropped network), not a real session length.
    chat_connection_ttl_seconds: int = 60 * 60 * 24

    # Required: this Lambda IS the WebSocket API's backend.
    chat_live_management_endpoint: str
    # Required: verifies an agent connection's `token` query param as the
    # portal's own session JWT (web/lib/auth.ts).
    portal_session_secret_arn: str
