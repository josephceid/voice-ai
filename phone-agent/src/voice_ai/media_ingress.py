"""Server side of Twilio Media Streams.

Twilio connects to this over the FastAPI WebSocket route in main.py, for
the duration of one call, after a `<Connect><Stream>` TwiML verb points at
it. Messages are JSON text frames; audio payloads are base64-encoded 8kHz
mono mu-law (audio/x-mulaw) - see
https://www.twilio.com/docs/voice/media-streams/websocket-messages.

Unlike the AudioSocket design this replaced, there's no separate listening
server here - FastAPI/uvicorn's own WebSocket routing is the ingress, so
this module is just the wire-protocol wrapper around one connection.
"""

from __future__ import annotations

import base64
from typing import Any

from fastapi import WebSocket


class TwilioMediaStreamConnection:
    """One call's Media Streams WebSocket connection. Passed to the call
    handler so it can read inbound events and write outbound audio without
    knowing anything about Twilio's wire protocol."""

    def __init__(self, websocket: WebSocket) -> None:
        self._ws = websocket
        self.stream_sid: str | None = None
        self.call_sid: str | None = None

    async def read_event(self) -> dict[str, Any]:
        return await self._ws.receive_json()

    async def write_audio(self, mulaw_payload: bytes) -> None:
        await self._ws.send_json(
            {
                "event": "media",
                "streamSid": self.stream_sid,
                "media": {"payload": base64.b64encode(mulaw_payload).decode("ascii")},
            }
        )

    async def clear(self) -> None:
        """Tells Twilio to immediately discard any audio it has buffered or
        is currently playing - this is how barge-in is implemented. There's
        no equivalent over raw RTP, which can only stop audio not yet
        sent."""
        await self._ws.send_json({"event": "clear", "streamSid": self.stream_sid})

    async def close(self, code: int = 1008) -> None:
        await self._ws.close(code=code)


def decode_inbound_media(event: dict[str, Any]) -> bytes:
    """Raw mu-law bytes from a `media` event's base64 payload."""
    return base64.b64decode(event["media"]["payload"])
