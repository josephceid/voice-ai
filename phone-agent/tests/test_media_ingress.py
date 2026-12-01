import base64
from unittest.mock import AsyncMock, MagicMock

import pytest

from voice_ai.media_ingress import TwilioMediaStreamConnection, decode_inbound_media


def _fake_websocket() -> MagicMock:
    ws = MagicMock()
    ws.receive_json = AsyncMock()
    ws.send_json = AsyncMock()
    return ws


@pytest.mark.asyncio
async def test_read_event_returns_the_raw_json_message() -> None:
    ws = _fake_websocket()
    ws.receive_json.return_value = {"event": "start", "start": {"callSid": "CA123"}}
    connection = TwilioMediaStreamConnection(ws)

    event = await connection.read_event()

    assert event == {"event": "start", "start": {"callSid": "CA123"}}


@pytest.mark.asyncio
async def test_write_audio_sends_a_base64_encoded_media_event() -> None:
    ws = _fake_websocket()
    connection = TwilioMediaStreamConnection(ws)
    connection.stream_sid = "MZ123"

    await connection.write_audio(b"\x01\x02\x03")

    ws.send_json.assert_awaited_once_with(
        {
            "event": "media",
            "streamSid": "MZ123",
            "media": {"payload": base64.b64encode(b"\x01\x02\x03").decode("ascii")},
        }
    )


@pytest.mark.asyncio
async def test_clear_sends_a_clear_event_for_the_current_stream() -> None:
    ws = _fake_websocket()
    connection = TwilioMediaStreamConnection(ws)
    connection.stream_sid = "MZ123"

    await connection.clear()

    ws.send_json.assert_awaited_once_with({"event": "clear", "streamSid": "MZ123"})


def test_decode_inbound_media_extracts_and_decodes_the_base64_payload() -> None:
    event = {"event": "media", "media": {"payload": base64.b64encode(b"\xff\x00\x7f").decode()}}

    assert decode_inbound_media(event) == b"\xff\x00\x7f"
