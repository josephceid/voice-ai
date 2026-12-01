import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import WebSocketDisconnect

import voice_ai.call_handler as call_handler_module
from voice_ai.call_handler import CallHandler, _is_connection_closed_error
from voice_ai.pipeline.speech_to_speech import (
    AssistantTranscript,
    AudioChunk,
    Interrupted,
    SessionClosed,
    UserTranscript,
)


@pytest.fixture(autouse=True)
def _fast_teardown():
    # Every test drives handle() through its finally block (all of them
    # send a "stop" event), which now includes a real asyncio.sleep and a
    # bounded asyncio.wait_for - see call_handler.py's own comments on
    # _TEARDOWN_GRACE_SECONDS/_PUMP_DRAIN_TIMEOUT_SECONDS for why they
    # exist. Patched down here so the suite stays fast; the specific
    # duration doesn't matter for what these tests check, only that some
    # grace period happens before the session is closed.
    with (
        patch.object(call_handler_module, "_TEARDOWN_GRACE_SECONDS", 0.02),
        patch.object(call_handler_module, "_PUMP_DRAIN_TIMEOUT_SECONDS", 0.3),
    ):
        yield


class FakeSession:
    """Stands in for a real Nova Sonic session: records the audio pushed
    into it and replays a scripted list of events back out."""

    def __init__(
        self,
        events: list[object],
        *,
        late_event: object | None = None,
        late_delay: float = 0.0,
    ) -> None:
        self._events = events
        # An event that only becomes available after `late_delay` seconds -
        # simulates a final model turn that's still in flight (over the
        # network) when Twilio's "stop" event arrives, the exact race
        # behind the real transcript-loss incident _TEARDOWN_GRACE_SECONDS
        # exists to cover. Not yielded until __aexit__ is actually called,
        # matching the real provider's own close()-produces-the-last-event
        # shape (see gemini_live.py's _receive()/close()).
        self._late_event = late_event
        self._late_delay = late_delay
        self._extra_events: list[object] = []
        self.sent_audio: list[bytes] = []
        self.entered = False
        self.exited = False
        # Held open after the scripted events run out, so tests that want
        # the pump to stay alive (like a real call) can do so.
        self.finish = asyncio.Event()

    async def __aenter__(self) -> "FakeSession":
        self.entered = True
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.exited = True
        if self._late_event is not None:
            await asyncio.sleep(self._late_delay)
            self._extra_events = [self._late_event, SessionClosed()]
        self.finish.set()

    async def send_audio(self, pcm: bytes) -> None:
        self.sent_audio.append(pcm)

    async def events(self):
        for event in self._events:
            yield event
        if not any(isinstance(e, SessionClosed) for e in self._events):
            await self.finish.wait()
            for event in self._extra_events:
                yield event


def _handler_with(session: FakeSession, token: str = "t") -> tuple[CallHandler, MagicMock]:
    session_store = MagicMock()
    session_store.create_session = AsyncMock()
    session_store.end_session = AsyncMock()
    session_store.append_turn = AsyncMock()
    speech = MagicMock()
    speech.session = MagicMock(return_value=session)
    return (
        CallHandler(
            speech_to_speech=speech,
            session_store=session_store,
            expected_token=token,
        ),
        session_store,
    )


def _start_event(token: str = "t") -> dict:
    return {
        "event": "start",
        "start": {
            "callSid": "CA123",
            "streamSid": "MZ123",
            "customParameters": {"token": token, "from": "+447700900123"},
        },
    }


def _connection(events: list[dict]) -> MagicMock:
    """A Twilio connection that replays `events` then blocks forever, the
    way a real WebSocket does between messages."""
    connection = MagicMock()
    connection.close = AsyncMock()
    connection.clear = AsyncMock()
    connection.write_audio = AsyncMock()
    remaining = list(events)

    async def read_event() -> dict:
        if remaining:
            return remaining.pop(0)
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")  # pragma: no cover

    connection.read_event = read_event
    return connection


@pytest.mark.asyncio
async def test_rejects_a_start_event_with_the_wrong_token() -> None:
    # The token can only be validated once the `start` event arrives (see
    # handle()'s comment for why it cannot happen before accept()) - this
    # locks in that a wrong token closes the connection and never creates
    # a session or opens a speech session.
    session = FakeSession([])
    handler, session_store = _handler_with(session, token="the-real-token")
    connection = _connection([_start_event(token="wrong")])

    await handler.handle(connection)

    connection.close.assert_awaited_once()
    session_store.create_session.assert_not_called()
    assert not session.entered


@pytest.mark.asyncio
async def test_rejects_a_start_event_missing_the_token_entirely() -> None:
    session = FakeSession([])
    handler, session_store = _handler_with(session, token="the-real-token")
    connection = _connection(
        [{"event": "start", "start": {"callSid": "CA123", "streamSid": "MZ123"}}]
    )

    await handler.handle(connection)

    connection.close.assert_awaited_once()
    session_store.create_session.assert_not_called()


@pytest.mark.asyncio
async def test_forwards_inbound_audio_as_pcm_and_records_the_call() -> None:
    session = FakeSession([SessionClosed()])
    handler, session_store = _handler_with(session)
    # 0xFF is mu-law silence; the handler must decode it to PCM before
    # forwarding, never pass mu-law straight through.
    connection = _connection(
        [
            _start_event(),
            {"event": "media", "media": {"payload": "//////////8="}},
            {"event": "stop"},
        ]
    )

    await handler.handle(connection)

    assert session.sent_audio, "inbound audio never reached the model"
    # 8 mu-law bytes -> 8 PCM samples -> 16 bytes.
    assert len(session.sent_audio[0]) == 16
    session_store.create_session.assert_awaited_once_with("CA123", caller_number="+447700900123")
    session_store.end_session.assert_awaited_once_with("CA123")
    assert session.exited


@pytest.mark.asyncio
async def test_writes_reply_audio_back_to_the_caller() -> None:
    session = FakeSession([AudioChunk(pcm=b"\x00\x00" * 8), SessionClosed()])
    handler, _ = _handler_with(session)
    connection = _connection([_start_event(), {"event": "stop"}])

    await handler.handle(connection)

    connection.write_audio.assert_awaited()
    # 16 bytes of PCM -> 8 mu-law bytes on the wire.
    assert len(connection.write_audio.await_args_list[0].args[0]) == 8


@pytest.mark.asyncio
async def test_barge_in_clears_twilio_playback_buffer() -> None:
    # The model stops generating on its own, but Nova Sonic runs faster
    # than real time, so audio it already sent is sitting in Twilio's
    # buffer. Without the clear, the caller keeps hearing the interrupted
    # reply for as long as that buffer lasts.
    session = FakeSession([Interrupted(), SessionClosed()])
    handler, _ = _handler_with(session)
    connection = _connection([_start_event(), {"event": "stop"}])

    await handler.handle(connection)

    connection.clear.assert_awaited_once()


@pytest.mark.asyncio
async def test_barge_in_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    # Regression test: this used to be completely silent here too (see
    # this call site's own comment) - a genuine barge-in and a garbled/
    # truncated reply were indistinguishable from the logs alone.
    session = FakeSession([Interrupted(), SessionClosed()])
    handler, _ = _handler_with(session)
    connection = _connection([_start_event(), {"event": "stop"}])

    with caplog.at_level(logging.INFO):
        await handler.handle(connection)

    assert any("Barge-in: clearing Twilio's playback buffer" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_both_sides_of_the_conversation_are_recorded() -> None:
    session = FakeSession(
        [
            AssistantTranscript(text="Thanks for calling Greenleaf Gardens."),
            UserTranscript(text="where is my order"),
            AssistantTranscript(text="Let me check that for you."),
            SessionClosed(),
        ]
    )
    handler, session_store = _handler_with(session)
    connection = _connection([_start_event(), {"event": "stop"}])

    await handler.handle(connection)

    turns = [
        (call.args[1].role, call.args[1].text) for call in session_store.append_turn.await_args_list
    ]
    assert turns == [
        ("assistant", "Thanks for calling Greenleaf Gardens."),
        ("user", "where is my order"),
        ("assistant", "Let me check that for you."),
    ]


@pytest.mark.asyncio
async def test_a_final_turn_still_in_flight_when_stop_arrives_is_not_lost() -> None:
    # Regression test for a real incident: a live call's transcript
    # stopped several seconds before the call actually ended - the caller
    # and the model both kept talking, none of it persisted. Root cause
    # was handle()'s finally block cancelling the pump BEFORE closing the
    # session, so anything the model was still saying when Twilio's
    # "stop" event arrived (here simulated by a `late_event` that only
    # becomes available once __aexit__ actually runs) never got a chance
    # to be drained. See call_handler.py's _TEARDOWN_GRACE_SECONDS/
    # _PUMP_DRAIN_TIMEOUT_SECONDS comments for the full reasoning.
    session = FakeSession(
        [AssistantTranscript(text="Thanks for calling Greenleaf Gardens.")],
        late_event=AssistantTranscript(text="No problem, I've logged that for the team."),
        late_delay=0.01,
    )
    handler, session_store = _handler_with(session)
    connection = _connection([_start_event(), {"event": "stop"}])

    await handler.handle(connection)

    turns = [call.args[1].text for call in session_store.append_turn.await_args_list]
    assert turns == [
        "Thanks for calling Greenleaf Gardens.",
        "No problem, I've logged that for the team.",
    ]


@pytest.mark.asyncio
async def test_teardown_does_not_hang_forever_if_the_pump_never_finishes() -> None:
    # The drain wait is bounded (_PUMP_DRAIN_TIMEOUT_SECONDS), not
    # indefinite - a provider bug could in principle leave the pump
    # running past session close (this project has already had one real
    # instance of a provider's event stream not behaving as documented -
    # see gemini_live.py's own module docstring). FakeSession here never
    # produces a SessionClosed at all, even after __aexit__, so without
    # the bound this test would hang.
    session = FakeSession([AssistantTranscript(text="Thanks for calling Greenleaf Gardens.")])
    handler, session_store = _handler_with(session)
    connection = _connection([_start_event(), {"event": "stop"}])

    await asyncio.wait_for(handler.handle(connection), timeout=2.0)

    session_store.end_session.assert_awaited_once_with("CA123")


@pytest.mark.asyncio
async def test_ends_the_call_when_the_pump_finishes_unexpectedly() -> None:
    # Regression test for a real incident on the previous pipeline: the
    # speech stream died mid-call and the WebSocket stayed open with the
    # caller talking into permanent silence, the session row stuck
    # "in_progress" forever and nothing in the logs. read_event() blocks
    # forever here (a caller still connected, sending no further
    # recognized event), so if this regresses the test hangs rather than
    # failing - hence the wait_for.
    session = FakeSession([SessionClosed(error=RuntimeError("stream died"))])
    handler, session_store = _handler_with(session)
    connection = _connection([_start_event()])

    await asyncio.wait_for(handler.handle(connection), timeout=5)

    session_store.end_session.assert_awaited_once_with("CA123")


@pytest.mark.asyncio
async def test_session_row_is_closed_even_if_the_speech_session_teardown_fails() -> None:
    # A failing teardown must never prevent the call being marked ended -
    # the caller has usually already hung up by then, so failures here are
    # expected rather than exceptional.
    session = FakeSession([SessionClosed()])
    handler, session_store = _handler_with(session)

    async def boom(*_: object) -> None:
        raise RuntimeError("stream already gone")

    session.__aexit__ = boom  # type: ignore[method-assign]
    connection = _connection([_start_event(), {"event": "stop"}])

    await handler.handle(connection)

    session_store.end_session.assert_awaited_once_with("CA123")


@pytest.mark.asyncio
async def test_a_caller_hanging_up_mid_reply_is_logged_as_normal(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = FakeSession([AudioChunk(pcm=b"\x00\x00"), SessionClosed()])
    handler, _ = _handler_with(session)
    connection = _connection([_start_event(), {"event": "stop"}])
    connection.write_audio = AsyncMock(side_effect=WebSocketDisconnect())

    with caplog.at_level(logging.INFO):
        await handler.handle(connection)

    records = [r for r in caplog.records if "Connection closed while writing" in r.message]
    assert records, "expected the hang-up to be logged"
    # INFO, not WARNING: a caller hanging up is normal, and logging it as a
    # fault made a real log trail read like a TTS problem when the caller
    # had simply left.
    assert records[0].levelno == logging.INFO


def test_is_connection_closed_error_recognizes_both_real_shapes() -> None:
    # Two distinct shapes, both seen on real calls where the caller hung up
    # mid-reply. There is no common base class, so the RuntimeError case is
    # matched on Starlette's own fixed message text.
    assert _is_connection_closed_error(WebSocketDisconnect())
    assert _is_connection_closed_error(
        RuntimeError('Cannot call "send" once a close message has been sent.')
    )
    assert not _is_connection_closed_error(RuntimeError("something else"))
    assert not _is_connection_closed_error(ValueError("unrelated"))
