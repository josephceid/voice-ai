"""Unit tests for the Gemini Live session's event handling.

Unlike test_speech_to_speech.py (which drives Nova Sonic's raw dict
events, captured from real live sessions), no live Gemini session has
been observed yet - there is no API key wired up for this spike (see
pipeline/gemini_live.py's own module docstring on what's grounded via SDK
introspection versus still unverified). These tests construct real
google-genai `types.*` objects (the actual pydantic models this project's
pinned SDK version ships, not hand-rolled dicts standing in for them) and
drive `_handle_message`/`_dispatch_tool` directly - the same "test against
the real shape" spirit as test_speech_to_speech.py, with real SDK types in
place of a real captured session.
"""

import asyncio
import json
import logging
import time
from unittest.mock import patch

import pytest
from google.genai import types

import voice_ai.pipeline.gemini_live as gemini_live_module
from voice_ai.pipeline.gemini_live import (
    GeminiLiveSpeechToSpeech,
    _GeminiLiveSession,
    _parse_pcm_rate,
)
from voice_ai.pipeline.speech_to_speech import (
    AssistantTranscript,
    AudioChunk,
    Interrupted,
    UserTranscript,
)
from voice_ai.pipeline.tool_spec import ToolSpec


def _session(tools: list[ToolSpec] | None = None) -> _GeminiLiveSession:
    session = GeminiLiveSpeechToSpeech(
        api_key="test-key",
        model_id="gemini-3.1-flash-live-preview",
        voice_name="Kore",
        language_code="en-GB",
        system_prompt="sys",
        greeting="Thanks for calling.",
        tools=tools or [],
    ).session("CAtest")
    assert isinstance(session, _GeminiLiveSession)
    return session


async def _drain(session: _GeminiLiveSession) -> list[object]:
    drained: list[object] = []
    while not session._events.empty():
        drained.append(session._events.get_nowait())
    return drained


def _server_content(**kwargs: object) -> types.LiveServerMessage:
    return types.LiveServerMessage(server_content=types.LiveServerContent(**kwargs))


def test_parse_pcm_rate_reads_the_rate_out_of_a_real_mime_type() -> None:
    assert _parse_pcm_rate("audio/pcm;rate=24000") == 24000
    assert _parse_pcm_rate("audio/pcm;rate=16000") == 16000


def test_parse_pcm_rate_returns_none_rather_than_guessing() -> None:
    # Never invent a number from a chunk that doesn't state one - see
    # _resample_out, which falls back to a documented default only when
    # this returns None.
    assert _parse_pcm_rate("audio/pcm") is None
    assert _parse_pcm_rate(None) is None
    assert _parse_pcm_rate("") is None


@pytest.mark.asyncio
async def test_interrupted_flag_becomes_an_interrupted_event() -> None:
    session = _session()

    await session._handle_message(_server_content(interrupted=True))

    assert Interrupted() in await _drain(session)


@pytest.mark.asyncio
async def test_barge_in_is_logged_with_how_much_was_pending(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Regression test: barge-in used to have no log line anywhere in this
    # pipeline (call_handler.py's own handling of it was silent too - see
    # that module's own comment), so a genuine interruption and a
    # garbled/truncated transcript were indistinguishable from the logs
    # alone. pending_chars lets the next occurrence show whether the
    # model had actually said something substantial yet.
    session = _session()
    session._pending_assistant = ["Thanks for calling", " Greenleaf Gardens"]

    with caplog.at_level(logging.INFO):
        await session._handle_message(_server_content(interrupted=True))

    records = [r for r in caplog.records if "Barge-in: caller interrupted" in r.message]
    assert len(records) == 1
    assert records[0].extra_fields["pending_chars"] == len("Thanks for calling Greenleaf Gardens")


@pytest.mark.asyncio
async def test_input_transcription_becomes_a_user_transcript() -> None:
    session = _session()

    await session._handle_message(
        _server_content(input_transcription=types.Transcription(text="where is my order"))
    )

    assert UserTranscript(text="where is my order") in await _drain(session)


@pytest.mark.asyncio
async def test_output_transcription_fragments_are_joined_and_flushed_on_turn_complete() -> None:
    # UNVERIFIED against a real session whether output_transcription
    # arrives as one chunk or several (see gemini_live.py's own module
    # docstring) - handled the same accumulate-then-flush way either way,
    # which this test locks in.
    session = _session()

    await session._handle_message(
        _server_content(output_transcription=types.Transcription(text="Thanks for calling "))
    )
    await session._handle_message(
        _server_content(output_transcription=types.Transcription(text="Greenleaf Gardens."))
    )
    assert await _drain(session) == []  # nothing flushed until turn_complete

    await session._handle_message(_server_content(turn_complete=True))

    assert AssistantTranscript(text="Thanks for calling Greenleaf Gardens.") in await _drain(
        session
    )


@pytest.mark.asyncio
async def test_output_transcription_fragments_are_logged_individually(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Regression test: a real incident produced a garbled persisted
    # transcript line ("...I can What would also log a request..."),
    # reading like two competing continuations got concatenated instead
    # of the second replacing the first. _pending_assistant.append()
    # assumes every fragment is purely additive - this locks in that each
    # raw fragment is logged as Gemini actually sent it, so a recurrence
    # is diagnosable from the fragments themselves rather than only the
    # mangled end result.
    session = _session()

    with caplog.at_level(logging.INFO):
        await session._handle_message(
            _server_content(output_transcription=types.Transcription(text="Thanks for calling "))
        )
        await session._handle_message(
            _server_content(output_transcription=types.Transcription(text="Greenleaf Gardens."))
        )
        await session._handle_message(_server_content(turn_complete=True))

    fragments = [
        r.extra_fields["text"]
        for r in caplog.records
        if "Assistant speech transcription fragment" in r.message
    ]
    assert fragments == ["Thanks for calling ", "Greenleaf Gardens."]

    turn_complete_records = [r for r in caplog.records if "Assistant turn complete" in r.message]
    assert len(turn_complete_records) == 1
    assert turn_complete_records[0].extra_fields["text"] == "Thanks for calling Greenleaf Gardens."
    assert turn_complete_records[0].extra_fields["fragment_count"] == 2


@pytest.mark.asyncio
async def test_turn_complete_with_no_spoken_text_flushes_nothing() -> None:
    session = _session()

    await session._handle_message(_server_content(turn_complete=True))

    assert await _drain(session) == []


@pytest.mark.asyncio
async def test_audio_part_becomes_a_resampled_8khz_audio_chunk() -> None:
    # Sends several chunks, not one, and checks the cumulative total - a
    # real streaming resampler (soxr.ResampleStream, not audioop.ratecv -
    # see gemini_live.py's own comment on why) has a fixed algorithmic
    # delay before its output catches up to the true ratio, so a single
    # isolated 0.1s chunk alone comes back noticeably short of 1/3 - that
    # held-back audio isn't lost, it appears in the next chunk(s), which
    # this locks in by checking several chunks' worth together instead.
    session = _session()
    # 24kHz, 16-bit, silent - 0.1s of audio, sent 5 times.
    pcm_24k = b"\x00\x00" * 2400

    for _ in range(5):
        await session._handle_message(
            _server_content(
                model_turn=types.Content(
                    parts=[
                        types.Part(
                            inline_data=types.Blob(data=pcm_24k, mime_type="audio/pcm;rate=24000")
                        )
                    ]
                )
            )
        )

    events = await _drain(session)
    assert len(events) == 5
    assert all(isinstance(event, AudioChunk) for event in events)
    total_samples = sum(len(event.pcm) // 2 for event in events)
    # 5 * 2400 = 12000 input samples at 24kHz -> 4000 at 8kHz exactly (1:3) -
    # allow for the streaming filter's own delay still catching up.
    assert 3400 <= total_samples <= 4000


@pytest.mark.asyncio
async def test_output_sample_rate_is_learned_once_and_reused() -> None:
    session = _session()
    pcm = b"\x00\x00" * 100

    await session._handle_message(
        _server_content(
            model_turn=types.Content(
                parts=[
                    types.Part(inline_data=types.Blob(data=pcm, mime_type="audio/pcm;rate=24000"))
                ]
            )
        )
    )
    assert session._output_sample_rate_hz == 24000

    # A later chunk with no mime_type at all still resamples correctly,
    # using the rate learned from the first one - not the fallback.
    await session._handle_message(
        _server_content(
            model_turn=types.Content(parts=[types.Part(inline_data=types.Blob(data=pcm))])
        )
    )
    assert session._output_sample_rate_hz == 24000


@pytest.mark.asyncio
async def test_send_audio_failure_is_logged_once_per_failure_spell(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Regression test for a real incident: send_audio used to swallow
    # every exception completely silently (`with suppress(Exception)`) -
    # a live call went totally silent after a caller's follow-up
    # question, no error anywhere in the logs, and this was the prime
    # suspect (never fully confirmed, but a genuine blind spot either
    # way). Locks in that a failure is now logged, and that it's logged
    # ONCE per failure spell rather than once per audio chunk (Twilio
    # sends audio roughly every 20ms - unconditional per-chunk logging
    # during a sustained outage would flood CloudWatch).
    session = _session()

    class _FailingThenRecoveringSession:
        def __init__(self) -> None:
            self.calls = 0

        async def send_realtime_input(self, **kwargs: object) -> None:
            self.calls += 1
            if self.calls in (1, 2, 4):
                raise RuntimeError("send failed")

    fake = _FailingThenRecoveringSession()
    session._gemini_session = fake

    with caplog.at_level(logging.WARNING):
        await session.send_audio(b"\x00\x00" * 160)  # call 1: fails, logs
        await session.send_audio(b"\x00\x00" * 160)  # call 2: fails, dedup'd
        await session.send_audio(b"\x00\x00" * 160)  # call 3: succeeds, resets
        await session.send_audio(b"\x00\x00" * 160)  # call 4: fails, logs again

    failures = [r for r in caplog.records if "Failed to send caller audio" in r.message]
    assert len(failures) == 2
    assert fake.calls == 4


@pytest.mark.asyncio
async def test_go_away_is_logged_and_does_not_close_the_session() -> None:
    # No reconnect logic exists for this yet (see gemini_live.py's own
    # module docstring on the 15-minute audio-session cap) - this just
    # confirms it doesn't crash or emit a spurious SessionClosed.
    session = _session()

    await session._handle_message(
        types.LiveServerMessage(go_away=types.LiveServerGoAway(time_left="10s"))
    )

    assert await _drain(session) == []


@pytest.mark.asyncio
async def test_receive_reenters_the_sdks_receive_generator_across_turns() -> None:
    # Regression test for a real incident (see gemini_live.py's own module
    # docstring, CallSid CA3dd1140c0a6b6baa15d760ae487f50bc): a real call
    # died silently right after the greeting, with no error logged
    # anywhere. Root cause: google-genai's session.receive() async
    # generator completes once a model turn finishes rather than staying
    # open for the whole session - _receive() only ever called it once, so
    # the greeting's turn_complete ended the generator and the whole
    # receive loop exited cleanly. This locks in that _receive() calls
    # receive() again for the next turn instead of stopping.
    session = _session()
    receive_call_count = 0
    turns = [
        [_server_content(turn_complete=True)],  # e.g. the greeting's own turn
        [
            _server_content(output_transcription=types.Transcription(text="hello again")),
            _server_content(turn_complete=True),
        ],
    ]

    async def _turn_messages(messages: list[types.LiveServerMessage]):
        for message in messages:
            yield message

    class _FakeGeminiSession:
        def receive(self):
            nonlocal receive_call_count
            receive_call_count += 1
            if turns:
                return _turn_messages(turns.pop(0))
            # Ends the test's _receive() call deterministically instead of
            # looping forever - _receive()'s own except Exception handler
            # catches this and closes the session, same as any real error.
            raise RuntimeError("test sentinel: no more turns")

    session._gemini_session = _FakeGeminiSession()

    await session._receive()

    assert receive_call_count == 3  # 2 real turns, then the call that ends the test
    assert AssistantTranscript(text="hello again") in await _drain(session)


@pytest.mark.asyncio
async def test_dispatch_tool_runs_the_matching_tool_and_records_its_result() -> None:
    calls = []

    def execute(args: dict, call_id: str) -> str:
        calls.append((args, call_id))
        return json.dumps({"status": "shipped"})

    tool = ToolSpec(
        name="get_order_status",
        description="",
        input_schema={},
        execute=execute,
    )
    session = _session([tool])
    sent = []

    class _FakeGeminiSession:
        async def send_tool_response(self, *, function_responses):
            sent.append(function_responses)

    session._gemini_session = _FakeGeminiSession()
    call = types.FunctionCall(id="call-1", name="get_order_status", args={"order_number": "1002"})

    await session._dispatch_tool(call)

    assert calls == [({"order_number": "1002"}, "CAtest")]
    assert sent[0][0].id == "call-1"
    assert sent[0][0].name == "get_order_status"
    assert sent[0][0].response == {"status": "shipped"}


@pytest.mark.asyncio
async def test_dispatch_tool_wraps_a_non_json_result_under_a_result_key() -> None:
    # search_knowledge_base returns plain prose, not JSON - the same real
    # incident that broke a Nova Sonic call before _as_json_object existed
    # (see gemini_live.py's own comment on _as_response_dict). Gemini's
    # FunctionResponse.response is typed as a dict, so this must never
    # send a bare string through.
    tool = ToolSpec(
        name="search_knowledge_base",
        description="",
        input_schema={},
        execute=lambda args, call_id: "Returns are accepted within 30 days.",
    )
    session = _session([tool])
    sent = []

    class _FakeGeminiSession:
        async def send_tool_response(self, *, function_responses):
            sent.append(function_responses)

    session._gemini_session = _FakeGeminiSession()
    call = types.FunctionCall(id="call-1", name="search_knowledge_base", args={"query": "returns"})

    await session._dispatch_tool(call)

    assert sent[0][0].response == {"result": "Returns are accepted within 30 days."}


@pytest.mark.asyncio
async def test_dispatch_tool_reports_an_unknown_tool_without_raising() -> None:
    session = _session([])
    sent = []

    class _FakeGeminiSession:
        async def send_tool_response(self, *, function_responses):
            sent.append(function_responses)

    session._gemini_session = _FakeGeminiSession()
    call = types.FunctionCall(id="call-1", name="not_a_real_tool", args={})

    await session._dispatch_tool(call)

    assert "unknown tool" in sent[0][0].response["error"]


@pytest.mark.asyncio
async def test_dispatch_tool_times_out_a_hung_tool_rather_than_waiting_forever() -> None:
    def hangs(args: dict, call_id: str) -> str:
        time.sleep(0.5)  # comfortably longer than the 0.05s timeout below
        return "{}"

    tool = ToolSpec(name="slow_tool", description="", input_schema={}, execute=hangs)
    session = _session([tool])
    sent = []

    class _FakeGeminiSession:
        async def send_tool_response(self, *, function_responses):
            sent.append(function_responses)

    session._gemini_session = _FakeGeminiSession()

    with patch.object(gemini_live_module, "_TOOL_TIMEOUT_SECONDS", 0.05):
        await session._dispatch_tool(types.FunctionCall(id="call-1", name="slow_tool", args={}))

    assert "timed out" in sent[0][0].response["error"]


@pytest.mark.asyncio
async def test_dispatch_tool_marks_a_terminal_tool_as_call_ended() -> None:
    tool = ToolSpec(
        name="end_call",
        description="",
        input_schema={},
        execute=lambda args, call_id: json.dumps({"ended": True}),
        terminal=True,
    )
    session = _session([tool])

    class _FakeGeminiSession:
        async def send_tool_response(self, *, function_responses):
            pass

    session._gemini_session = _FakeGeminiSession()
    assert session._call_ended is False

    await session._dispatch_tool(types.FunctionCall(id="call-1", name="end_call", args={}))

    assert session._call_ended is True


@pytest.mark.asyncio
async def test_tool_call_message_dispatches_without_blocking_handle_message() -> None:
    # _handle_message must not await the tool itself - it schedules a task
    # and returns immediately, the same reasoning as Nova Sonic's own tool
    # dispatch (a slow tool must never stall the receive loop).
    started = asyncio.Event()

    def slow(args: dict, call_id: str) -> str:
        return json.dumps({"ok": True})

    tool = ToolSpec(name="get_order_status", description="", input_schema={}, execute=slow)
    session = _session([tool])

    class _FakeGeminiSession:
        async def send_tool_response(self, *, function_responses):
            started.set()

    session._gemini_session = _FakeGeminiSession()
    message = types.LiveServerMessage(
        tool_call=types.LiveServerToolCall(
            function_calls=[types.FunctionCall(id="call-1", name="get_order_status", args={})]
        )
    )

    await session._handle_message(message)
    assert len(session._tool_tasks) == 1
    await asyncio.wait_for(started.wait(), timeout=1.0)
