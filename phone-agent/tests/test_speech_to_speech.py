"""Unit tests for the Nova Sonic session's event handling.

These drive `_handle_event` directly with the exact event shapes the real
service was observed to send (captured by dumping every raw event on live
sessions during the migration), rather than mocking the SDK - the event
protocol is the part with the behaviour worth pinning down, and several of
these shapes differ from the published documentation.
"""

import asyncio
import base64
import json
import time
from unittest.mock import patch

import pytest

from voice_ai.pipeline.speech_to_speech import (
    _MAX_IDENTICAL_TOOL_CALLS,
    _MAX_SPOKEN_SENTENCES_PER_REPLY,
    _MAX_UNSPOKEN_VALUE_REFUSALS,
    AssistantTranscript,
    AudioChunk,
    Interrupted,
    NovaSonicSpeechToSpeech,
    SessionClosed,
    UserTranscript,
    _normalize,
    _promises_a_lookup,
    _spell_out,
    _spoken_identifier_candidates,
)
from voice_ai.pipeline.tool_spec import ToolSpec


def _session(tools: list[ToolSpec] | None = None):
    return NovaSonicSpeechToSpeech(
        region="eu-north-1",
        model_id="amazon.nova-2-sonic-v1:0",
        voice_id="amy",
        system_prompt="sys",
        greeting="Thanks for calling.",
        tools=tools or [],
    ).session("CAtest")


def _text_block(role: str, stage: str, content: str) -> list[dict]:
    return [
        {
            "contentStart": {
                "type": "TEXT",
                "role": role,
                "additionalModelFields": json.dumps({"generationStage": stage}),
            }
        },
        {"textOutput": {"content": content}},
    ]


def _audio_block(content_b64: str) -> list[dict]:
    return [
        {"contentStart": {"type": "AUDIO", "role": "ASSISTANT"}},
        {"audioOutput": {"content": content_b64}},
    ]


async def _feed(session, events: list[dict]) -> list[object]:
    for event in events:
        await session._handle_event(event)
    drained: list[object] = []
    while not session._events.empty():
        drained.append(session._events.get_nowait())
    return drained


# AAAA... base64-decodes to zero bytes of PCM; content is irrelevant here.
_SILENT_PCM_B64 = "AAAAAAAAAAA="


@pytest.mark.asyncio
async def test_user_transcript_is_emitted() -> None:
    session = _session()
    out = await _feed(session, _text_block("USER", "FINAL", "where is my order"))
    assert out == [UserTranscript(text="where is my order")]


@pytest.mark.asyncio
async def test_assistant_fragments_are_joined_into_one_turn() -> None:
    # The model splits a reply across several textOutput fragments; the
    # stored transcript wants one assistant turn, not one row per fragment.
    session = _session()
    events = [
        *_text_block("ASSISTANT", "SPECULATIVE", "Thanks for calling Greenleaf Gardens."),
        *_text_block("ASSISTANT", "SPECULATIVE", "How can I help you today?"),
        {"contentEnd": {"type": "AUDIO", "stopReason": "END_TURN"}},
    ]
    out = await _feed(session, events)
    assert out == [
        AssistantTranscript(text="Thanks for calling Greenleaf Gardens. How can I help you today?")
    ]


@pytest.mark.asyncio
async def test_final_assistant_blocks_are_ignored_so_text_is_not_duplicated() -> None:
    # Real, observed behaviour: the model re-sends text it already spoke in
    # a FINAL block, several turns later. Accumulating those duplicated the
    # whole greeting into a later turn's transcript.
    session = _session()
    events = [
        *_text_block("ASSISTANT", "SPECULATIVE", "Your order has shipped."),
        {"contentEnd": {"type": "AUDIO", "stopReason": "END_TURN"}},
        *_text_block("ASSISTANT", "FINAL", "Your order has shipped."),
        *_text_block("ASSISTANT", "SPECULATIVE", "Anything else?"),
        {"contentEnd": {"type": "AUDIO", "stopReason": "END_TURN"}},
    ]
    out = await _feed(session, events)
    assert out == [
        AssistantTranscript(text="Your order has shipped."),
        AssistantTranscript(text="Anything else?"),
    ]


@pytest.mark.asyncio
async def test_barge_in_is_detected_from_the_interrupted_control_payload() -> None:
    # The documented shape (a contentEnd on the AUDIO block with
    # stopReason INTERRUPTED) is NOT what the service actually sends.
    # What arrives is an ASSISTANT text block whose entire content is
    # `{ "interrupted" : true }` - keying off the documented shape alone
    # meant barge-in was never detected at all.
    session = _session()
    out = await _feed(session, _text_block("ASSISTANT", "FINAL", '{ "interrupted" : true }'))
    assert out == [Interrupted()]


@pytest.mark.asyncio
async def test_the_interruption_payload_is_never_stored_as_reply_text() -> None:
    session = _session()
    out = await _feed(
        session,
        [
            *_text_block("ASSISTANT", "SPECULATIVE", "Your order has"),
            *_text_block("ASSISTANT", "FINAL", '{ "interrupted" : true }'),
        ],
    )
    assert Interrupted() in out
    assert all(not (isinstance(e, AssistantTranscript) and "interrupted" in e.text) for e in out)


@pytest.mark.asyncio
async def test_audio_beyond_the_sentence_cap_is_dropped() -> None:
    # The successor to the old _MAX_SPOKEN_SENTENCES_PER_REPLY. Prompt
    # wording alone failed to hold reply length across three models, and a
    # real Nova Sonic session produced a rambling five-sentence 29.8s
    # reply during migration testing.
    session = _session()
    events: list[dict] = []
    for _ in range(_MAX_SPOKEN_SENTENCES_PER_REPLY + 2):
        events.extend(_audio_block(_SILENT_PCM_B64))
    out = await _feed(session, events)
    assert sum(isinstance(e, AudioChunk) for e in out) == _MAX_SPOKEN_SENTENCES_PER_REPLY


@pytest.mark.asyncio
async def test_the_sentence_cap_resets_on_the_next_turn() -> None:
    session = _session()
    events: list[dict] = []
    for _ in range(_MAX_SPOKEN_SENTENCES_PER_REPLY + 2):
        events.extend(_audio_block(_SILENT_PCM_B64))
    events.append({"contentEnd": {"type": "AUDIO", "stopReason": "END_TURN"}})
    events.extend(_audio_block(_SILENT_PCM_B64))

    out = await _feed(session, events)

    assert sum(isinstance(e, AudioChunk) for e in out) == _MAX_SPOKEN_SENTENCES_PER_REPLY + 1


@pytest.mark.asyncio
async def test_a_partial_turn_does_not_reset_the_sentence_cap() -> None:
    # PARTIAL_TURN closes one sentence within a reply, not the reply - if
    # it reset the counter the cap would never bind at all.
    session = _session()
    events: list[dict] = []
    for _ in range(_MAX_SPOKEN_SENTENCES_PER_REPLY + 2):
        events.extend(_audio_block(_SILENT_PCM_B64))
        events.append({"contentEnd": {"type": "AUDIO", "stopReason": "PARTIAL_TURN"}})
    out = await _feed(session, events)
    assert sum(isinstance(e, AudioChunk) for e in out) == _MAX_SPOKEN_SENTENCES_PER_REPLY


def test_normalize_folds_spoken_digits_so_the_confirm_guard_matches() -> None:
    # Real, measured problem: the caller says "one zero zero one" (which is
    # what the ASR transcript contains) but the model normalises it to the
    # numeral "1001" in the tool arguments. A plain substring check never
    # matched, so the guard silently passed every call through.
    assert _normalize("the order number is one zero zero one") == _normalize("theordernumberis1001")
    assert "1001" in _normalize("the order number is one zero zero one")
    assert "1001" in _normalize("it's 1, 0, 0, 1.")
    assert "1001" in _normalize("one oh oh one")


def test_spell_out_uses_commas_not_hyphens() -> None:
    # A real call had the assistant read "1-0-0-1" and text-to-speech
    # pronounced the hyphens as the word "to" ("one to zero to zero to
    # one").
    assert _spell_out("1001") == "1, 0, 0, 1"
    assert "-" not in _spell_out("M94TWEQ")


@pytest.mark.asyncio
async def test_tool_call_is_refused_when_the_caller_just_said_the_value() -> None:
    calls: list[dict] = []
    tool = ToolSpec(
        name="get_order_status",
        description="",
        input_schema={},
        execute=lambda i, c: calls.append(i) or "{}",  # type: ignore[func-returns-value]
        confirm_field_not_in_last_message="order_number",
    )
    session = _session([tool])
    sent: list[str] = []

    async def capture(tool_use_id: str, content: str) -> None:
        sent.append(content)

    session._send_tool_result = capture  # type: ignore[method-assign]

    await _feed(session, _text_block("USER", "FINAL", "the order number is one zero zero one"))
    await session._dispatch_tool(
        {
            "toolName": "get_order_status",
            "toolUseId": "tu-1",
            "content": json.dumps({"order_number": "1001"}),
        }
    )

    assert calls == [], "the lookup must not run before the caller confirms"
    payload = json.loads(sent[0])
    instruction = payload["instruction"]
    # Must not read as a failure - a real call turned this refusal into
    # "Sorry, I can't confirm your order number right now", which sounds
    # to a caller like a broken lookup and ended the call.
    assert "NOT AN ERROR" in instruction
    # Deliberately does NOT echo the value back - see
    # test_the_confirmation_refusal_never_echoes_the_models_own_value.
    assert "1001" not in instruction
    assert "error" not in payload


@pytest.mark.asyncio
async def test_tool_runs_once_the_caller_has_actually_confirmed() -> None:
    calls: list[dict] = []

    def execute(input_: dict, call_id: str) -> str:
        calls.append(input_)
        return json.dumps({"status": "shipped"})

    tool = ToolSpec(
        name="get_order_status",
        description="",
        input_schema={},
        execute=execute,
        confirm_field_not_in_last_message="order_number",
    )
    session = _session([tool])

    async def ignore(*_: object) -> None:
        return None

    session._send_tool_result = ignore  # type: ignore[method-assign]

    await _feed(session, _text_block("USER", "FINAL", "yes that's correct"))
    await session._dispatch_tool(
        {
            "toolName": "get_order_status",
            "toolUseId": "tu-1",
            "content": json.dumps({"order_number": "1001"}),
        }
    )

    assert calls == [{"order_number": "1001"}]


@pytest.mark.asyncio
async def test_a_failing_tool_reports_the_error_instead_of_killing_the_call() -> None:
    def explode(input_: dict, call_id: str) -> str:
        raise RuntimeError("Shopify is down")

    tool = ToolSpec(name="t", description="", input_schema={}, execute=explode)
    session = _session([tool])
    sent: list[str] = []

    async def capture(tool_use_id: str, content: str) -> None:
        sent.append(content)

    session._send_tool_result = capture  # type: ignore[method-assign]

    await session._dispatch_tool({"toolName": "t", "toolUseId": "tu-1", "content": "{}"})

    assert "Shopify is down" in sent[0]


@pytest.mark.asyncio
async def test_tools_run_off_the_event_loop() -> None:
    # Every tool does blocking I/O (a real Shopify lookup measured ~700ms),
    # and this coroutine shares an event loop with the audio pump - a
    # direct call would stall ~35 inbound audio frames.
    loop_thread = asyncio.get_running_loop()._thread_id  # type: ignore[attr-defined]
    seen: list[int | None] = []

    def execute(input_: dict, call_id: str) -> str:
        import threading

        seen.append(threading.get_ident())
        return "{}"

    tool = ToolSpec(name="t", description="", input_schema={}, execute=execute)
    session = _session([tool])

    async def ignore(*_: object) -> None:
        return None

    session._send_tool_result = ignore  # type: ignore[method-assign]

    await session._dispatch_tool({"toolName": "t", "toolUseId": "x", "content": "{}"})

    assert seen and seen[0] != loop_thread


@pytest.mark.asyncio
async def test_a_slow_tool_does_not_block_event_processing() -> None:
    # Real incident: _dispatch_tool used to be awaited inline in the
    # receive loop, so the whole conversation stalled for the duration of
    # every tool call - and a tool that hangs wedged it permanently. A
    # live call went silent for 77 seconds after the assistant said it was
    # about to look up tracking. Events must keep flowing while a tool
    # runs.
    released = asyncio.Event()

    def slow(input_: dict, call_id: str) -> str:
        asyncio.run(asyncio.sleep(0))  # no-op; the block below is the point
        while not released.is_set():
            time.sleep(0.01)
        return "{}"

    tool = ToolSpec(name="slow", description="", input_schema={}, execute=slow)
    session = _session([tool])

    async def ignore(*_: object) -> None:
        return None

    session._send_tool_result = ignore  # type: ignore[method-assign]

    # Dispatch the tool, then immediately push a transcript event through.
    await session._handle_event(
        {"toolUse": {"toolName": "slow", "toolUseId": "x", "content": "{}"}}
    )
    await asyncio.wait_for(
        _feed_one(session, _text_block("USER", "FINAL", "still listening")), timeout=2
    )
    released.set()
    for task in list(session._tool_tasks):
        await task


async def _feed_one(session, events: list[dict]) -> None:
    for event in events:
        await session._handle_event(event)


@pytest.mark.asyncio
async def test_a_hanging_tool_times_out_and_tells_the_model() -> None:
    # Each tool sets its own request timeout, but those only cover the
    # socket - a stuck DNS lookup is not covered by urlopen's timeout at
    # all. Without this backstop the model waits forever for a toolResult
    # it will never get, which is silence on a live call.
    def hangs(input_: dict, call_id: str) -> str:
        time.sleep(30)
        return "{}"

    tool = ToolSpec(name="hangs", description="", input_schema={}, execute=hangs)
    session = _session([tool])
    sent: list[str] = []

    async def capture(tool_use_id: str, content: str) -> None:
        sent.append(content)

    session._send_tool_result = capture  # type: ignore[method-assign]

    import voice_ai.pipeline.speech_to_speech as mod

    original = mod._TOOL_TIMEOUT_SECONDS
    mod._TOOL_TIMEOUT_SECONDS = 0.1
    try:
        await session._dispatch_tool({"toolName": "hangs", "toolUseId": "x", "content": "{}"})
    finally:
        mod._TOOL_TIMEOUT_SECONDS = original

    assert sent, "the model must be told the tool failed"
    assert "timed out" in json.loads(sent[0])["error"]


@pytest.mark.asyncio
async def test_a_stalled_session_is_ended_rather_than_left_silent() -> None:
    # A stalled stream is indistinguishable from a quiet caller from the
    # inside, so it has to be detected on a timer. Converting it into a
    # SessionClosed lets call_handler end the call, instead of leaving the
    # caller talking to dead air for 77 seconds as a real call did.
    session = _session()

    async def noop(*args: object, **kwargs: object) -> None:
        return None

    session._send_text = noop  # type: ignore[method-assign]

    import voice_ai.pipeline.speech_to_speech as mod

    nudge, stall = mod._SILENCE_NUDGE_SECONDS, mod._SESSION_STALL_SECONDS
    # The nudge must come first and be given a chance to work; only a
    # session still silent after that is given up on.
    mod._SILENCE_NUDGE_SECONDS, mod._SESSION_STALL_SECONDS = 0.05, 1.5
    try:
        await asyncio.wait_for(session._watch_for_stalls(), timeout=10)
    finally:
        mod._SILENCE_NUDGE_SECONDS, mod._SESSION_STALL_SECONDS = nudge, stall

    event = session._events.get_nowait()
    assert isinstance(event, SessionClosed)
    assert isinstance(event.error, TimeoutError)


@pytest.mark.asyncio
async def test_real_model_output_keeps_the_stall_watchdog_quiet() -> None:
    session = _session()
    await session._handle_event({"userSpeechStart": {}})
    # _last_event_at only advances on real model output, which is the
    # thing worth measuring - our own sends must not count.
    assert time.monotonic() - session._last_event_at < 0.5


def test_tool_results_are_coerced_to_a_json_object() -> None:
    # Real incident that ended a live call mid-sentence:
    # search_knowledge_base returns plain prose (every other tool returns
    # json.dumps({...})), which the old Converse API accepted happily.
    # Nova Sonic rejects it with "Tool Response parsing error" and closes
    # the stream. Normalised at the boundary so no tool - including one
    # added later - can kill a session this way.
    coerce = _session()._as_json_object

    # Prose from a knowledge-base lookup.
    assert json.loads(coerce("Returns are accepted within 30 days.")) == {
        "result": "Returns are accepted within 30 days."
    }
    # Valid JSON, but not an object - rejected the same way by the service.
    assert json.loads(coerce('["a", "b"]')) == {"result": '["a", "b"]'}
    assert json.loads(coerce('"just a string"')) == {"result": '"just a string"'}
    # Already an object: passed through untouched.
    assert coerce('{"status": "shipped"}') == '{"status": "shipped"}'


@pytest.mark.asyncio
async def test_a_prose_returning_tool_does_not_kill_the_session() -> None:
    tool = ToolSpec(
        name="search_knowledge_base",
        description="",
        input_schema={},
        execute=lambda i, c: "Our returns policy allows 30 days.",
    )
    session = _session([tool])
    sent: list[dict] = []

    async def capture(payload):
        sent.append(payload)

    session._send = capture  # type: ignore[method-assign]

    await session._dispatch_tool(
        {"toolName": "search_knowledge_base", "toolUseId": "x", "content": "{}"}
    )

    results = [p["event"]["toolResult"] for p in sent if "toolResult" in p["event"]]
    assert results, "a tool result must still be sent"
    # Whatever the tool returned, what goes on the wire must parse as an object.
    assert isinstance(json.loads(results[0]["content"]), dict)


def test_the_confirmation_refusal_never_echoes_the_models_own_value() -> None:
    # Real incident: the refusal used to spell out the value the model had
    # passed to the tool, on the assumption it was trustworthy. It is not -
    # the model garbles tool arguments while its speech recognition stays
    # correct - so the assistant read a wrong number aloud three times
    # running ("1, 0, 0", "1, 0, 1", "1, 0, 0, 1") to a caller who said
    # "one zero zero one" identically every time. The refusal must tell
    # the model to read back what it HEARD, and must not contain a value.
    tool = ToolSpec(
        name="get_order_status",
        description="",
        input_schema={},
        execute=lambda i, c: "{}",
        confirm_field_not_in_last_message="order_number",
    )
    session = _session([tool])
    session._last_user_text = "one zero zero one"

    refusal = session._refusal_for(tool, {"order_number": "100"})

    assert refusal is not None
    instruction = json.loads(refusal)["instruction"]
    # The garbled value must not be handed back to be spoken.
    assert "100" not in instruction
    assert "exactly as they said it" in instruction
    # And the hyphen ban has to survive - "1-0-0-1" was read aloud as
    # "one to zero to zero to one" on a real call.
    assert "never a hyphen" in instruction


def test_the_confirmation_refusal_spells_out_a_value_the_caller_did_say() -> None:
    # Real call: "one zero zero two" arrived as two transcript fragments
    # ("...the order number is one zero" / "zero zero two"), so the model
    # believed 10002. The lookup was corrected to 1002 by the guard, but
    # the read-back is speech rather than a tool argument, so the assistant
    # still said "one, zero, zero, zero, two" - twice, including after the
    # caller restated the number cleanly. Where the value is corroborated
    # against the caller's own speech, hand over the characters to say.
    tool = ToolSpec(
        name="get_order_status",
        description="",
        input_schema={},
        execute=lambda i, c: "{}",
        confirm_field_not_in_last_message="order_number",
    )
    session = _session([tool])
    session._last_user_text = "one zero zero two"
    session._caller_utterances = [
        "the order number is one zero",
        "zero zero two",
        "one zero zero two",
    ]

    refusal = session._refusal_for(tool, {"order_number": "1002"})

    assert refusal is not None
    payload = json.loads(refusal)
    # Pre-spelled: a bare "1002" invites "one thousand and two", and a
    # hyphenated form is read aloud as "one to zero to zero to two".
    assert payload["read_back_exactly"] == "1, 0, 0, 2"
    assert "ignore your own recollection" in payload["instruction"].lower()


def test_promises_a_lookup_matches_what_the_model_actually_says() -> None:
    # The two phrasings seen on real calls, either side of a fix attempt.
    assert _promises_a_lookup("Let me get the tracking details for you now.")
    assert _promises_a_lookup("Let me check the current tracking status. One moment please")
    # An ordinary answer must not arm the nudge.
    assert not _promises_a_lookup("Your order was shipped on 8 September with Evri.")
    assert not _promises_a_lookup("Thanks for calling Greenleaf Gardens. Goodbye.")


@pytest.mark.asyncio
async def test_a_promised_lookup_that_never_happens_is_nudged_quickly() -> None:
    # The general stall watchdog does catch this, but only after
    # _SILENCE_NUDGE_SECONDS - 13 seconds of dead air on the real call,
    # into which the caller said "hello?", believing the line had dropped.
    session = _session([])
    sent: list[dict] = []

    async def capture(payload: dict) -> None:
        sent.append(payload)

    session._send = capture  # type: ignore[method-assign]

    with patch("voice_ai.pipeline.speech_to_speech._LOOKUP_PROMISE_NUDGE_SECONDS", 0.01):
        await session._nudge_after_lookup_promise()

    assert sent, "a silent model that promised a lookup must be prodded"


@pytest.mark.asyncio
async def test_a_promised_lookup_the_model_gets_to_itself_is_not_nudged() -> None:
    # A model that goes on to call the tool emits events, which advance
    # _last_event_at - prodding it then risks a duplicate answer.
    session = _session([])
    sent: list[dict] = []

    async def capture(payload: dict) -> None:
        sent.append(payload)

    session._send = capture  # type: ignore[method-assign]

    async def advance() -> None:
        await asyncio.sleep(0.005)
        session._last_event_at = time.monotonic()

    with patch("voice_ai.pipeline.speech_to_speech._LOOKUP_PROMISE_NUDGE_SECONDS", 0.05):
        await asyncio.gather(session._nudge_after_lookup_promise(), advance())

    assert not sent


@pytest.mark.asyncio
async def test_a_quiet_model_is_nudged_before_the_call_is_given_up_on() -> None:
    # Real incident: the model ended a turn on "I will get the latest
    # tracking details for you now" and then waited for the caller, who
    # was waiting for it - 42 seconds, recovered only because the caller
    # said "hello?". A SYSTEM_PROMPT rule against that reduced but did not
    # stop it, so this sends the same prod deterministically.
    session = _session()
    sent: list[str] = []

    async def capture(*, role: str, text: str, interactive: bool = False) -> None:
        sent.append(text)

    session._send_text = capture  # type: ignore[method-assign]

    import voice_ai.pipeline.speech_to_speech as mod

    nudge, stall = mod._SILENCE_NUDGE_SECONDS, mod._SESSION_STALL_SECONDS
    mod._SILENCE_NUDGE_SECONDS, mod._SESSION_STALL_SECONDS = 0.05, 100.0
    try:
        watcher = asyncio.create_task(session._watch_for_stalls())
        await asyncio.sleep(2.5)
        session._closed = True
        await asyncio.wait_for(watcher, timeout=3)
    finally:
        mod._SILENCE_NUDGE_SECONDS, mod._SESSION_STALL_SECONDS = nudge, stall

    # Nudged, and only once - not every second it stays quiet.
    assert len(sent) == 1, f"expected exactly one nudge, got {len(sent)}"
    assert "waiting" in sent[0]


@pytest.mark.asyncio
async def test_an_identical_tool_call_is_capped() -> None:
    # Real incident, and an expensive one: the model called
    # get_order_status with the same not-found order number ~25 times in
    # 45 seconds, producing 25 Shopify queries and 24 phantom callback
    # rows for a single caller (pipeline/tools.py logs a callback on every
    # not-found). The old text pipeline had _MAX_TOOL_ITERATIONS; this
    # restores the protection lost in the migration.
    runs: list[dict] = []

    def execute(input_: dict, call_id: str) -> str:
        runs.append(input_)
        return json.dumps({"status": "not_found"})

    tool = ToolSpec(name="get_order_status", description="", input_schema={}, execute=execute)
    session = _session([tool])

    async def ignore(*_: object) -> None:
        return None

    session._send_tool_result = ignore  # type: ignore[method-assign]

    for _ in range(10):
        await session._dispatch_tool(
            {
                "toolName": "get_order_status",
                "toolUseId": "x",
                "content": json.dumps({"order_number": "100"}),
            }
        )

    assert (
        len(runs) == _MAX_IDENTICAL_TOOL_CALLS
    ), f"expected the lookup to stop after {_MAX_IDENTICAL_TOOL_CALLS}, ran {len(runs)}"


@pytest.mark.asyncio
async def test_the_cap_is_per_argument_not_per_tool() -> None:
    # A caller correcting their order number must not be blocked by the
    # previous, wrong number having used up the budget.
    runs: list[dict] = []
    tool = ToolSpec(
        name="get_order_status",
        description="",
        input_schema={},
        execute=lambda i, c: runs.append(i) or "{}",  # type: ignore[func-returns-value]
    )
    session = _session([tool])

    async def ignore(*_: object) -> None:
        return None

    session._send_tool_result = ignore  # type: ignore[method-assign]

    for number in ("100", "100", "100", "100", "1001"):
        await session._dispatch_tool(
            {
                "toolName": "get_order_status",
                "toolUseId": "x",
                "content": json.dumps({"order_number": number}),
            }
        )

    assert [r["order_number"] for r in runs] == ["100", "100", "100", "1001"]


def test_spoken_identifier_candidates_survive_real_phrasings() -> None:
    f = _spoken_identifier_candidates
    # Contractions must not contaminate the run: splitting "that's" into
    # "that" + "s" used to yield "s1001", which would then fail to match
    # the model's perfectly correct "1001".
    assert "1001" in f(["yeah, that's one zero zero one"])
    assert "1001" in f(["no, one zero zero one"])
    assert "1001" in f(["it's 1, 0, 0, 1"])
    assert "1001" in f(["my order is 1001"])
    # Alphanumeric order numbers spelled out character by character.
    assert "m94tweq" in f(["M 94 T W E Q"])
    # A bare confirmation contains no identifier at all.
    assert f(["yes."]) == []


@pytest.mark.asyncio
async def test_a_truncated_order_number_is_corrected_not_looked_up_as_given() -> None:
    # The exact production failure: the caller said "one zero zero one",
    # the model passed "100", and because the old check used substring
    # matching - and "100" IS a substring of "1001" - it sailed through,
    # returned not-found, logged a phantom callback and seeded a 25-call
    # retry loop.
    runs: list[dict] = []
    tool = ToolSpec(
        name="get_order_status",
        description="",
        input_schema={},
        execute=lambda i, c: runs.append(i) or "{}",  # type: ignore[func-returns-value]
        confirm_field_not_in_last_message="order_number",
    )
    session = _session([tool])
    sent: list[str] = []

    async def capture(tool_use_id: str, content: str) -> None:
        sent.append(content)

    session._send_tool_result = capture  # type: ignore[method-assign]
    session._caller_utterances = ["yeah, that's one zero zero one", "yes"]
    session._last_user_text = "yes"

    await session._dispatch_tool(
        {
            "toolName": "get_order_status",
            "toolUseId": "x",
            "content": json.dumps({"order_number": "100"}),
        }
    )

    # Corrected in place rather than refused: the caller spelled out
    # exactly one identifier, so their own words are used instead of the
    # model's mangled argument - the lookup still happens, with the right
    # number, and costs the caller no extra turn.
    assert runs == [{"order_number": "1001"}], f"expected the corrected value, got {runs}"
    # The tool result still goes back, but it must be the real one - not a
    # refusal, since the right value was unambiguous.
    assert not any("does not match" in c for c in sent)


@pytest.mark.asyncio
async def test_the_value_the_caller_did_say_is_looked_up_normally() -> None:
    runs: list[dict] = []
    tool = ToolSpec(
        name="get_order_status",
        description="",
        input_schema={},
        execute=lambda i, c: runs.append(i) or "{}",  # type: ignore[func-returns-value]
        confirm_field_not_in_last_message="order_number",
    )
    session = _session([tool])

    async def ignore(*_: object) -> None:
        return None

    session._send_tool_result = ignore  # type: ignore[method-assign]
    session._caller_utterances = ["yeah, that's one zero zero one", "yes"]
    session._last_user_text = "yes"

    await session._dispatch_tool(
        {
            "toolName": "get_order_status",
            "toolUseId": "x",
            "content": json.dumps({"order_number": "1001"}),
        }
    )

    assert runs == [{"order_number": "1001"}]


@pytest.mark.asyncio
async def test_refusing_an_unspoken_value_gives_up_rather_than_trapping_the_caller() -> None:
    # The detector only recognises identifiers the caller spelled out. A
    # caller who says "one thousand and one" produces no matching
    # candidate, and refusing them forever would be worse than the
    # corruption this guards against.
    runs: list[dict] = []
    tool = ToolSpec(
        name="get_order_status",
        description="",
        input_schema={},
        execute=lambda i, c: runs.append(i) or "{}",  # type: ignore[func-returns-value]
        confirm_field_not_in_last_message="order_number",
    )
    session = _session([tool])

    async def ignore(*_: object) -> None:
        return None

    session._send_tool_result = ignore  # type: ignore[method-assign]
    session._caller_utterances = ["one thousand and one"]
    session._last_user_text = "one thousand and one"

    for _ in range(_MAX_UNSPOKEN_VALUE_REFUSALS + 1):
        await session._dispatch_tool(
            {
                "toolName": "get_order_status",
                "toolUseId": "x",
                "content": json.dumps({"order_number": "1001"}),
            }
        )

    assert runs, "the caller must not be trapped behind a refusal forever"


@pytest.mark.asyncio
async def test_inbound_audio_is_dropped_while_the_greeting_plays() -> None:
    # Confirmed on a real call: the caller's handset played our greeting
    # aloud, its microphone picked it up, and the model transcribed
    # "thanks for calling easy" as a caller utterance, treated it as a
    # barge-in, and answered itself by repeating the greeting.
    session = _session()
    sent: list[dict] = []

    async def capture(payload):
        sent.append(payload)

    session._send = capture  # type: ignore[method-assign]

    # Greeting starts coming back as audio -> inbound is muted.
    await session._handle_event({"audioOutput": {"content": _SILENT_PCM_B64}})
    await session.send_audio(b"\x00" * 320)
    assert not [p for p in sent if "audioInput" in p.get("event", {})]

    # Greeting finishes generating; audio must STAY muted until the caller
    # has actually finished hearing it.
    await session._handle_event({"contentEnd": {"type": "AUDIO", "stopReason": "END_TURN"}})
    await session.send_audio(b"\x00" * 320)
    assert not [
        p for p in sent if "audioInput" in p.get("event", {})
    ], "unmuting at END_TURN resumes forwarding while the greeting is still playing"

    # Once that audio has really elapsed, the caller is heard again.
    session._mute_inbound_until = time.monotonic() - 0.01
    await session.send_audio(b"\x00" * 320)
    assert [p for p in sent if "audioInput" in p.get("event", {})]


@pytest.mark.asyncio
async def test_a_caller_correcting_their_number_gets_the_latest_one() -> None:
    # Real incident: the caller gave three numbers across one call -
    # "one zero zero four", then "one zero zero two five", then "one zero
    # zero two". Requiring exactly one candidate meant every lookup was
    # refused as "ambiguous" until the refusal cap gave up and let the
    # model's corrupted "10002" through. The caller confirmed the same
    # number four times and never got an answer. The last number spoken is
    # the correction, not an ambiguity.
    runs: list[dict] = []
    tool = ToolSpec(
        name="get_order_status",
        description="",
        input_schema={},
        execute=lambda i, c: runs.append(i) or "{}",  # type: ignore[func-returns-value]
        confirm_field_not_in_last_message="order_number",
    )
    session = _session([tool])

    async def ignore(*_: object) -> None:
        return None

    session._send_tool_result = ignore  # type: ignore[method-assign]
    session._caller_utterances = [
        "i could get an order update on one zero zero four",
        "actually no sorry it's one zero zero two five",
        "no it's one zero zero two",
        "yes that's correct",
    ]
    session._last_user_text = "yes that's correct"

    await session._dispatch_tool(
        {
            "toolName": "get_order_status",
            "toolUseId": "x",
            "content": json.dumps({"order_number": "10002"}),
        }
    )

    assert runs == [{"order_number": "1002"}], f"expected the corrected value, got {runs}"


def test_candidates_keep_the_order_they_were_spoken_in() -> None:
    # The ordering is the whole point - the last one is the correction.
    got = _spoken_identifier_candidates(
        ["order one zero zero four", "sorry, one zero zero two five", "no, one zero zero two"]
    )
    assert got == ["1004", "10025", "1002"]


@pytest.mark.asyncio
async def test_the_greeting_mute_lasts_as_long_as_the_greeting_audio() -> None:
    # END_TURN means the model finished GENERATING, not that the caller
    # finished HEARING. Nova Sonic generates faster than real time, so a
    # mute that ended at END_TURN resumed forwarding several seconds
    # early - and a real call transcribed the tail of our own greeting
    # ("garden.") as caller speech, cut the greeting off and repeated it.
    session = _session()

    # 4 seconds of 8kHz 16-bit mono audio.
    four_seconds = base64.b64encode(b"\x00\x00" * 8000 * 4).decode()
    await session._handle_event({"audioOutput": {"content": four_seconds}})
    started = session._greeting_audio_started_at
    assert started is not None
    assert session._greeting_audio_seconds == pytest.approx(4.0)

    await session._handle_event({"contentEnd": {"type": "AUDIO", "stopReason": "END_TURN"}})

    # The mute must run to roughly (start + 4s + tail), not to "now".
    assert session._mute_inbound_until is not None
    assert session._mute_inbound_until - started == pytest.approx(4.0 + 0.6, abs=0.2)


def test_the_nudge_covers_a_finished_conversation() -> None:
    # A real call ended with the model saying "Have a great day" and then
    # simply waiting - saying goodbye does not invoke end_call, and the
    # caller was left hanging until they hung up themselves.
    import voice_ai.pipeline.speech_to_speech as mod

    assert "end_call" in mod._SILENCE_NUDGE_TEXT
    assert "saying goodbye does not end the call" in mod._SILENCE_NUDGE_TEXT


@pytest.mark.asyncio
async def test_saying_goodbye_hangs_up_even_if_end_call_is_not_invoked() -> None:
    # Real, repeated failure: the caller says "that's all, thanks", the
    # assistant says goodbye, and then nothing happens - it never invokes
    # end_call, so the caller is left holding a live line until they hang
    # up themselves. SYSTEM_PROMPT has told it to do both in the same turn
    # since edit 1 ("never say goodbye without calling end_call at all")
    # and that has not held, so the farewell itself now ends the call.
    hangups: list[dict] = []
    end_call = ToolSpec(
        name="end_call",
        description="",
        input_schema={},
        execute=lambda i, c: hangups.append(i) or "{}",  # type: ignore[func-returns-value]
        terminal=True,
    )
    session = _session([end_call])

    import voice_ai.pipeline.speech_to_speech as mod

    grace = mod._HANGUP_GRACE_SECONDS
    mod._HANGUP_GRACE_SECONDS = 0.05
    try:
        await _feed(
            session,
            [
                *_text_block(
                    "ASSISTANT", "SPECULATIVE", "Thanks for calling Greenleaf Gardens. Goodbye."
                ),
                {"contentEnd": {"type": "AUDIO", "stopReason": "END_TURN"}},
            ],
        )
        for task in list(session._tool_tasks):
            await task
    finally:
        mod._HANGUP_GRACE_SECONDS = grace

    assert hangups == [{}], "the farewell must end the call"


@pytest.mark.asyncio
async def test_the_farewell_backstop_stands_down_if_the_model_ended_the_call() -> None:
    # The normal path is the model calling end_call itself. The backstop
    # must not then hang up a second time on top of it.
    hangups: list[dict] = []
    end_call = ToolSpec(
        name="end_call",
        description="",
        input_schema={},
        execute=lambda i, c: hangups.append(i) or "{}",  # type: ignore[func-returns-value]
        terminal=True,
    )
    session = _session([end_call])

    async def ignore(*_: object) -> None:
        return None

    session._send_tool_result = ignore  # type: ignore[method-assign]

    import voice_ai.pipeline.speech_to_speech as mod

    grace = mod._HANGUP_GRACE_SECONDS
    mod._HANGUP_GRACE_SECONDS = 0.05
    try:
        await session._dispatch_tool({"toolName": "end_call", "toolUseId": "x", "content": "{}"})
        await _feed(
            session,
            [
                *_text_block("ASSISTANT", "SPECULATIVE", "Goodbye."),
                {"contentEnd": {"type": "AUDIO", "stopReason": "END_TURN"}},
            ],
        )
        for task in list(session._tool_tasks):
            await task
    finally:
        mod._HANGUP_GRACE_SECONDS = grace

    assert len(hangups) == 1, f"expected exactly one hangup, got {len(hangups)}"


@pytest.mark.asyncio
async def test_the_hangup_waits_for_the_goodbye_to_finish_playing() -> None:
    # The model generates speech faster than real time, so the goodbye is
    # fully generated seconds before the caller has heard it. Hanging up on
    # the spot would clip the last words off every call.
    hangups: list[float] = []
    end_call = ToolSpec(
        name="end_call",
        description="",
        input_schema={},
        execute=lambda i, c: hangups.append(time.monotonic()) or "{}",  # type: ignore[func-returns-value]
        terminal=True,
    )
    session = _session([end_call])

    # 1.5 seconds of goodbye audio, generated instantly.
    session._turn_audio_started_at = time.monotonic()
    session._turn_audio_seconds = 1.5
    started = time.monotonic()

    import voice_ai.pipeline.speech_to_speech as mod

    grace = mod._HANGUP_GRACE_SECONDS
    mod._HANGUP_GRACE_SECONDS = 0.05
    try:
        await session._hang_up_after_farewell()
    finally:
        mod._HANGUP_GRACE_SECONDS = grace

    assert hangups, "the call should still be ended"
    assert hangups[0] - started >= 1.4, "hung up before the goodbye finished playing"


@pytest.mark.asyncio
async def test_a_repeated_greeting_is_dropped_from_audio_and_transcript() -> None:
    # Real incident: the greeting is triggered by a cross-modal instruction
    # that necessarily stays in the conversation (a turn cannot be
    # retracted), and the model re-ran it - the caller heard the whole
    # "Thanks for calling Greenleaf Gardens..." again glued onto the front of
    # the answer to their first question, and the transcript recorded it
    # that way too.
    session = _session()

    # The greeting itself: spoken normally, then its turn ends.
    greeting = "Thanks for calling."
    await _feed(
        session,
        [
            *_text_block("ASSISTANT", "SPECULATIVE", session._greeting),
            *_audio_block(_SILENT_PCM_B64),
            {"contentEnd": {"type": "AUDIO", "stopReason": "END_TURN"}},
        ],
    )
    assert session._greeting_spoken

    # Next turn: the model leads with the greeting again, then answers.
    out = await _feed(
        session,
        [
            *_text_block("ASSISTANT", "SPECULATIVE", session._greeting),
            *_audio_block(_SILENT_PCM_B64),
            *_text_block("ASSISTANT", "SPECULATIVE", "I can help with that."),
            *_audio_block(_SILENT_PCM_B64),
            {"contentEnd": {"type": "AUDIO", "stopReason": "END_TURN"}},
        ],
    )
    del greeting

    # The caller hears only the real answer, not the repeat.
    assert sum(isinstance(e, AudioChunk) for e in out) == 1
    turns = [e.text for e in out if isinstance(e, AssistantTranscript)]
    assert turns == ["I can help with that."], f"greeting leaked into the turn: {turns}"


def test_the_greeting_itself_is_never_suppressed() -> None:
    # The suppression must only ever apply *after* the greeting has been
    # delivered - otherwise it would swallow the greeting itself.
    session = _session()
    assert not session._is_repeated_greeting(session._greeting)
    session._greeting_spoken = True
    assert session._is_repeated_greeting(session._greeting)
    assert not session._is_repeated_greeting("Your order has shipped.")
