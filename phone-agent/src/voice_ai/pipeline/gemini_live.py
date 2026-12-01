"""Google Gemini 3.1 Flash Live speech-to-speech - a SIBLING implementation
of the same SpeechToSpeech interface pipeline/speech_to_speech.py's Nova
Sonic classes implement, not a replacement for them. Nova Sonic stays
exactly as deployed; this exists to run on a genuinely separate ECS
service, behind a second Twilio number, so the two can be compared on real
calls without any risk to the live Nova path. See main.py's
build_call_handler() for how a deployment picks one via SPEECH_PROVIDER,
and infra/infra/gemini_compute_stack.py for the separate stack that
deploys this one.

WHY THIS EXISTS: this project's own SYSTEM_PROMPT (main.py) has 26
reactive edits and pipeline/speech_to_speech.py carries a long list of
behavioural backstops - a confirm-before-lookup guard against corrupted
tool arguments, a word-match hangup backstop because the model routinely
never calls end_call itself, a greeting-repeat dedup, a lookup-promise
nudge because the model announces a lookup and then goes silent. All of
those were built against real, reproduced Nova Sonic failures, not
speculatively. The open question is how much of that is Nova-specific
weak-model compensation versus genuinely provider-agnostic phone-call
plumbing any speech-to-speech integration needs. This class is built to
answer that empirically, not to guess: it reuses the EXACT SAME
SYSTEM_PROMPT, greeting text, and ToolSpec business logic as Nova (tools.py
is 100% provider-agnostic already - nothing there changes), so the prompt
and tools are held constant and the model is the only real variable.

DELIBERATELY OMITTED, to see whether Gemini needs them - not overlooked:
  - The confirm-field-not-in-last-message / _unspoken_value_refusal guard
    against corrupted tool arguments (the whole order-number-corruption
    workaround).
  - The "goodbye" word-match hangup backstop (_hang_up_after_farewell) -
    speech_to_speech.py's own comment on _FAREWELL_MARKER is explicit that
    THIS backstop, not the model, ends most Nova calls.
  - The greeting-repeat dedup (_is_repeated_greeting).
  - The lookup-promise nudge (_nudge_after_lookup_promise).
  - _MAX_SPOKEN_SENTENCES_PER_REPLY and _MAX_IDENTICAL_TOOL_CALLS.
KEPT, because they are infra-level safety nets independent of model
quality, not compensation for a specific model's reasoning gaps:
  - Tool dispatch via asyncio.to_thread with a timeout (every tool here
    does blocking I/O; this is true regardless of which model calls it).
  - A stall watchdog (a silently-dead stream is an infra failure mode, not
    a reasoning one).
  - The tool-result JSON/dict coercion boundary (search_knowledge_base
    returns prose, not JSON, for EVERY provider - see _as_response_dict).

PROTOCOL DETAILS BELOW ARE GROUNDED, NOT GUESSED, THE SAME WAY THE
ORIGINAL NOVA SONIC MIGRATION WAS: the `google-genai` SDK (PyPI, pinned
version - see pyproject.toml) was installed and its actual `types` module
introspected directly (model_fields on the real pydantic models) rather
than trusted from documentation prose alone, given documentation pages
fetched during this same investigation gave contradictory or incomplete
answers on more than one point (sync vs async tool calling; the exact
Blob field names). Confirmed this way: the WebSocket protocol version
these Python types serialize to, Blob(data, mime_type), FunctionCall(id,
name, args), FunctionResponse(id, name, response: dict), and that
gemini-3.1-flash-live-preview's function calling is synchronous only (the
model does not continue until a response is sent) - NON_BLOCKING/
`behavior` exists in the schema but is documented not-yet-supported for
this model, so it is never set here.

CONFIRMED AGAINST A REAL CALL (2026-09-10, CallSid
CA3dd1140c0a6b6baa15d760ae487f50bc):
  - The greeting mechanism works as built - the caller heard the intro
    played correctly via the cross-modal client-content turn below.
  - Output audio sample rate is genuinely 24kHz (observed
    `rate_hz: 24000` in the "Gemini output audio sample rate observed"
    log line) - confirms the multi-source guess the fallback constant was
    based on, though _resample_out still parses it at runtime rather than
    trusting this.
  - REAL INCIDENT, since fixed: the call died silently ~4-5s in, right
    after the greeting finished, with NO error logged anywhere -
    call_handler.py's "Speech-to-speech pump ended unexpectedly" was the
    only symptom. Root cause, found from the CloudWatch log gap itself
    (no "Gemini Live stream failed" warning ever fired, meaning
    _receive()'s try block exited with no exception): google-genai's
    `session.receive()` async generator completes on its own once a
    model turn finishes - it does NOT keep yielding across the whole
    session the way a single long-lived stream would. _receive() only
    ever called it once, so the greeting's turn_complete ended the
    generator, the outer async-for ended normally, and SessionClosed
    (error=None) got queued. Independently corroborated by
    github.com/ZackAkil/gemini-live-api-twilio-phone's own reference
    implementation, which wraps this in `while True: async for response
    in session.receive(): ...` for exactly this reason. Fixed the same
    way - see _receive()'s own comment.

FOLLOW-UP, same day, CallSid CA935da9faec1ae0aa5184e26ae2ea761a - the
receive() fix above held: a real multi-turn call ran get_product_price
twice, search_knowledge_base once, and end_call, all successfully (tool
calling round trip is now confirmed, not just introspected). Two things
this call surfaced:
  - The caller reported a ~11s dead gap after search_knowledge_base
    returned - confirmed in the logs as "Model has gone quiet, nudging
    it" (silent_for_seconds: 10.9), i.e. _watch_for_stalls's generic
    _SILENCE_NUDGE_SECONDS backstop firing. This is the same class of
    failure Nova needed _nudge_after_lookup_promise for (announce a
    lookup, then go silent) - deliberately omitted here to see if Gemini
    needed it, and this call is a real data point that it does. The nudge
    did recover the call, but appears to have triggered a redundant
    second get_product_price call for the same product 3s after the
    first post-nudge one - worth watching for a duplicate-tool-call
    pattern specifically after a silence nudge, not just after ordinary
    turns.
  - The audio itself came through noticeably duller than Nova's - see
    pyproject.toml's soxr comment for the root cause (audioop.ratecv's
    crude linear interpolation on the one resampling step this pipeline
    needs that Nova doesn't) and the fix now in send_audio/_resample_out.
    Not yet re-confirmed by ear against a real call.

FOLLOW-UP, CallSid CA5676c02aed435b1c671c8916932faa89 - a call went
completely silent after a caller's follow-up question (a decking quote
request): no tool call, no transcript growth, no error, and no
stall-watchdog nudge either despite the gap comfortably exceeding
_SILENCE_NUDGE_SECONDS - unexplained, not reproduced on demand. While
investigating, found (and fixed) a genuine, independent blind spot:
send_audio, _trigger_greeting, _dispatch_tool's send_tool_response, and
the silence-nudge's own send_client_content all used to swallow every
exception completely silently (`with suppress(Exception)`, no log line
at all). Function calling for this model is synchronous/blocking (see
above), so a swallowed send_tool_response failure in particular could
leave Gemini waiting on a response it will never receive. All four now
log on failure - send_audio specifically dedups to one log line per
failure spell (not per audio chunk, which arrives every ~20ms) rather
than flooding CloudWatch during a sustained outage. This does NOT
confirm silent audio-send failure was the original incident's cause -
it's the strongest candidate found, not a confirmed root cause - but the
next occurrence should now actually show up in the logs instead of
being pure silence on our side too.

STILL UNVERIFIED - not just SDK introspection, need a specific kind of
real call this project hasn't had yet:
  - Whether output_audio_transcription arrives as one complete string per
    turn or as incremental fragments needing accumulation the way Nova's
    textOutput does (and, if fragmented, whether a later block re-sends
    already-spoken text the way Nova's FINAL blocks do). Handled
    defensively (accumulated per turn, flushed on turn_complete) either
    way, but not confirmed against a real session.
  - Voice choice: "Kore" is a placeholder, not a considered pick the way
    Nova's "amy" was verified to match this project's prior Polly voice.
    Confirm by ear against a real call and change speech_voice_name if it
    doesn't fit an Greenleaf Gardens support call.
  - Audio-only Live API sessions are documented as capped at 15 minutes.
    No reconnect-on-GoAway logic is built here - _handle_message only logs
    the warning. A real order-status call is nowhere near that length, so
    this is accepted as a known gap for the spike, not solved.
  - Barge-in (interrupting the model mid-reply) - not exercised by either
    real call so far. Tool-calling and the caller's own turn reaching the
    model ARE now confirmed (see the follow-up above).
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any

import numpy as np
import soxr

from voice_ai.logging_utils import log_with_fields
from voice_ai.pipeline.speech_to_speech import (
    AssistantTranscript,
    AudioChunk,
    Interrupted,
    SessionClosed,
    SessionEvent,
    SpeechToSpeech,
    SpeechToSpeechSession,
    UserTranscript,
)
from voice_ai.pipeline.tool_spec import ToolSpec

logger = logging.getLogger(__name__)

_TWILIO_SAMPLE_RATE_HZ = 8000

# Confirmed directly from the real google-genai SDK / API docs (see module
# docstring) - Gemini Live wants 16kHz PCM in, regardless of what it sends
# back. Twilio gives this pipeline 8kHz - see send_audio's resampling.
_INPUT_SAMPLE_RATE_HZ = 16000
_INPUT_MIME_TYPE = f"audio/pcm;rate={_INPUT_SAMPLE_RATE_HZ}"
_FALLBACK_OUTPUT_SAMPLE_RATE_HZ = 24000  # used only if a chunk arrives with no parseable rate

_TOOL_TIMEOUT_SECONDS = 15.0  # same figure as speech_to_speech.py's, same reasoning
_SILENCE_NUDGE_SECONDS = 10.0
_SESSION_STALL_SECONDS = 30.0
_SILENCE_NUDGE_TEXT = (
    "[System: the caller has heard nothing from you for several seconds "
    "and is waiting. If you said you would look something up, call that "
    "tool now and give them the answer. If you have already said goodbye "
    "or the conversation is finished, call end_call now - saying goodbye "
    "does not end the call on its own. Otherwise check whether they are "
    "still there.]"
)
# UNVERIFIED - see module docstring. This is the most direct greeting
# mechanism the SDK exposes (an initial user-role turn), not a confirmed
# working one.
_GREETING_TRIGGER_TEXT = (
    "[System: the call has just connected and the caller is waiting. "
    "Greet them now, using your instructed greeting.]"
)


def _parse_pcm_rate(mime_type: str | None) -> int | None:
    """ "audio/pcm;rate=24000" -> 24000. None if the mime type doesn't say -
    never guess a rate from a chunk that doesn't state one."""
    if not mime_type:
        return None
    for segment in mime_type.split(";"):
        segment = segment.strip()
        if segment.startswith("rate="):
            with suppress(ValueError):
                return int(segment.removeprefix("rate="))
    return None


class GeminiLiveSpeechToSpeech(SpeechToSpeech):
    def __init__(
        self,
        *,
        api_key: str,
        model_id: str,
        voice_name: str,
        language_code: str,
        system_prompt: str,
        greeting: str,
        tools: list[ToolSpec] | None = None,
        max_output_tokens: int = 512,
        temperature: float = 0.7,
    ) -> None:
        self._api_key = api_key
        self._model_id = model_id
        self._voice_name = voice_name
        self._language_code = language_code
        self._system_prompt = system_prompt
        self._greeting = greeting
        self._tools = tools or []
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature

    def session(self, call_id: str) -> SpeechToSpeechSession:
        return _GeminiLiveSession(
            api_key=self._api_key,
            model_id=self._model_id,
            voice_name=self._voice_name,
            language_code=self._language_code,
            system_prompt=self._system_prompt,
            greeting=self._greeting,
            tools=self._tools,
            max_output_tokens=self._max_output_tokens,
            temperature=self._temperature,
            call_id=call_id,
        )


class _GeminiLiveSession(SpeechToSpeechSession):
    def __init__(
        self,
        *,
        api_key: str,
        model_id: str,
        voice_name: str,
        language_code: str,
        system_prompt: str,
        greeting: str,
        tools: list[ToolSpec],
        max_output_tokens: int,
        temperature: float,
        call_id: str,
    ) -> None:
        self._api_key = api_key
        self._model_id = model_id
        self._voice_name = voice_name
        self._language_code = language_code
        self._system_prompt = system_prompt
        self._greeting = greeting
        self._tools = tools
        self._tools_by_name = {t.name: t for t in tools}
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._call_id = call_id

        self._client: Any = None
        self._connect_cm: Any = None
        self._gemini_session: Any = None
        self._receiver: asyncio.Task[None] | None = None
        self._stall_watchdog: asyncio.Task[None] | None = None
        self._events: asyncio.Queue[SessionEvent] = asyncio.Queue()
        self._closed = False
        self._call_ended = False

        # soxr.ResampleStream, not stdlib audioop.ratecv - a real incident,
        # not a preemptive swap: the first live call's audio came through
        # noticeably duller than Nova's, and unlike Nova (natively 8kHz
        # in/out, no resampling anywhere) this is the one pipeline that
        # genuinely needs it both directions. audioop.ratecv does simple
        # linear interpolation with no real anti-aliasing filter - a poor
        # fit for send_audio's 8kHz->16kHz upsample and especially
        # _resample_out's 3:1 24kHz->8kHz downsample. soxr is the same
        # polyphase resampler ffmpeg/sox use - see pyproject.toml's own
        # comment. Each instance keeps its own filter state across chunks
        # (that's the whole point of the *Stream class over a one-shot
        # call) so restarting per-chunk never happens and chunk boundaries
        # don't click.
        self._resample_in = soxr.ResampleStream(
            _TWILIO_SAMPLE_RATE_HZ, _INPUT_SAMPLE_RATE_HZ, 1, dtype="int16", quality="HQ"
        )
        # Rates are fixed constants for send_audio (Twilio's 8kHz is never
        # anything else), but the output direction's rate is only learned
        # from the server's first real chunk (see _resample_out) - so this
        # one is built lazily, once that's known, rather than at __init__.
        self._resample_out_stream: soxr.ResampleStream | None = None
        # Learned from the server's own inline_data.mime_type on first
        # audio, not assumed - see _resample_out.
        self._output_sample_rate_hz: int | None = None

        # Assistant reply text fragments for the current turn, flushed as
        # one AssistantTranscript at turn_complete - same accumulate-then-
        # flush shape as Nova Sonic's _pending_assistant, for the same
        # reason (unconfirmed whether this arrives as one chunk or several
        # - see module docstring).
        self._pending_assistant: list[str] = []
        # In-flight tool calls, held so they are not garbage-collected
        # mid-flight.
        self._tool_tasks: set[asyncio.Task[None]] = set()
        self._last_event_at = time.monotonic()
        # See send_audio's own comment - dedups repeated failure logs
        # during a sustained outage instead of one line per audio chunk.
        self._send_audio_failure_logged = False

    # -- lifecycle ------------------------------------------------------

    async def __aenter__(self) -> "_GeminiLiveSession":
        # Imported here, not at module level, mirroring speech_to_speech.py's
        # own reasoning for its AWS SDK imports: this module is only ever
        # imported by a deployment that actually uses it (main.py branches
        # on SPEECH_PROVIDER), so the Nova-only deployment never needs
        # google-genai importable at all.
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=self._api_key)
        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            system_instruction=self._system_prompt,
            tools=(
                [
                    types.Tool(
                        function_declarations=[
                            types.FunctionDeclaration(
                                name=tool.name,
                                description=tool.description,
                                # Reuses ToolSpec.input_schema verbatim - it
                                # is already plain JSON Schema (see
                                # tool_spec.py's own comment on why), and
                                # parameters_json_schema accepts exactly
                                # that, confirmed directly against the real
                                # SDK's FunctionDeclaration fields. No
                                # per-provider schema translation needed.
                                parameters_json_schema=tool.input_schema,
                            )
                            for tool in self._tools
                        ]
                    )
                ]
                if self._tools
                else None
            ),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self._voice_name)
                ),
                language_code=self._language_code,
            ),
            # Empty config objects, not omitted - this is what turns
            # transcription ON at all (confirmed against the real SDK: all
            # fields are optional, so an empty instance still enables the
            # feature at its defaults). Needed for UserTranscript/
            # AssistantTranscript below - without these the DynamoDB
            # session transcript would be silently empty.
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            max_output_tokens=self._max_output_tokens,
            temperature=self._temperature,
        )
        self._connect_cm = self._client.aio.live.connect(model=self._model_id, config=config)
        self._gemini_session = await self._connect_cm.__aenter__()
        self._receiver = asyncio.create_task(self._receive())
        self._stall_watchdog = asyncio.create_task(self._watch_for_stalls())
        await self._trigger_greeting()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for task in (self._receiver, self._stall_watchdog):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        if self._connect_cm is not None:
            try:
                await self._connect_cm.__aexit__(None, None, None)
            except Exception as exc:  # noqa: BLE001 - we're already tearing down, just logged
                log_with_fields(
                    logger,
                    logging.INFO,
                    "Gemini Live connection close raised (already tearing down)",
                    call_id=self._call_id,
                    exception_type=type(exc).__name__,
                    exception_str=str(exc),
                )

    async def _trigger_greeting(self) -> None:
        # UNVERIFIED - see module docstring's greeting section. Sent as a
        # plain user-role turn, the most direct mechanism the SDK exposes
        # for "make the model say something without the caller having
        # spoken first" - not confirmed against a real session yet.
        try:
            await self._gemini_session.send_client_content(
                turns={"role": "user", "parts": [{"text": _GREETING_TRIGGER_TEXT}]},
                turn_complete=True,
            )
        except Exception as exc:  # noqa: BLE001 - logged, not silently swallowed
            log_with_fields(
                logger,
                logging.WARNING,
                "Failed to send the greeting trigger",
                call_id=self._call_id,
                exception_type=type(exc).__name__,
                exception_str=str(exc),
            )

    # -- caller audio in --------------------------------------------------

    async def send_audio(self, pcm: bytes) -> None:
        if self._closed or self._gemini_session is None:
            return
        from google.genai import types

        converted = self._resample_in.resample_chunk(
            np.frombuffer(pcm, dtype=np.int16), last=False
        ).tobytes()
        try:
            await self._gemini_session.send_realtime_input(
                audio=types.Blob(data=converted, mime_type=_INPUT_MIME_TYPE)
            )
        except Exception as exc:  # noqa: BLE001 - logged, not silently swallowed
            # REAL INCIDENT: this used to be `with suppress(Exception)`, and
            # a real call went totally silent after a caller's follow-up
            # question - no tool call, no error, no stall-watchdog nudge -
            # with nothing in the logs to say why. Root cause was never
            # confirmed (this is the one candidate that COULD explain it:
            # outbound audio silently failing to reach Gemini, so it had
            # nothing to respond to and no reason to consider itself
            # "stalled"), but the silent swallow was a genuine blind spot
            # either way. Logged once per failure spell, not once per
            # chunk (Twilio sends audio roughly every 20ms - unconditional
            # per-chunk logging during a sustained outage would flood
            # CloudWatch), and reset once a send succeeds again so a later,
            # separate failure still gets its own log line.
            if not self._send_audio_failure_logged:
                self._send_audio_failure_logged = True
                log_with_fields(
                    logger,
                    logging.WARNING,
                    "Failed to send caller audio to Gemini",
                    call_id=self._call_id,
                    exception_type=type(exc).__name__,
                    exception_str=str(exc),
                )
            return
        self._send_audio_failure_logged = False

    # -- events out ---------------------------------------------------

    def events(self) -> AsyncIterator[SessionEvent]:
        return self._drain()

    async def _drain(self) -> AsyncIterator[SessionEvent]:
        while True:
            event = await self._events.get()
            yield event
            if isinstance(event, SessionClosed):
                return

    async def _receive(self) -> None:
        # CONFIRMED against a real call, not just the reference repo's own
        # code shape: google-genai's session.receive() async generator
        # completes on its own once a model turn finishes - it does NOT
        # keep yielding across turns the way a single long-lived stream
        # would. The first real test call showed exactly this: the
        # greeting played fine, then the call died silently 4-5s in with
        # no error logged anywhere - receive()'s generator had simply
        # ended after the greeting turn, _receive() returned, and
        # call_handler.py logged "Speech-to-speech pump ended
        # unexpectedly". Wrapping in `while True` and re-entering
        # receive() after each turn (the same shape
        # https://github.com/ZackAkil/gemini-live-api-twilio-phone uses)
        # keeps subsequent turns flowing. asyncio.CancelledError from
        # close() still propagates out of whichever await this is
        # suspended in, so this doesn't loop forever past a real shutdown.
        error: BaseException | None = None
        try:
            while True:
                async for message in self._gemini_session.receive():
                    if message.tool_call is None:
                        # Matches Nova Sonic's own reasoning for excluding
                        # usageEvent from stall-liveness: only count real
                        # conversational/tool activity, not every message.
                        self._last_event_at = time.monotonic()
                    await self._handle_message(message)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - reported via SessionClosed, not swallowed
            error = exc
            log_with_fields(
                logger,
                logging.WARNING,
                "Gemini Live stream failed",
                call_id=self._call_id,
                exception_type=type(exc).__name__,
                exception_str=str(exc),
            )
        finally:
            self._events.put_nowait(SessionClosed(error=error))

    async def _handle_message(self, message: Any) -> None:
        if message.tool_call is not None:
            for call in message.tool_call.function_calls or []:
                task = asyncio.create_task(self._dispatch_tool(call))
                self._tool_tasks.add(task)
                task.add_done_callback(self._tool_tasks.discard)
            return

        if message.go_away is not None:
            # No reconnect logic - see module docstring's "still
            # unverified" section on the 15-minute audio session cap.
            log_with_fields(
                logger,
                logging.WARNING,
                "Gemini Live session ending soon (GoAway)",
                call_id=self._call_id,
                time_left=message.go_away.time_left,
            )

        content = message.server_content
        if content is None:
            return

        if content.interrupted:
            # REAL GAP, not previously logged at all: call_handler.py's own
            # handling of Interrupted() (clearing Twilio's playback buffer)
            # has no log line either, so a genuine barge-in and a garbled/
            # truncated reply (see the output_transcription fragment
            # logging below) were previously indistinguishable from the
            # logs alone. pending_chars is what had been accumulated for
            # the CURRENT reply at the moment of interruption - if it's 0,
            # the model hadn't said anything yet this turn; if it's large,
            # a real mid-sentence interruption is a much more likely
            # explanation for a truncated transcript than a model-side bug.
            log_with_fields(
                logger,
                logging.INFO,
                "Barge-in: caller interrupted the model",
                call_id=self._call_id,
                pending_chars=len("".join(self._pending_assistant)),
            )
            self._events.put_nowait(Interrupted())

        if content.input_transcription is not None and content.input_transcription.text:
            log_with_fields(
                logger,
                logging.INFO,
                "Caller speech transcription fragment",
                call_id=self._call_id,
                text=content.input_transcription.text,
            )
            self._events.put_nowait(UserTranscript(text=content.input_transcription.text))

        if content.output_transcription is not None and content.output_transcription.text:
            # Logged per-fragment, not just the assembled result on
            # turn_complete below - added specifically to diagnose a real
            # incident: a persisted transcript line came out garbled
            # ("...I can What would also log a request..."), reading like
            # two competing continuations got concatenated instead of the
            # second replacing the first. _pending_assistant.append()
            # assumes every fragment is purely additive; if Gemini ever
            # sends a revised/overlapping fragment rather than a strictly
            # incremental one, this is what would prove it - the next
            # occurrence should show up here as the raw fragments Gemini
            # actually sent, not just the mangled end result.
            log_with_fields(
                logger,
                logging.INFO,
                "Assistant speech transcription fragment",
                call_id=self._call_id,
                text=content.output_transcription.text,
                fragment_index=len(self._pending_assistant),
            )
            self._pending_assistant.append(content.output_transcription.text)

        if content.model_turn is not None:
            for part in content.model_turn.parts or []:
                inline = part.inline_data
                if inline is not None and inline.data:
                    self._events.put_nowait(AudioChunk(pcm=self._resample_out(inline)))

        if content.turn_complete:
            spoken = "".join(self._pending_assistant).strip()
            fragment_count = len(self._pending_assistant)
            self._pending_assistant = []
            log_with_fields(
                logger,
                logging.INFO,
                "Assistant turn complete",
                call_id=self._call_id,
                fragment_count=fragment_count,
                text=spoken,
            )
            if spoken:
                self._events.put_nowait(AssistantTranscript(text=spoken))

    def _resample_out(self, inline_data: Any) -> bytes:
        rate = _parse_pcm_rate(inline_data.mime_type) or self._output_sample_rate_hz
        if rate is None:
            # Never observed a rate yet and this chunk didn't state one -
            # fall back rather than crash, but this would mean every
            # source consulted while building this (see module docstring)
            # was wrong, which is itself worth knowing about.
            log_with_fields(
                logger,
                logging.WARNING,
                "Gemini output audio chunk has no parseable sample rate, using fallback",
                call_id=self._call_id,
                mime_type=inline_data.mime_type,
                fallback_rate_hz=_FALLBACK_OUTPUT_SAMPLE_RATE_HZ,
            )
            rate = _FALLBACK_OUTPUT_SAMPLE_RATE_HZ
        if self._output_sample_rate_hz is None:
            self._output_sample_rate_hz = rate
            self._resample_out_stream = soxr.ResampleStream(
                rate, _TWILIO_SAMPLE_RATE_HZ, 1, dtype="int16", quality="HQ"
            )
            log_with_fields(
                logger,
                logging.INFO,
                "Gemini output audio sample rate observed",
                call_id=self._call_id,
                rate_hz=rate,
            )
        elif rate != self._output_sample_rate_hz:
            log_with_fields(
                logger,
                logging.WARNING,
                "Gemini output audio sample rate changed mid-session",
                call_id=self._call_id,
                previous_rate_hz=self._output_sample_rate_hz,
                new_rate_hz=rate,
            )
            self._output_sample_rate_hz = rate
            # New ratio needs a new stream (soxr.ResampleStream's in/out
            # rates are fixed at construction) - this drops the old
            # stream's filter state exactly at this boundary, same
            # small, accepted discontinuity the previous audioop-based
            # code had if this (undocumented, never yet observed) case
            # ever actually fires.
            self._resample_out_stream = soxr.ResampleStream(
                rate, _TWILIO_SAMPLE_RATE_HZ, 1, dtype="int16", quality="HQ"
            )
        assert self._resample_out_stream is not None
        return self._resample_out_stream.resample_chunk(
            np.frombuffer(inline_data.data, dtype=np.int16), last=False
        ).tobytes()

    # -- tools ------------------------------------------------------------

    async def _dispatch_tool(self, call: Any) -> None:
        from google.genai import types

        tool = self._tools_by_name.get(call.name or "")
        args = call.args or {}
        started_at = time.monotonic()
        try:
            if tool is None:
                raise ValueError(f"unknown tool: {call.name}")
            # Same to_thread + timeout reasoning as Nova Sonic's dispatch -
            # every tool here does blocking I/O, and a tool that never
            # returns must not be able to wedge the call. gemini-3.1-
            # flash-live-preview's function calling is synchronous (the
            # model waits for the response - confirmed against the real
            # SDK/docs, see module docstring), so this timeout is what
            # bounds that wait, the same role it plays for Nova.
            result = await asyncio.wait_for(
                asyncio.to_thread(tool.execute, args, self._call_id),
                timeout=_TOOL_TIMEOUT_SECONDS,
            )
            status = "success"
        except TimeoutError:
            result = json.dumps(
                {
                    "error": f"The {call.name} lookup timed out. Tell the caller you "
                    "could not retrieve it right now."
                }
            )
            status = "timeout"
        except Exception as exc:  # noqa: BLE001 - reported to the model, never swallowed
            result = json.dumps({"error": f"Tool execution failed: {exc}"})
            status = "error"

        log_with_fields(
            logger,
            logging.INFO,
            "Tool executed",
            call_id=self._call_id,
            tool_name=call.name,
            duration_ms=(time.monotonic() - started_at) * 1000,
            status=status,
            tool_input=json.dumps(args)[:200],
        )

        try:
            await self._gemini_session.send_tool_response(
                function_responses=[
                    types.FunctionResponse(
                        id=call.id, name=call.name, response=self._as_response_dict(result)
                    )
                ]
            )
        except Exception as exc:  # noqa: BLE001 - logged, not silently swallowed
            # Function calling for this model is synchronous/blocking (see
            # module docstring) - if the result never reaches Gemini, it
            # has no way to know the call ever finished and may just wait.
            log_with_fields(
                logger,
                logging.WARNING,
                "Failed to send a tool result back to Gemini",
                call_id=self._call_id,
                tool_name=call.name,
                exception_type=type(exc).__name__,
                exception_str=str(exc),
            )

        if tool is not None and tool.terminal:
            self._call_ended = True
            log_with_fields(
                logger,
                logging.INFO,
                "Terminal tool executed",
                call_id=self._call_id,
                tool_name=call.name,
            )

    @staticmethod
    def _as_response_dict(result: str) -> dict[str, Any]:
        """Gemini's FunctionResponse.response is typed as a dict, not a
        string - unlike Nova Sonic's toolResult.content (a stringified
        JSON object, needing speech_to_speech.py's own _as_json_object
        boundary fix), so most of this codebase's tools.py results
        (already json.dumps'd) parse straight through. search_knowledge_base
        is the one exception - it returns plain retrieved-passage prose,
        not JSON (the same real incident that took down a whole Nova call
        before _as_json_object existed - see that function's own comment).
        Wrapping anything that doesn't parse as a JSON object under a
        "result" key, rather than assuming every tool result is JSON,
        covers it the same defensive way."""
        try:
            parsed = json.loads(result)
        except (json.JSONDecodeError, TypeError):
            return {"result": result}
        return parsed if isinstance(parsed, dict) else {"result": result}

    # -- stall watchdog -----------------------------------------------

    async def _watch_for_stalls(self) -> None:
        """Same shape and reasoning as Nova Sonic's _watch_for_stalls -
        kept because a silently-dead stream is an infra failure mode
        independent of which model is on the other end of it, not a
        Nova-specific compensation. See speech_to_speech.py's own comment
        for the real incident (77s of silence) this pattern exists for."""
        nudged = False
        while not self._closed:
            await asyncio.sleep(1.0)
            silent_for = time.monotonic() - self._last_event_at
            if silent_for < _SILENCE_NUDGE_SECONDS:
                nudged = False
                continue
            if not nudged:
                nudged = True
                log_with_fields(
                    logger,
                    logging.INFO,
                    "Model has gone quiet, nudging it",
                    call_id=self._call_id,
                    silent_for_seconds=round(silent_for, 1),
                )
                try:
                    await self._gemini_session.send_client_content(
                        turns={"role": "user", "parts": [{"text": _SILENCE_NUDGE_TEXT}]},
                        turn_complete=True,
                    )
                except Exception as exc:  # noqa: BLE001 - logged, not silently swallowed
                    log_with_fields(
                        logger,
                        logging.WARNING,
                        "Failed to send the silence nudge",
                        call_id=self._call_id,
                        exception_type=type(exc).__name__,
                        exception_str=str(exc),
                    )
                continue
            if silent_for >= _SESSION_STALL_SECONDS:
                log_with_fields(
                    logger,
                    logging.WARNING,
                    "Gemini Live session stalled - no model output, ending the call",
                    call_id=self._call_id,
                    silent_for_seconds=round(silent_for, 1),
                )
                self._events.put_nowait(
                    SessionClosed(error=TimeoutError("Gemini Live session stalled"))
                )
                return
