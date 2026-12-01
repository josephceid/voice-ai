"""Wires one Twilio Media Streams call to one speech-to-speech session.

One CallHandler.handle() coroutine runs per WebSocket connection (i.e. per
call). It does two things concurrently:
  1. Twilio -> model: decode inbound mu-law to PCM and forward it.
  2. Model -> Twilio: encode PCM replies back to mu-law and write them,
     clearing Twilio's playback buffer when the caller barges in, and
     recording both sides of the conversation to DynamoDB.

This module used to be 950 lines and was, by a wide margin, the most
bug-dense file in the project. Almost all of that was machinery
reconstructing things a speech-to-speech model does natively, and every
piece of it was a real production incident rather than speculative
engineering:

  - `webrtcvad` + `BargeInDetector` + `_BARGE_IN_GRACE_PERIOD_SECONDS` +
    `_BARGE_IN_CONSECUTIVE_SPEECH_FRAMES_REQUIRED` + a `vad_aggressiveness`
    setting, all trying to decide when the caller was interrupting. Three
    separate rounds of threshold tuning never fully worked: the last
    diagnosis proved, from a channel-separated recording, that `webrtcvad`
    was classifying Twilio's own comfort-noise floor as speech.
  - `_should_forward_to_stt` + `_POST_PLAYBACK_ECHO_COOLDOWN_SECONDS` +
    `PlaybackState`'s audio-duration-based playback-end estimation, which
    existed to stop the assistant's own voice echoing off the caller's
    handset and being transcribed as caller speech. It also, twice,
    swallowed genuine caller speech - once losing two "Yes" confirmations
    and stalling the call for 22 seconds.
  - `_coalesce_final_transcripts` + `_UTTERANCE_SILENCE_SECONDS`, which
    re-implemented "wait for real silence" on top of Amazon Transcribe's
    endpointing because Transcribe finalized a caller's order number
    mid-pause and offered no sensitivity knob. It cost 1.2 seconds on
    every single reply.
  - `_sentence_chunks` + `_speak` + per-sentence TTS pacing, plus their
    accumulated guards against empty chunks, punctuation-only chunks and
    non-Latin-script chunks.

The model now hears the caller directly and speaks directly, so all of it
is gone. What remains here is transport: mu-law at the boundary, and the
call's own lifecycle. Note that echo suppression is genuinely absent
rather than reimplemented - the model is expected to handle hearing itself,
which is the one behaviour from the old design not yet proven on a real
phone call.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from typing import Any

from fastapi import WebSocketDisconnect

from voice_ai.audio_codec import pcm16_to_ulaw, ulaw_to_pcm16
from voice_ai.logging_utils import bind_call_id, log_with_fields, unbind_call_id
from voice_ai.media_ingress import TwilioMediaStreamConnection, decode_inbound_media
from voice_ai.pipeline.session import SessionStore, Turn
from voice_ai.pipeline.speech_to_speech import (
    AssistantTranscript,
    AudioChunk,
    Interrupted,
    SessionClosed,
    SpeechToSpeech,
    UserTranscript,
)

logger = logging.getLogger(__name__)


def _is_connection_closed_error(exc: BaseException) -> bool:
    """Whether an exception means "the WebSocket is gone" rather than
    something worth reporting as a fault.

    Two distinct shapes, both observed on real calls where the caller hung
    up mid-reply: a Starlette `WebSocketDisconnect`, and a bare
    `RuntimeError` from sending on an already-closed socket. There is no
    common base class covering both, so the RuntimeError case is matched
    on Starlette's own fixed message text - checked against the real
    exception, not guessed.
    """
    if isinstance(exc, WebSocketDisconnect):
        return True
    return isinstance(exc, RuntimeError) and 'Cannot call "send"' in str(exc)


# REAL INCIDENT, not preemptive (see handle()'s finally block): a real
# Gemini call's transcript stopped several seconds before the call
# actually ended - the caller and the model both kept talking, none of it
# persisted. Root cause: Twilio's "stop" event (which fires the moment a
# hangup - e.g. end_call's own REST call - takes effect) used to trigger
# an immediate pump.cancel(), with no regard for whether the model's last
# reply (and the caller's reply to it) had already reached a
# turn_complete and been flushed into the session's event queue. Losing
# the last exchange of a call is worse than a short, fixed extra delay on
# every single hangup - unconfirmed by ear against a live call yet
# whether this specific duration is long enough in practice.
_TEARDOWN_GRACE_SECONDS = 1.5
# Bounds how long to let the pump keep draining once the session has
# actually been closed (see the reordering in handle()'s finally block) -
# pump is only supposed to end this way, by consuming the SessionClosed
# event close() produces, so this should resolve almost immediately in
# practice. Bounded rather than awaited indefinitely for the same "never
# trust a background task to end itself" reasoning as the outer
# asyncio.wait() race in handle()'s main loop - a provider bug could in
# principle still leave it hanging (this project has already had one real
# instance of a provider's event stream not behaving as documented - see
# gemini_live.py's own module docstring).
_PUMP_DRAIN_TIMEOUT_SECONDS = 2.0


class CallHandler:
    def __init__(
        self,
        speech_to_speech: SpeechToSpeech,
        session_store: SessionStore,
        expected_token: str,
    ) -> None:
        self._speech_to_speech = speech_to_speech
        self._session_store = session_store
        self._expected_token = expected_token

    async def handle(self, connection: TwilioMediaStreamConnection) -> None:
        call_id: str | None = None
        call_id_token = None
        session: Any = None
        pump: asyncio.Task[None] | None = None

        try:
            while True:
                if pump is not None:
                    # Race the next Twilio event against the model-side
                    # pump. The pump finishing early is always abnormal -
                    # it is only supposed to end when the call does - and
                    # if it does end early the caller is left connected to
                    # a service that can no longer hear or answer them.
                    # A real incident on the previous pipeline did exactly
                    # that: the speech stream died mid-call and the
                    # WebSocket stayed open with the caller talking into
                    # silence, the session row stuck "in_progress" forever,
                    # and not one line in the logs. Ending the call is a
                    # better outcome than an indefinitely silent one.
                    read_task: asyncio.Task[dict[str, Any]] = asyncio.ensure_future(
                        connection.read_event()
                    )
                    done, _pending = await asyncio.wait(
                        {read_task, pump}, return_when=asyncio.FIRST_COMPLETED
                    )
                    if read_task not in done:
                        read_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await read_task
                        log_with_fields(
                            logger,
                            logging.WARNING,
                            "Speech-to-speech pump ended unexpectedly mid-call, ending the call",
                            call_id=call_id,
                        )
                        break
                    event = read_task.result()
                else:
                    event = await connection.read_event()
                kind = event.get("event")

                if kind == "start":
                    # Twilio's <Stream url> does not support query string
                    # parameters (confirmed against Twilio's docs), so the
                    # auth token arrives here instead, in the `start`
                    # event's customParameters, set via a <Parameter> child
                    # of <Stream> in main.py's /twiml response. The check
                    # therefore cannot happen before the WebSocket is
                    # accepted, unlike a typical bearer-token check.
                    custom_params = event["start"].get("customParameters", {})
                    if custom_params.get("token") != self._expected_token:
                        logger.warning("Rejected call: missing or invalid token")
                        await connection.close()
                        return

                    call_id = event["start"]["callSid"]
                    connection.stream_sid = event["start"]["streamSid"]
                    connection.call_sid = call_id
                    call_id_token = bind_call_id(call_id)
                    logger.info("Call started")
                    # Twilio's `From` can be a non-numeric string such as
                    # "anonymous" for withheld caller ID - stored as-is,
                    # with no validation, same as the portal displays it.
                    await self._session_store.create_session(
                        call_id, caller_number=custom_params.get("from")
                    )
                    session = await self._speech_to_speech.session(call_id).__aenter__()
                    pump = asyncio.create_task(self._pump_replies(session, connection, call_id))

                elif kind == "media":
                    if session is not None:
                        await session.send_audio(ulaw_to_pcm16(decode_inbound_media(event)))

                elif kind == "stop":
                    break

                # "connected" (handshake) and "mark" (playback ack) events
                # need no action.

        finally:
            if session is not None:
                # Give any final in-flight model turn a brief, bounded
                # window to arrive and get transcribed before tearing
                # anything down - see _TEARDOWN_GRACE_SECONDS' own
                # comment for the real incident this addresses.
                await asyncio.sleep(_TEARDOWN_GRACE_SECONDS)
                # Close the session (and so produce its final
                # SessionClosed event) BEFORE touching pump, not after -
                # the old order cancelled pump first, which could discard
                # events already sitting in the session's queue that pump
                # simply hadn't drained yet. Never allowed to prevent the
                # session row from being closed out below - the caller
                # has usually already hung up by now, so a teardown
                # failure here is expected rather than exceptional.
                with suppress(Exception):
                    await session.__aexit__(None, None, None)
            if pump is not None:
                try:
                    await asyncio.wait_for(pump, timeout=_PUMP_DRAIN_TIMEOUT_SECONDS)
                except TimeoutError:
                    # wait_for already cancels the inner task on timeout
                    # and waits for that cancellation to finish before
                    # raising (Python 3.8+ semantics) - this is only a
                    # defensive fallback, not relied on to do the actual
                    # cancelling.
                    pump.cancel()
                    with suppress(asyncio.CancelledError):
                        await pump
            if call_id is not None:
                await self._session_store.end_session(call_id)
                logger.info("Call ended")
            if call_id_token is not None:
                unbind_call_id(call_id_token)

    async def _pump_replies(
        self,
        session: Any,
        connection: TwilioMediaStreamConnection,
        call_id: str,
    ) -> None:
        """Model -> Twilio: audio out, barge-in, and the stored transcript."""
        try:
            async for event in session.events():
                match event:
                    case AudioChunk(pcm=pcm):
                        await connection.write_audio(pcm16_to_ulaw(pcm))

                    case Interrupted():
                        # The model has already stopped generating; this
                        # drops whatever Twilio still has buffered but has
                        # not yet played. Nova Sonic generates faster than
                        # real time, so without this the caller keeps
                        # hearing the interrupted reply for as long as the
                        # buffer lasts.
                        # Previously unlogged here too (the provider-side
                        # log in gemini_live.py's _handle_message records
                        # when the interruption was detected; this one
                        # records that Twilio's buffer was actually
                        # cleared in response - the two can be correlated
                        # if a reply ever looks cut off with no clear
                        # buffer-clear following it).
                        logger.info("Barge-in: clearing Twilio's playback buffer")
                        await connection.clear()

                    case UserTranscript(text=text):
                        await self._session_store.append_turn(call_id, Turn(role="user", text=text))

                    case AssistantTranscript(text=text):
                        # Unlike the previous pipeline, the greeting IS
                        # recorded here. It used to be excluded to match
                        # the behaviour of Twilio's native <Say>, which
                        # spoke it before our code was even involved; now
                        # that it comes through the same path as every
                        # other reply, excluding it would mean
                        # special-casing it, and keeping it gives anyone
                        # reviewing a call direct evidence that the
                        # "this call may be recorded" disclosure was made.
                        await self._session_store.append_turn(
                            call_id, Turn(role="assistant", text=text)
                        )

                    case SessionClosed(error=error):
                        if error is not None:
                            log_with_fields(
                                logger,
                                logging.WARNING,
                                "Speech-to-speech session closed with an error",
                                call_id=call_id,
                                exception_type=type(error).__name__,
                                exception_str=str(error),
                            )
                        return
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - logged, never allowed to kill the call silently
            if _is_connection_closed_error(exc):
                # The caller hung up. Normal, not a fault - logged at INFO
                # so it does not read like a failure in the logs.
                log_with_fields(
                    logger,
                    logging.INFO,
                    "Connection closed while writing a reply",
                    call_id=call_id,
                    exception_type=type(exc).__name__,
                )
                return
            log_with_fields(
                logger,
                logging.WARNING,
                "Failed while writing a reply",
                call_id=call_id,
                exception_type=type(exc).__name__,
                exception_str=str(exc),
            )
