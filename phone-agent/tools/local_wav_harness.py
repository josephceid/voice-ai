#!/usr/bin/env python3
"""Runs the speech-to-speech pipeline against a WAV file, without a real
phone call or Twilio in the loop.

Usage:
    python -m tools.local_wav_harness path/to/caller.wav path/to/reply.wav

Requires AWS credentials with `bedrock:InvokeModelWithBidirectionalStream`
on the Nova Sonic model in `speech_model_region` (eu-north-1), plus
whatever the wired-up tools need - the same permissions the deployed task
role has, see infra/infra/compute_stack.py.

Input WAV must be mono, 16-bit PCM, 8000Hz (telephony format - exactly what
Twilio delivers once audio_codec.py has decoded its mu-law). Convert with:
    ffmpeg -i input.mp3 -ar 8000 -ac 1 -sample_fmt s16 caller.wav

The audio is streamed at real time on purpose, not as fast as possible:
the model's own endpointing decides when the caller has stopped talking, so
feeding a file instantly would collapse the pauses that decision depends on
and produce behaviour a real call would never show. For the same reason the
harness sends a few seconds of leading silence first - a real Twilio stream
delivers frames from the moment the call connects, and that is what
prompts the greeting.

This deliberately runs with the mock tool backends rather than live
Shopify/Ship24 credentials, so it exercises conversation behaviour without
touching real customer data. Swap in the real lookups if that is what you
are testing.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
import wave

from voice_ai.config import settings
from voice_ai.pipeline.speech_to_speech import (
    AssistantTranscript,
    AudioChunk,
    Interrupted,
    NovaSonicSpeechToSpeech,
    SessionClosed,
    UserTranscript,
)

FRAME_BYTES = 320  # 20ms @ 8kHz/16-bit mono
FRAME_SECONDS = 0.02
LEADING_SILENCE_SECONDS = 2.0


class _NullSessionStore:
    """Absorbs the session writes the order-status tools make, so the
    harness can run without touching the real sessions table."""

    def record_order_lookup_sync(self, call_id: str, order_number: str, outcome: str) -> None:
        print(f"  [session] order_number={order_number} outcome={outcome}")


def _read_pcm(wav_path: str) -> bytes:
    with wave.open(wav_path, "rb") as wav_file:
        actual = (wav_file.getframerate(), wav_file.getnchannels(), wav_file.getsampwidth())
        expected = (settings.sample_rate_hz, 1, 2)
        if actual != expected:
            sys.exit(
                f"{wav_path}: expected {expected} (rate, channels, sample width), got {actual}. "
                "Convert with: ffmpeg -i in.wav -ar 8000 -ac 1 -sample_fmt s16 out.wav"
            )
        return wav_file.readframes(wav_file.getnframes())


def _write_pcm(wav_path: str, pcm: bytes) -> None:
    with wave.open(wav_path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(settings.sample_rate_hz)
        wav_file.writeframes(pcm)


async def _run(caller_wav: str, reply_wav: str, greeting: str, system_prompt: str) -> None:
    # Imported here, not at module scope, so `--help` works without the
    # full runtime configuration present.
    from voice_ai.pipeline.call_control import CallTerminator
    from voice_ai.pipeline.tools import (
        CallbackStore,
        LoggingTrackingEmailSender,
        MockOrderLookup,
        MockTrackingLookup,
        build_order_status_tools,
    )

    tools = build_order_status_tools(
        order_lookup=MockOrderLookup(),
        email_sender=LoggingTrackingEmailSender(),
        callback_store=CallbackStore(
            table_name=settings.callback_requests_table_name, region=settings.aws_region
        ),
        call_terminator=CallTerminator(
            account_sid=settings.twilio_account_sid, auth_token=settings.twilio_auth_token
        ),
        tracking_lookup=MockTrackingLookup(),
        # A stub rather than a real SessionStore: the harness has no
        # session row to update, and it should not write to the shared
        # dev sessions table just because someone ran it locally.
        session_store=_NullSessionStore(),  # type: ignore[arg-type]
    )

    speech = NovaSonicSpeechToSpeech(
        region=settings.speech_model_region,
        model_id=settings.speech_model_id,
        voice_id=settings.speech_voice_id,
        system_prompt=system_prompt,
        greeting=greeting,
        tools=tools,
        endpointing_sensitivity=settings.speech_endpointing_sensitivity,
        max_tokens=settings.speech_max_output_tokens,
    )

    reply_pcm = bytearray()

    async with speech.session("local-harness") as session:

        async def drain() -> None:
            async for event in session.events():
                match event:
                    case UserTranscript(text=text):
                        print(f"  caller    > {text}")
                    case AssistantTranscript(text=text):
                        print(f"  assistant > {text}")
                    case AudioChunk(pcm=pcm):
                        reply_pcm.extend(pcm)
                    case Interrupted():
                        print("  --- barge-in: playback cleared ---")
                    case SessionClosed(error=error):
                        if error is not None:
                            print(f"  !!! session closed with error: {error}")
                        return

        drain_task = asyncio.create_task(drain())

        silence = b"\x00" * FRAME_BYTES
        for _ in range(int(LEADING_SILENCE_SECONDS / FRAME_SECONDS)):
            await session.send_audio(silence)
            await asyncio.sleep(FRAME_SECONDS)

        pcm = _read_pcm(caller_wav)
        for offset in range(0, len(pcm), FRAME_BYTES):
            await session.send_audio(pcm[offset : offset + FRAME_BYTES])
            await asyncio.sleep(FRAME_SECONDS)

        # Trailing silence so the model's endpointing fires and it answers.
        for _ in range(int(3.0 / FRAME_SECONDS)):
            await session.send_audio(silence)
            await asyncio.sleep(FRAME_SECONDS)

        await asyncio.sleep(5)
        drain_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await drain_task

    if not reply_pcm:
        sys.exit("No audio came back - see the transcript above for why.")
    _write_pcm(reply_wav, bytes(reply_pcm))
    print(f"\nWrote {len(reply_pcm) / 2 / settings.sample_rate_hz:.2f}s of reply to {reply_wav}")
    print(
        "To check the reply actually says the words (log timings cannot tell "
        "speech from gibberish - see CLAUDE.md), read it back through "
        "Transcribe:\n"
        "  aws s3 cp reply.wav s3://<bucket>/check.wav && "
        "aws transcribe start-transcription-job --language-code en-GB ..."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("caller_wav", help="8kHz mono 16-bit PCM WAV of the caller speaking")
    parser.add_argument("reply_wav", help="where to write the assistant's spoken reply")
    args = parser.parse_args()

    from voice_ai.main import _GREETING, SYSTEM_PROMPT

    asyncio.run(_run(args.caller_wav, args.reply_wav, _GREETING, SYSTEM_PROMPT))


if __name__ == "__main__":
    main()
