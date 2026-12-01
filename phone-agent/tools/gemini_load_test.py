#!/usr/bin/env python3
"""Load-tests the Gemini Live API's own concurrency limit directly - opens
N concurrent sessions against the real Gemini Live API and reports how
many actually get a response versus how many are rejected, to find this
API key's real concurrent-session ceiling empirically rather than
guessing. Google's per-tier concurrent-session limits for the Live API
are not published for the free tier the way RPM/TPM limits are (confirmed
by checking ai.google.dev/gemini-api/docs/rate-limits directly - it
points at the account-specific, login-gated aistudio.google.com/rate-limit
page instead) - third-party reports describe 50 concurrent connections at
paid Tier 1 and up to 1,000 at Tier 2/PayGo, but say nothing concrete
about the free tier this project's spike currently uses. This tool exists
to settle it directly against the real key rather than keep guessing.

Usage:
    GEMINI_API_KEY=... python -m tools.gemini_load_test --concurrency 20

Deliberately bypasses Twilio and this project's own deployed ECS service
entirely - it isolates "how many simultaneous Gemini Live sessions can
this API key open" from "how many simultaneous phone calls can our own
infra handle", which is a separate and much easier question answered by
infra/infra/gemini_compute_stack.py's desired_count/fargate_cpu/
fargate_memory instead, not by this tool.

No caller audio is sent and no real business tools are wired in - opening
a session alone triggers the same greeting mechanism a real call gets
(see gemini_live.py's _trigger_greeting), so a successful session shows
up as a real AudioChunk/AssistantTranscript event with no WAV file
needed. This measures connection/capacity limits, not conversational
behaviour, and touches no real Shopify/Ship24/DynamoDB state - safe to
run against the real API key with no side effects beyond Gemini Live
API usage/cost for the sessions actually opened.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
import time
from collections import Counter
from dataclasses import dataclass

from voice_ai.config import settings
from voice_ai.pipeline.gemini_live import GeminiLiveSpeechToSpeech
from voice_ai.pipeline.speech_to_speech import (
    AssistantTranscript,
    AudioChunk,
    SessionClosed,
    SpeechToSpeechSession,
)

# Generous but bounded - a real rejection (a 429/RESOURCE_EXHAUSTED-style
# error) should surface almost immediately at connect time, not need a
# long wait; this mostly bounds how long a session that's simply slow to
# start speaking gets before being counted as a failure.
_RESPONSE_TIMEOUT_SECONDS = 15.0
# How long a successful session stays open after its first response,
# so the test measures genuinely overlapping concurrent sessions (like
# overlapping real phone calls would be) rather than a burst of quick
# connect-then-disconnect cycles that never overlap in practice.
_HOLD_OPEN_SECONDS = 5.0


@dataclass
class _LoadTestResult:
    index: int
    success: bool
    time_to_first_response: float | None = None
    error: str | None = None


async def _run_one_session(speech: GeminiLiveSpeechToSpeech, index: int) -> _LoadTestResult:
    call_id = f"load-test-{index}"
    started_at = time.monotonic()
    time_to_first_response: float | None = None
    error: str | None = None
    done = asyncio.Event()

    async def drain(session: SpeechToSpeechSession) -> None:
        nonlocal time_to_first_response, error
        async for event in session.events():
            match event:
                case AudioChunk() | AssistantTranscript():
                    if time_to_first_response is None:
                        time_to_first_response = time.monotonic() - started_at
                        done.set()
                case SessionClosed(error=session_error):
                    if session_error is not None:
                        error = f"{type(session_error).__name__}: {session_error}"
                    done.set()
                    return

    try:
        async with speech.session(call_id) as session:
            drain_task = asyncio.create_task(drain(session))
            try:
                await asyncio.wait_for(done.wait(), timeout=_RESPONSE_TIMEOUT_SECONDS)
            except TimeoutError:
                error = f"no response within {_RESPONSE_TIMEOUT_SECONDS}s"
            if time_to_first_response is not None:
                await asyncio.sleep(_HOLD_OPEN_SECONDS)
            drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await drain_task
    except Exception as exc:  # noqa: BLE001 - a real concurrency-limit rejection
        # is expected to surface here, at connect time, as some flavour of
        # exception from the SDK - captured as this session's own result,
        # never allowed to kill the other N-1 sessions running alongside it.
        error = error or f"{type(exc).__name__}: {exc}"

    return _LoadTestResult(
        index=index,
        success=time_to_first_response is not None,
        time_to_first_response=time_to_first_response,
        error=error,
    )


async def _run(concurrency: int) -> None:
    # Imported here, not at module scope, so `--help` works without the
    # full runtime configuration present - same reasoning as
    # local_wav_harness.py's own deferred imports.
    from voice_ai.main import _GREETING, SYSTEM_PROMPT

    if not settings.gemini_api_key:
        sys.exit("GEMINI_API_KEY is not set - see config.py's own comment for where to get one.")

    # One shared instance, N sessions - matches how main.py's
    # build_call_handler() wires exactly one GeminiLiveSpeechToSpeech for
    # every real call too; .session(call_id) is what actually opens a new
    # connection, not the constructor.
    speech = GeminiLiveSpeechToSpeech(
        api_key=settings.gemini_api_key,
        model_id=settings.gemini_model_id,
        voice_name=settings.gemini_voice_name,
        language_code=settings.gemini_language_code,
        system_prompt=SYSTEM_PROMPT,
        greeting=_GREETING,
        tools=[],  # deliberately none - see module docstring
        max_output_tokens=settings.gemini_max_output_tokens,
    )

    print(
        f"Opening {concurrency} concurrent Gemini Live sessions against "
        f"{settings.gemini_model_id}..."
    )
    started_at = time.monotonic()
    results = await asyncio.gather(*(_run_one_session(speech, i) for i in range(concurrency)))
    elapsed = time.monotonic() - started_at

    successes = [r for r in results if r.success]
    failures = [r for r in results if not r.success]

    print(
        f"\n{len(successes)}/{concurrency} sessions got a real response within "
        f"{_RESPONSE_TIMEOUT_SECONDS}s (total wall time {elapsed:.1f}s)"
    )
    if successes:
        times = [
            r.time_to_first_response for r in successes if r.time_to_first_response is not None
        ]
        print(
            f"  time to first response: min={min(times):.2f}s max={max(times):.2f}s "
            f"avg={sum(times) / len(times):.2f}s"
        )
    if failures:
        print(f"\n{len(failures)} sessions failed:")
        for r in sorted(failures, key=lambda r: r.index):
            print(f"  [{r.index}] {r.error}")
        # Grouped by exact error text so a shared rejection reason across
        # many sessions (e.g. everything past #15 hitting the identical
        # message) is an obvious concurrency-limit signal, not something
        # to spot by eye across a long list.
        counts = Counter(r.error for r in failures)
        print("\nFailure reasons:")
        for reason, count in counts.most_common():
            print(f"  {count}x: {reason}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=20,
        help="number of simultaneous sessions to open (default: 20, comfortably above "
        "a hypothesised limit of 15)",
    )
    args = parser.parse_args()
    asyncio.run(_run(args.concurrency))


if __name__ == "__main__":
    main()
