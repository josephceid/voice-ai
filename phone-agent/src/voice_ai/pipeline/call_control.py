"""Ending a call for real - not a swappable pipeline interface (same
reasoning as recording.py: this talks directly to Twilio's own REST API,
which the rest of the pipeline never does).
"""

import logging
import time

from voice_ai.logging_utils import log_with_fields

logger = logging.getLogger(__name__)

# The model tends to speak its goodbye line and call end_call in the same
# turn (matches observed behaviour elsewhere - e.g. "Let me look that up
# for you" followed immediately by a tool call). But this executes in
# the session's tool-dispatch thread (pipeline/speech_to_speech.py), with no
# visibility into whether _speak() has actually finished writing that
# goodbye audio to the WebSocket on the main event loop - hanging up
# immediately risks cutting it off mid-sentence, the same class of timing
# bug barge-in hit repeatedly this project. A duration-aware fix (like
# PlaybackState's) isn't available here - this tool has no access to
# call_handler.py's per-call playback state, and giving it that would
# break the "tool-use stays internal to the session" design. A fixed
# delay is a heuristic, not a guarantee, but reasonable given the system
# prompt keeps every reply to 1-2 short sentences.
_HANGUP_DELAY_SECONDS = 4.0


class CallTerminator:
    """Ends a live call via Twilio's REST API (Update a Call, Status=completed)."""

    def __init__(self, account_sid: str, auth_token: str) -> None:
        from twilio.rest import Client

        self._client = Client(account_sid, auth_token)

    def end_call(self, call_sid: str) -> None:
        # Ending the call is a nice-to-have, not core functionality - if it
        # fails, the caller just hangs up manually themselves, same as
        # happens on every call today. Never let it break anything upstream.
        try:
            time.sleep(_HANGUP_DELAY_SECONDS)
            self._client.calls(call_sid).update(status="completed")
        except Exception as exc:  # noqa: BLE001 - logged, not propagated
            log_with_fields(
                logger,
                logging.WARNING,
                "Failed to end call",
                call_id=call_sid,
                exception_type=type(exc).__name__,
                exception_str=str(exc),
            )
