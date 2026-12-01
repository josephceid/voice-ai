"""Speech-to-speech: audio in, audio out, one model.

Replaces the entire VAD -> STT -> LLM -> TTS pipeline (pipeline/vad.py,
stt.py, llm.py, tts.py, all now deleted) with a single Amazon Nova 2 Sonic
bidirectional stream. The model hears the caller's audio directly and
speaks back directly, which is what removes the whole class of bugs this
project spent most of its life on: barge-in detection, VAD tuning,
post-playback echo cooldowns, utterance coalescing, sentence chunking and
TTS pacing were all our own reconstructions of things the model now does
natively, and each one was a real, repeated production incident (see
CLAUDE.md's history, kept because the reasoning still explains what to
check when something sounds wrong).

Facts below were confirmed against the real service before this was
written, not taken from documentation alone:

  - **Region is eu-north-1 (Stockholm), not eu-west-2 (London).** Nova 2
    Sonic is genuinely absent from eu-west-2 - verified with
    `bedrock list-foundation-models` across every EU region: only
    eu-north-1 has it (`amazon.nova-2-sonic-v1:0`). Stockholm was chosen
    over us-east-1 (which also has it) to keep call audio inside the EU;
    it also costs ~30-40ms RTT from London instead of ~80-90ms
    transatlantic. Everything else in this system stays in eu-west-2, so
    this is the one deliberate cross-region call in the stack.
  - **8kHz in and 8kHz out both work**, which is why there is still no
    resampler anywhere in this codebase: Twilio Media Streams is 8kHz
    mu-law, audio_codec.py converts mu-law <-> PCM16 at the boundary, and
    both directions hand Nova Sonic exactly the rate it already wants. A
    previous provider (self-hosted Kokoro) was rejected partly for
    forcing a 24kHz resample; this one needs none.
  - **`amy` is the only en-GB voice** (confirmed against the model's own
    voice table) - the same British female voice this project was already
    using via Polly, so the switch is not audible as a voice change.
  - **The SDK is `aws-sdk-bedrock-runtime`, not boto3.** boto3 lists
    `InvokeModelWithBidirectionalStream` in its service model but exposes
    no client method for it (confirmed by introspection: the operation is
    in `client._service_model.operation_names`, the method is not on the
    client). Bidirectional streaming additionally requires the **CRT**
    transport - the SDK rejects its own default aiohttp transport with
    `UnsupportedTransportError`, so `smithy-http[awscrt]` (a compiled C
    extension) is a hard runtime dependency, not an optional accelerator.
  - The SDK is pre-1.0 (0.11.x). Its config must be built with
    `await AsyncBedrockRuntimeConfig.resolve(...)`, not constructed
    directly, and `SigV4AuthScheme` requires an explicit
    `service="bedrock"`. Both are enforced at runtime by the SDK itself
    and both changed the call shape here, so pin the version.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from voice_ai.logging_utils import log_with_fields
from voice_ai.pipeline.tool_spec import ToolSpec

logger = logging.getLogger(__name__)

# The direct successor to the old call_handler._MAX_SPOKEN_SENTENCES_PER_REPLY.
# The model emits one AUDIO content block per spoken sentence, so counting
# those within a turn caps reply length on exactly the same boundary the old
# text pipeline used - whole sentences, never mid-word - without needing to
# re-derive sentence splitting from audio.
#
# Still needed despite the model change. Prompt wording alone failed to hold
# reply length three separate times across three different models (a 8.5s
# sentence, then a 47.5s one, then a four-sentence 19s answer), which is why
# the deterministic cap was introduced in the first place; a real Nova Sonic
# session confirmed the same failure mode is present here, producing a
# rambling five-sentence 29.8-second reply that also invented a request for
# the caller's full name and email address. The cost of over-long replies is
# not just tedium: on the old pipeline a 19s reply pushed the caller's answer
# outside the window the system was listening in, and the call stalled.
_MAX_SPOKEN_SENTENCES_PER_REPLY = 3

# Hard ceiling on how long one tool may take before the model is told it
# failed. Chosen above every tool's own request timeout (Ship24's is the
# longest at 10s) so this only fires when a tool is genuinely stuck rather
# than merely slow - a stuck DNS lookup, say, which urlopen's own timeout
# does not cover. Without it, a tool that never returns means the model
# waits forever for a toolResult and the caller hears silence.
_TOOL_TIMEOUT_SECONDS = 15.0

# How many times the same tool may be run with the same arguments in one
# call before we stop executing it and tell the model to talk to the
# caller instead.
#
# The old text pipeline had an equivalent (`_MAX_TOOL_ITERATIONS` in the
# deleted llm.py) and losing it in the migration cost a real call: the
# model called get_order_status with the same not-found order number
# roughly once a second for 45 seconds - 25 executions, 25 Shopify
# queries, and 24 phantom "order not found" callback rows for one caller,
# because pipeline/tools.py logs a callback automatically on every
# not-found. The caller meanwhile heard almost nothing.
#
# Whole-call rather than per-turn, deliberately: on that call the caller
# spoke several times *during* the loop, so a counter that reset on each
# caller utterance would have let it keep going. Repeating an identical
# lookup more than a couple of times in a single call has no legitimate
# use - the answer cannot have changed - so the cap is cheap insurance.
_MAX_IDENTICAL_TOOL_CALLS = 3

# How many times a lookup may be refused for carrying a value the caller
# never said, before it is allowed through anyway.
#
# The refusal exists because the model reliably garbles tool arguments (see
# _spoken_identifier_candidates): six production calls in one day passed
# "1001one", "1001order", "1001order_number", "101" and "100" for a caller
# who said "one zero zero one" every time. Each one produced a wrong
# lookup, a phantom "order not found" callback row, and on one call seeded
# a 25-call retry loop.
#
# Bounded rather than absolute because the detection can only recognise
# identifiers the caller spelled out. A caller who says "one thousand and
# one" produces no matching candidate, and refusing them forever would be
# a far worse failure than the corruption it guards against - so after
# this many refusals the value is used as given, with the warning still
# logged.
_MAX_UNSPOKEN_VALUE_REFUSALS = 2

# Sent when a lookup is refused for carrying a value the caller never
# said. Distinct from _NOT_YET_CONFIRMED_TEMPLATE: there the value simply
# has not been confirmed yet, here it is positively wrong.
_VALUE_NOT_SPOKEN_TEXT = (
    "NOT AN ERROR. The value you passed does not match what the caller "
    "actually said, so it has not been looked up. Do not apologise and do "
    "not tell them anything was not found. Ask them to say it again, one "
    "character at a time, then read back exactly what you hear - each "
    "character on its own, separated by commas, never hyphens - and wait "
    "for them to confirm."
)

# Sent instead of running a tool that has hit the cap above. Tells the
# model what it already knows and what to do next, rather than reading as
# a failure it might apologise for - same reasoning as
# _NOT_YET_CONFIRMED_TEMPLATE.
_REPEATED_TOOL_CALL_TEXT = (
    "NOT AN ERROR. You have already run this exact lookup several times in "
    "this call and the answer will not change. Stop calling it. Tell the "
    "caller what you found, and if it was not found, ask them to check the "
    "number and read it back to you."
)

# If the model produces no event at all for this long while the call is
# still up, treat the session as stalled. Real incident: a live call went
# silent for 77 seconds after the assistant said it was about to look up
# tracking - no events, no error, nothing in the logs - until the caller
# gave up. Generous enough not to fire during normal turn-taking (the
# caller thinking, or a slow tool round trip), short enough that a caller
# is not left talking to dead air.
_SESSION_STALL_SECONDS = 30.0

# How long the model may produce nothing before we prod it once. Sits well
# below _SESSION_STALL_SECONDS so a recoverable stall gets a chance to
# recover before the call is given up on.
#
# This exists because prompt wording did not hold. The model keeps ending
# a turn on a promise - "I will get the latest tracking details for you
# now" - and then waiting for the caller, who is waiting for it. A
# SYSTEM_PROMPT rule forbidding exactly that (edit 17) reduced it but did
# not stop it: a later real call still lost 42 seconds that way, and only
# recovered because the caller said "hello?" - which is precisely the
# nudge this sends, minus the caller having to do it. Same reasoning as
# every other deterministic backstop in this project: once wording has
# failed twice, stop writing wording.
_SILENCE_NUDGE_SECONDS = 10.0

# How long after the greeting finishes to keep ignoring inbound audio, to
# cover echo still in flight down the phone line.
_GREETING_ECHO_TAIL_SECONDS = 0.6

# Absolute ceiling on the greeting mute, so a greeting whose end is never
# signalled cannot deafen the call for its whole duration.
_GREETING_MUTE_CEILING_SECONDS = 20.0

# Spoken closing line, matched (normalised) against what the assistant
# actually said, and the grace period allowed after its audio has played
# before the call is hung up.
#
# SYSTEM_PROMPT already tells the model to say goodbye and call end_call in
# the same turn, in about as direct a form as English allows ("never say
# goodbye without calling end_call at all"). It still said goodbye and then
# sat in silence on a real call, leaving the caller to hang up themselves -
# the same "announces an action instead of taking it" failure as the
# tracking lookup. So the farewell itself is the trigger now: if the
# assistant says goodbye and has not called end_call by the time the
# goodbye has finished playing, the call is ended anyway.
#
# Matching on "goodbye" alone, rather than the full closing sentence, is
# deliberate - the model paraphrases the rest ("Thank you for calling...")
# but the word itself is unambiguous and effectively never appears
# mid-conversation on a service call.
#
# THIS WORD IS A CONTRACT WITH SYSTEM_PROMPT (main.py), not a guess about
# how the model phrases things. Its "WHEN THE CALL IS DONE" section
# requires the word to appear in every closing line, and the two have to be
# changed together. Loosening the prompt to let the model close "in your
# own words, naturally" is exactly what broke it once: the backstop stopped
# matching, and since the model does not reliably call end_call by itself -
# this backstop is what actually ends most calls - calls simply stayed open
# until the caller hung up. If a future change really needs free-form
# closings, the trigger has to stop being a word first.
_FAREWELL_MARKER = "goodbye"

# Phrases that mean "I am about to look something up", used to catch the
# model announcing a lookup and then ending its turn without making it -
# the same deterministic backstop shape as _FAREWELL_MARKER above, for the
# same reason: SYSTEM_PROMPT has told the model not to do this since edit
# 17 and it still does.
#
# The general stall watchdog does eventually rescue these, but only after
# _SILENCE_NUDGE_SECONDS. On a real call that meant 13 seconds of dead air
# after "Let me get the tracking details for you now", and the caller said
# "hello?" into it, believing the line had dropped. That threshold is right
# for its own case - a caller who has gone quiet should not be prodded
# after two seconds - so this adds a separate, much faster path for the
# case where we already know the model owes the caller an answer.
#
# Matched against lowercased text, not _normalize, which strips the spaces
# these phrases depend on.
_LOOKUP_PROMISE_MARKERS = (
    "let me check",
    "let me get",
    "let me look",
    "let me find",
    "let me pull",
    "i'll check",
    "i will check",
    "i'll get",
    "i will get",
    "i'll look",
    "i will look",
    "one moment",
    "just a moment",
    "bear with me",
    "hold on",
)

# How long to wait after such a turn before nudging. Long enough that a
# model that really is about to call the tool gets there first (the nudge
# is skipped entirely if any model output arrives in the meantime), short
# enough that the caller does not conclude the call has dropped.
_LOOKUP_PROMISE_NUDGE_SECONDS = 2.5


def _promises_a_lookup(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _LOOKUP_PROMISE_MARKERS)


# How much of the greeting has to match for a reply fragment to be
# recognised as the model saying it a second time.
#
# The greeting is triggered by a cross-modal instruction that necessarily
# stays in the conversation afterwards (there is no way to retract a turn),
# and on a real call the model re-ran it: the caller heard the whole
# "Thanks for calling Greenleaf Gardens..." again, glued onto the front of the
# answer to their first question, and it landed in the transcript that way
# too. Rewording the instruction to be explicitly one-time helps, but
# wording has not held for anything else on this project, so a repeat is
# also dropped outright - both the audio and the transcript text.
_GREETING_REPEAT_MATCH_CHARS = 30
_HANGUP_GRACE_SECONDS = 0.8

# What the nudge says. Phrased as a situation report rather than an
# instruction to speak, so that if the model is simply waiting on a quiet
# caller it can say something natural, and if it stopped mid-task it
# resumes the task instead of announcing it again.
_SILENCE_NUDGE_TEXT = (
    "[System: the caller has heard nothing from you for several seconds "
    "and is waiting. If you said you would look something up, call that "
    "tool now and give them the answer. If you have already said goodbye "
    "or the conversation is finished, call end_call now - saying goodbye "
    "does not end the call on its own. Otherwise check whether they are "
    "still there.]"
)

# Refused-tool-call wording, sent as the toolResult when a lookup is
# refused pending confirmation. Deliberately not phrased as a failure: the
# model is being told what to do next, not that something went wrong. A
# real call turned an earlier, error-shaped version of this into "Sorry, I
# can't confirm your order number right now", which sounds to a caller
# like a broken lookup and ended the call.
#
# Two things it deliberately does NOT contain, both learned the hard way:
#
# 1. The value the model passed to the tool. It used to, spelled out digit
#    by digit, on the assumption that the tool argument was the value to
#    confirm. A real call proved that backwards: the model garbles tool
#    arguments (see _warn_if_value_was_never_spoken) while its speech
#    recognition stays correct, so feeding the argument back made the
#    assistant read a wrong number aloud and the caller reject it three
#    times running - "1, 0, 0", then "1, 0, 1", then finally "1, 0, 0, 1" -
#    against a caller who said "one zero zero one" clearly and identically
#    every time. The read-back has to come from what the model heard, not
#    from what it passed us.
# 2. A concrete example of a spelled-out number. This project has already
#    had a model parrot a literal example string from its instructions
#    back to a caller as though it were real data (see SYSTEM_PROMPT edit
#    11), so the comma-vs-hyphen format is described rather than
#    demonstrated. The hyphen ban is not stylistic: a real call had the
#    model choose hyphens and text-to-speech read "1-0-0-1" aloud as "one
#    to zero to zero to one".
_NOT_YET_CONFIRMED_TEMPLATE = (
    "NOT AN ERROR - nothing has gone wrong and nothing is unavailable. "
    "The caller has only just said this value, so it has not been "
    "confirmed yet. Do not apologise. Do not say you cannot do it. "
    "Read the value back to the caller now, exactly as they said it out "
    "loud - not as you recorded it. Say each character on its own, with a "
    "comma between characters, and never a hyphen or a dash. Then stop and "
    "wait for them to confirm before calling this tool again."
)

# Used instead of the template above when the value has been corroborated
# against what the caller actually said out loud - which lets us hand the
# model the exact characters to speak rather than an instruction to
# remember them correctly.
#
# This is NOT a reversal of point 1 above. That warned against echoing the
# model's *tool argument*, which is routinely garbled. What gets embedded
# here is the value _spoken_identifier_candidates recovered from the
# caller's own speech, and only when it matches; a value we could not
# corroborate still gets the template above.
#
# Real call this exists for: the caller's "one zero zero two" arrived as
# two transcript fragments ("...the order number is one zero" / "zero zero
# two"), so the model believed 10002. The guard corrected the lookup to
# 1002 correctly - but the read-back is speech, not a tool argument, so it
# still said "one, zero, zero, zero, two". The caller then restated the
# number cleanly and got the same wrong read-back a second time, and the
# call took four exchanges to get past a number they had said correctly
# from the start. Point 2 above still holds: this is the caller's real
# value, not a formatting example, so parroting it is exactly the goal.
_CONFIRM_THIS_VALUE_TEMPLATE = (
    "NOT AN ERROR - nothing has gone wrong and nothing is unavailable. "
    "The caller has only just said this value, so it has not been "
    "confirmed yet. Do not apologise. Do not say you cannot do it. "
    "Read back exactly the characters in read_back_exactly below, in that "
    "order, with nothing added, dropped or repeated. Ignore your own "
    "recollection of the number if it differs - this is what the caller "
    "said. Say it exactly as written, then stop and wait for them to "
    "confirm before calling this tool again."
)


# Spoken number words -> digits, for the confirm-before-lookup guard.
# Real, measured problem, not a hypothetical: on a live speech-to-speech
# turn the caller said "the order number is one zero zero one", which is
# exactly what the model's own ASR transcript contains - but the tool call
# it produced carried the *numeral* "1001", because the model normalises
# spoken digits on the way into the tool. A naive substring check therefore
# never matched, and the guard silently passed every call through. This is
# new with speech-to-speech: the old pipeline compared against Amazon
# Transcribe's text, which already emitted numerals.
_NUMBER_WORDS = {
    "zero": "0",
    "oh": "0",
    "nought": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "double": "",  # "double seven" -> handled crudely; see _normalize
    "triple": "",
}


def _normalize(value: str) -> str:
    """Lowercase, alphanumeric-only, with spoken number words folded to
    digits - so "1, 0, 0, 1", "1001", and "one zero zero one" all compare
    equal regardless of whether the text came from the caller's speech or
    from the model's own normalised tool arguments."""
    words = re.findall(r"[a-z0-9]+", value.lower())
    return "".join(_NUMBER_WORDS.get(word, word) for word in words)


def _spoken_identifier_candidates(utterances: list[str]) -> list[str]:
    """Every identifier the caller plausibly spelled out loud.

    Built by walking each utterance's words, folding spoken number words to
    digits, and joining maximal runs of "one character at a time" tokens - a
    digit, a run of digits, or a single letter. "yeah, that's one zero zero
    one" yields {"1001"}; "M 94 T W E Q" yields {"m94tweq"}; "yes." yields
    nothing.

    This replaced a substring check, which was too lenient in exactly the
    way that mattered: the model passed "100" for a caller who said "one
    zero zero one", and "100" *is* a substring of "1001", so a truncated
    order number sailed through, returned not-found, and seeded a 25-call
    retry loop. Matching whole spoken runs instead makes a truncation as
    visible as any other corruption.
    """
    candidates: list[str] = []
    for utterance in utterances:
        run: list[str] = []
        # Apostrophes are kept inside words on purpose: splitting on them
        # turns "that's" into "that" + "s", and that stray single letter
        # gets absorbed into the digit run ("yeah, that's one zero zero
        # one" -> "s1001"), which would then fail to match the model's
        # perfectly correct "1001".
        for raw in re.findall(r"[a-z0-9']+", utterance.lower()):
            word = raw.replace("'", "")
            if not word:
                continue
            token = _NUMBER_WORDS.get(word, word if word.isdigit() or len(word) == 1 else None)
            if token:
                run.append(token)
                continue
            if run:
                candidates.append("".join(run))
                run = []
        if run:
            candidates.append("".join(run))
    # Only keep things that could plausibly be an identifier: at least two
    # characters, and containing a digit. Without this, an incidental
    # single letter ("I want to check my order" -> "i") counts as a
    # candidate and makes the "exactly one candidate" test below useless.
    # Every order-number format this store uses contains digits ("1001",
    # "M94TWEQ", "TEST1020").
    return [c for c in candidates if len(c) >= 2 and any(ch.isdigit() for ch in c)]


def _spell_out(value: str) -> str:
    """ "1001" -> "1, 0, 0, 1". Commas, never hyphens: a real call had the
    assistant read "1-0-0-1" and text-to-speech pronounced the hyphens as
    the word "to" ("one to zero to zero to one")."""
    return ", ".join(value.strip())


@dataclass
class UserTranscript:
    """What the model heard the caller say (its own ASR, role=USER)."""

    text: str


@dataclass
class AssistantTranscript:
    """What the model actually said, as text, for the stored transcript."""

    text: str


@dataclass
class AudioChunk:
    """8kHz 16-bit mono PCM to play back to the caller."""

    pcm: bytes


@dataclass
class Interrupted:
    """The caller barged in. The model has already stopped speaking; the
    consumer must drop any audio it has buffered but not yet played."""


@dataclass
class SessionClosed:
    """The stream ended. `error` is None for a clean close."""

    error: BaseException | None = None


SessionEvent = UserTranscript | AssistantTranscript | AudioChunk | Interrupted | SessionClosed


class SpeechToSpeech(ABC):
    """Audio in, audio out. Swap in a different provider by subclassing;
    call_handler.py depends only on this and on the event types above."""

    @abstractmethod
    def session(self, call_id: str) -> SpeechToSpeechSession:
        """Returns an unopened session for one call."""


class SpeechToSpeechSession(ABC):
    @abstractmethod
    async def __aenter__(self) -> SpeechToSpeechSession: ...

    @abstractmethod
    async def __aexit__(self, *exc: object) -> None: ...

    @abstractmethod
    async def send_audio(self, pcm: bytes) -> None:
        """Feed one chunk of caller audio (8kHz 16-bit mono PCM)."""

    @abstractmethod
    def events(self) -> AsyncIterator[SessionEvent]:
        """Yields transcripts, audio and interruptions until the session
        ends. Always terminates with exactly one SessionClosed."""


class NovaSonicSpeechToSpeech(SpeechToSpeech):
    def __init__(
        self,
        region: str,
        model_id: str,
        voice_id: str,
        system_prompt: str,
        greeting: str,
        tools: list[ToolSpec] | None = None,
        endpointing_sensitivity: str = "MEDIUM",
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> None:
        self._region = region
        self._model_id = model_id
        self._voice_id = voice_id
        self._system_prompt = system_prompt
        self._greeting = greeting
        self._tools = tools or []
        self._endpointing_sensitivity = endpointing_sensitivity
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_p = top_p

    def session(self, call_id: str) -> SpeechToSpeechSession:
        return _NovaSonicSession(
            region=self._region,
            model_id=self._model_id,
            voice_id=self._voice_id,
            system_prompt=self._system_prompt,
            greeting=self._greeting,
            tools=self._tools,
            endpointing_sensitivity=self._endpointing_sensitivity,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            top_p=self._top_p,
            call_id=call_id,
        )


class _NovaSonicSession(SpeechToSpeechSession):
    def __init__(
        self,
        *,
        region: str,
        model_id: str,
        voice_id: str,
        system_prompt: str,
        greeting: str,
        tools: list[ToolSpec],
        endpointing_sensitivity: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        call_id: str,
    ) -> None:
        self._region = region
        self._model_id = model_id
        self._voice_id = voice_id
        self._system_prompt = system_prompt
        self._greeting = greeting
        self._tools_by_name = {t.name: t for t in tools}
        self._tools = tools
        self._endpointing_sensitivity = endpointing_sensitivity
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._call_id = call_id

        self._prompt_name = str(uuid.uuid4())
        self._audio_content_name = str(uuid.uuid4())
        self._stream: Any = None
        self._client: Any = None
        self._events: asyncio.Queue[SessionEvent] = asyncio.Queue()
        self._receiver: asyncio.Task[None] | None = None
        self._stall_watchdog: asyncio.Task[None] | None = None
        self._closed = False
        # Role/stage of the TEXT content block currently being streamed -
        # the same textOutput event carries both the caller's ASR
        # transcription and the model's own words, and only the enclosing
        # contentStart says which.
        self._text_role = ""
        self._text_stage = ""
        # The caller's most recent utterance, for
        # ToolSpec.confirm_field_not_in_last_message.
        self._last_user_text = ""
        # Everything the caller has said this call, for
        # _unspoken_value_refusal.
        self._caller_utterances: list[str] = []
        # Refusals issued for values the caller never said, bounded by
        # _MAX_UNSPOKEN_VALUE_REFUSALS.
        self._unspoken_refusals = 0
        # Whether the call has already been ended, so the farewell backstop
        # never hangs up a second time on top of the model's own end_call.
        self._call_ended = False
        # Audio emitted in the current turn, so the farewell backstop can
        # wait for the goodbye to actually finish playing rather than
        # cutting it off - the model generates faster than real time.
        self._turn_audio_started_at: float | None = None
        self._turn_audio_seconds = 0.0
        # Set when a reply fragment is recognised as a repeat of the
        # greeting, so the audio block that follows it is dropped too -
        # see _handle_event.
        self._suppress_next_audio_block = False
        self._dropping_audio_block = False
        self._greeting_spoken = False
        # Greeting echo suppression - see send_audio.
        self._greeting_pending = bool(greeting)
        self._mute_inbound_until: float | None = None
        # When the greeting's first audio chunk arrived, and how many
        # seconds of audio it adds up to. The mute has to last as long as
        # the caller is still *hearing* the greeting, which is not the
        # same as how long the model took to generate it.
        self._greeting_audio_started_at: float | None = None
        self._greeting_audio_seconds = 0.0
        self._turn_started_at: float | None = None
        # Assistant reply text fragments for the current turn, flushed as
        # one AssistantTranscript at the turn boundary - see _handle_event.
        self._pending_assistant: list[str] = []
        # Spoken sentences so far in the current turn, for
        # _MAX_SPOKEN_SENTENCES_PER_REPLY.
        self._spoken_sentences = 0
        # In-flight tool calls, held so they are not garbage-collected
        # mid-flight - see the toolUse branch in _handle_event.
        self._tool_tasks: set[asyncio.Task[None]] = set()
        # How many times each (tool, arguments) pair has run this call,
        # for _MAX_IDENTICAL_TOOL_CALLS.
        self._tool_call_counts: dict[str, int] = {}
        # When the model last sent anything, for the stall watchdog.
        self._last_event_at = time.monotonic()

    # -- lifecycle ------------------------------------------------------

    async def __aenter__(self) -> _NovaSonicSession:
        from aws_sdk_bedrock_runtime.client import (
            AsyncBedrockRuntimeClient,
            AsyncBedrockRuntimeConfig,
        )
        from aws_sdk_bedrock_runtime.config import HTTPAuthSchemeResolver, SigV4AuthScheme
        from aws_sdk_bedrock_runtime.models import (
            InvokeModelWithBidirectionalStreamOperationInput,
        )
        from smithy_core.shapes import ShapeID
        from smithy_http.aio.crt import AWSCRTHTTPClient

        config = await AsyncBedrockRuntimeConfig.resolve(
            endpoint_uri=f"https://bedrock-runtime.{self._region}.amazonaws.com",
            region=self._region,
            auth_scheme_resolver=HTTPAuthSchemeResolver(),
            # `service="bedrock"` is required explicitly - the SDK raises
            # without it rather than defaulting from the endpoint. The key
            # must be a real ShapeID, not the bare string the SDK's own
            # examples use: the string works at runtime but is the wrong
            # declared type.
            auth_schemes={ShapeID("aws.auth#sigv4"): SigV4AuthScheme(service="bedrock")},
            # Not optional: the default aiohttp transport refuses duplex
            # event streaming outright (UnsupportedTransportError). See
            # this module's docstring.
            transport=AWSCRTHTTPClient(),
        )
        self._client = AsyncBedrockRuntimeClient(config=config)
        self._stream = await self._client.invoke_model_with_bidirectional_stream(
            InvokeModelWithBidirectionalStreamOperationInput(model_id=self._model_id)
        )

        self._receiver = asyncio.create_task(self._receive())
        self._stall_watchdog = asyncio.create_task(self._watch_for_stalls())
        await self._start_session()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Best-effort teardown: the caller has usually already hung up by
        # the time this runs, so every one of these can legitimately fail
        # on an already-broken stream. None of them may prevent the rest
        # of the call's cleanup (recording, session row) from happening.
        with suppress(Exception):
            await self._send(
                {
                    "event": {
                        "contentEnd": {
                            "promptName": self._prompt_name,
                            "contentName": self._audio_content_name,
                        }
                    }
                }
            )
            await self._send({"event": {"promptEnd": {"promptName": self._prompt_name}}})
            await self._send({"event": {"sessionEnd": {}}})
            await self._stream.input_stream.close()
        for task in (self._receiver, self._stall_watchdog):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        # In-flight tool calls outlive nothing: the call is over, so any
        # result they produce has no consumer and any side effect they are
        # about to have (a Twilio hangup, a callback row) is unwanted.
        for task in list(self._tool_tasks):
            task.cancel()

    # -- sending --------------------------------------------------------

    async def _send(self, payload: dict[str, Any]) -> None:
        from aws_sdk_bedrock_runtime.models import (
            BidirectionalInputPayloadPart,
            InvokeModelWithBidirectionalStreamInputChunk,
        )

        await self._stream.input_stream.send(
            InvokeModelWithBidirectionalStreamInputChunk(
                value=BidirectionalInputPayloadPart(bytes_=json.dumps(payload).encode())
            )
        )

    async def _start_session(self) -> None:
        await self._send(
            {
                "event": {
                    "sessionStart": {
                        "inferenceConfiguration": {
                            "maxTokens": self._max_tokens,
                            "topP": self._top_p,
                            "temperature": self._temperature,
                        },
                        # Replaces call_handler.py's old
                        # _coalesce_final_transcripts /
                        # _UTTERANCE_SILENCE_SECONDS machinery, which
                        # existed because Amazon Transcribe's streaming
                        # endpointing finalized a caller's order number
                        # mid-pause ("U-I-T-H" ... "P-U-H-E-H" read as two
                        # utterances) and its API exposed no sensitivity
                        # knob. This one does - LOW is the setting to
                        # reach for if that recurs.
                        "turnDetectionConfiguration": {
                            "endpointingSensitivity": self._endpointing_sensitivity
                        },
                    }
                }
            }
        )
        await self._send(
            {
                "event": {
                    "promptStart": {
                        "promptName": self._prompt_name,
                        "textOutputConfiguration": {"mediaType": "text/plain"},
                        "audioOutputConfiguration": {
                            "mediaType": "audio/lpcm",
                            "sampleRateHertz": 8000,
                            "sampleSizeBits": 16,
                            "channelCount": 1,
                            "voiceId": self._voice_id,
                            "encoding": "base64",
                            "audioType": "SPEECH",
                        },
                        "toolUseOutputConfiguration": {"mediaType": "application/json"},
                        "toolConfiguration": {
                            "tools": [
                                {
                                    "toolSpec": {
                                        "name": t.name,
                                        "description": t.description,
                                        # Nova Sonic wants the JSON Schema
                                        # as a *string*, unlike the
                                        # Converse API which took it as a
                                        # nested object.
                                        "inputSchema": {"json": json.dumps(t.input_schema)},
                                    }
                                }
                                for t in self._tools
                            ]
                        },
                    }
                }
            }
        )
        await self._send_text(role="SYSTEM", text=self._system_prompt)
        await self._open_audio_input()
        if self._greeting:
            await self._trigger_greeting()

    async def _send_text(self, *, role: str, text: str, interactive: bool = False) -> None:
        content_name = str(uuid.uuid4())
        await self._send(
            {
                "event": {
                    "contentStart": {
                        "promptName": self._prompt_name,
                        "contentName": content_name,
                        "type": "TEXT",
                        "interactive": interactive,
                        "role": role,
                        "textInputConfiguration": {"mediaType": "text/plain"},
                    }
                }
            }
        )
        await self._send(
            {
                "event": {
                    "textInput": {
                        "promptName": self._prompt_name,
                        "contentName": content_name,
                        "content": text,
                    }
                }
            }
        )
        await self._send(
            {
                "event": {
                    "contentEnd": {
                        "promptName": self._prompt_name,
                        "contentName": content_name,
                    }
                }
            }
        )

    async def _trigger_greeting(self) -> None:
        """Makes the assistant speak first.

        The model only ever responds to input, so something has to prompt
        the opening line. This sends a cross-modal text turn
        (`interactive: true`, the documented mechanism for injecting text
        into a live voice session) telling it the call has connected and
        exactly what to say. The greeting is therefore spoken in the same
        voice as everything else, which was the whole point of moving it
        off Twilio's native <Say> in the first place - that had produced
        two different voices in one call.

        Deliberately not added to the stored transcript, matching the
        previous pipeline's behaviour: a call's transcript still starts at
        the caller's first utterance.
        """
        await self._send_text(
            role="USER",
            interactive=True,
            text=(
                "[The call has just connected and the caller has not spoken "
                "yet. Greet them now, once, by saying exactly: "
                f'"{self._greeting}" '
                "This is a one-time instruction for the start of the call. "
                "Once you have said it, treat the greeting as done and "
                "never say it again - not at the start of a later reply, "
                "not as a preamble, not for any reason.]"
            ),
        )

    async def _open_audio_input(self) -> None:
        await self._send(
            {
                "event": {
                    "contentStart": {
                        "promptName": self._prompt_name,
                        "contentName": self._audio_content_name,
                        "type": "AUDIO",
                        "interactive": True,
                        "role": "USER",
                        "audioInputConfiguration": {
                            "mediaType": "audio/lpcm",
                            "sampleRateHertz": 8000,
                            "sampleSizeBits": 16,
                            "channelCount": 1,
                            "audioType": "SPEECH",
                            "encoding": "base64",
                        },
                    }
                }
            }
        )

    async def send_audio(self, pcm: bytes) -> None:
        """Feeds the caller's audio to the model, except while the greeting
        is playing.

        Real, confirmed incident - the one risk flagged as unproven when
        this pipeline was built, now observed: the caller's handset plays
        our greeting out loud, its microphone picks it up, and it comes
        back up the line. The model transcribed our own
        "Thanks for calling Greenleaf Gardens..." as a caller utterance, treated
        it as a barge-in, and then answered itself by repeating the
        greeting.

        Suppressing inbound audio only for the greeting is deliberate, and
        follows the precedent the old pipeline eventually settled on after
        three rounds of threshold tuning failed: the greeting is fixed,
        short, and carries the recording disclosure, so the caller has no
        functional reason to interrupt it, and removing the failure mode
        entirely for that one message beats guessing at thresholds. Normal
        turn-taking is untouched, so genuine barge-in still works for every
        real reply - which matters, because the old pipeline's
        conversation-wide echo cooldown twice swallowed real caller speech.
        """
        if self._closed:
            return
        if self._mute_inbound_until is not None:
            if time.monotonic() < self._mute_inbound_until:
                return
            self._mute_inbound_until = None
        await self._send(
            {
                "event": {
                    "audioInput": {
                        "promptName": self._prompt_name,
                        "contentName": self._audio_content_name,
                        "content": base64.b64encode(pcm).decode(),
                    }
                }
            }
        )

    # -- receiving ------------------------------------------------------

    def events(self) -> AsyncIterator[SessionEvent]:
        return self._drain()

    async def _drain(self) -> AsyncIterator[SessionEvent]:
        while True:
            event = await self._events.get()
            yield event
            if isinstance(event, SessionClosed):
                return

    async def _receive(self) -> None:
        """Reads the model's output stream and turns it into SessionEvents.

        The `finally` is load-bearing, not defensive habit: the previous
        pipeline had exactly this shape in pipeline/stt.py, where an
        exception on the AWS stream escaped into a task nothing awaited,
        the queue's terminating sentinel was never enqueued, and the
        consumer hung forever - a real call where the caller asked a
        question and got permanent silence, with the session row stuck
        "in_progress" and not one line in the logs. Whatever happens here,
        exactly one SessionClosed is always enqueued.
        """
        error: BaseException | None = None
        try:
            _, output_stream = await self._stream.await_output()
            async for chunk in output_stream:
                raw = getattr(chunk.value, "bytes_", None)
                if not raw:
                    continue
                await self._handle_event(json.loads(raw).get("event", {}))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - surfaced as SessionClosed, never swallowed
            error = exc
            log_with_fields(
                logger,
                logging.WARNING,
                "Speech-to-speech stream failed",
                call_id=self._call_id,
                exception_type=type(exc).__name__,
                exception_str=str(exc),
            )
        finally:
            self._events.put_nowait(SessionClosed(error=error))

    async def _watch_for_stalls(self) -> None:
        """Ends the session if the model goes silent while the call is up.

        Real incident this exists for: a live call where the assistant said
        "Let me check the current tracking status for you. One moment
        please" and then produced nothing at all - no events, no error, no
        log line - for 77 seconds, until the caller gave up and hung up.
        The receive loop was simply waiting on a stream that had stopped
        delivering, which is indistinguishable from a quiet caller from
        the inside.

        A stalled session cannot be recovered here, so this converts a
        silent hang into a normal SessionClosed: call_handler ends the
        call, which at least tells the caller something is wrong instead
        of leaving them talking to dead air, and leaves a log line saying
        why. `_last_event_at` is only advanced by real model output, not
        by our own sends, so this measures the thing that actually matters.
        """
        nudged = False
        while not self._closed:
            await asyncio.sleep(1.0)
            silent_for = time.monotonic() - self._last_event_at
            if silent_for < _SILENCE_NUDGE_SECONDS:
                # Any real model output means the session is alive again,
                # so the next quiet period gets its own nudge.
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
                with suppress(Exception):
                    await self._send_text(role="USER", text=_SILENCE_NUDGE_TEXT, interactive=True)
                continue
            if silent_for >= _SESSION_STALL_SECONDS:
                log_with_fields(
                    logger,
                    logging.WARNING,
                    "Speech-to-speech session stalled - no model output, ending the call",
                    call_id=self._call_id,
                    silent_for_seconds=round(silent_for, 1),
                )
                self._events.put_nowait(SessionClosed(error=TimeoutError("session stalled")))
                return

    async def _handle_event(self, event: dict[str, Any]) -> None:
        if not event:
            return
        name, body = next(iter(event.items()))
        # Only real conversational output counts as liveness. `usageEvent`
        # is emitted continuously - several per second during generation -
        # so counting it kept the stall watchdog permanently satisfied and
        # stopped it firing on a real stalled call. Measuring the thing
        # that actually matters means measuring content, not telemetry.
        if name != "usageEvent":
            self._last_event_at = time.monotonic()

        if name == "contentStart" and body.get("type") == "TEXT":
            self._text_role = body.get("role", "")
            self._text_stage = json.loads(body.get("additionalModelFields") or "{}").get(
                "generationStage", ""
            )

        elif name == "contentStart" and body.get("type") == "AUDIO":
            if self._suppress_next_audio_block:
                # This block belongs to a repeated greeting; swallow it and
                # everything in it, then resume normally.
                self._dropping_audio_block = True
                self._suppress_next_audio_block = False
            else:
                self._dropping_audio_block = False
            # One AUDIO content block per spoken sentence - see
            # _MAX_SPOKEN_SENTENCES_PER_REPLY.
            self._spoken_sentences += 1
            if self._spoken_sentences == _MAX_SPOKEN_SENTENCES_PER_REPLY + 1:
                log_with_fields(
                    logger,
                    logging.INFO,
                    "Reply hit the per-turn sentence cap, dropping the rest",
                    call_id=self._call_id,
                    spoken_sentence_count=_MAX_SPOKEN_SENTENCES_PER_REPLY,
                )

        elif name == "textOutput":
            text = (body.get("content") or "").strip()
            if not text:
                return
            if self._text_role == "USER":
                self._last_user_text = text
                self._caller_utterances.append(text)
                self._turn_started_at = time.monotonic()
                self._events.put_nowait(UserTranscript(text=text))
            elif self._text_role == "ASSISTANT":
                # Barge-in arrives here, as a control payload rather than
                # as a stopReason on the audio block: an ASSISTANT text
                # block whose entire content is `{ "interrupted" : true }`.
                # Confirmed by dumping every raw event on a real session -
                # the documented `contentEnd`/`INTERRUPTED` shape on the
                # AUDIO block was never what actually arrived, so keying
                # off that alone silently never detected a barge-in at all.
                if self._is_interruption_payload(text):
                    log_with_fields(
                        logger,
                        logging.INFO,
                        "Caller barged in, clearing playback",
                        call_id=self._call_id,
                    )
                    self._flush_assistant_transcript()
                    # A barge-in ends the turn, so the next reply starts
                    # with a full sentence budget.
                    self._spoken_sentences = 0
                    self._events.put_nowait(Interrupted())
                    return
                # Only SPECULATIVE is accumulated. The model also emits
                # FINAL blocks that *re-send text it already spoke* - on a
                # real session the whole greeting came back as a FINAL
                # block several turns later. Accumulating those duplicated
                # the greeting into a later turn's transcript (observed
                # exactly that way before this check existed). SPECULATIVE
                # is the live, once-only stream of what is being said.
                #
                # Accumulated rather than emitted per event because the
                # model splits a reply across several fragments ("Thanks
                # for calling Greenleaf Gardens..." then " How can I help you
                # today?"), and the stored transcript wants one assistant
                # turn, not one row per fragment.
                #
                # Accepted consequence: because SPECULATIVE is what the
                # model *intends* to say, a reply cut short by a barge-in
                # is recorded in full rather than truncated to what the
                # caller actually heard.
                if self._text_stage == "SPECULATIVE":
                    if self._is_repeated_greeting(text):
                        # Text and audio for one sentence arrive together,
                        # text first - so flagging here is enough to drop
                        # the audio block that follows, and the caller
                        # never hears the greeting a second time.
                        log_with_fields(
                            logger,
                            logging.INFO,
                            "Model repeated the greeting - dropping it",
                            call_id=self._call_id,
                        )
                        self._suppress_next_audio_block = True
                        return
                    self._pending_assistant.append(text)

        elif name == "audioOutput":
            if self._dropping_audio_block:
                return
            if self._greeting_pending:
                # The greeting has started coming back as audio, so from
                # here until the caller has finished hearing it we stop
                # feeding their line to the model - see send_audio. The
                # ceiling holds the mute open until the real end can be
                # computed at END_TURN below.
                if self._greeting_audio_started_at is None:
                    self._greeting_audio_started_at = time.monotonic()
                # 8kHz, 16-bit, mono: 2 bytes per sample.
                self._greeting_audio_seconds += len(base64.b64decode(body["content"])) / 2 / 8000
                self._mute_inbound_until = time.monotonic() + _GREETING_MUTE_CEILING_SECONDS
            if self._turn_audio_started_at is None:
                self._turn_audio_started_at = time.monotonic()
            self._turn_audio_seconds += len(base64.b64decode(body["content"])) / 2 / 8000
            if self._spoken_sentences > _MAX_SPOKEN_SENTENCES_PER_REPLY:
                # Past the cap: drop the audio rather than play it. Dropped
                # at whole-sentence granularity (the counter increments per
                # AUDIO content block), so the caller hears a complete,
                # if shorter, answer - never a word cut in half.
                return
            pcm = base64.b64decode(body["content"])
            if self._turn_started_at is not None:
                # The direct successor to the old pipeline_latency_ms, and
                # deliberately the same field name: it feeds a real
                # CloudWatch alarm (compute_stack.py's
                # PipelineLatencyMetricFilter). Measured from the caller's
                # transcribed utterance to the first audio byte back.
                log_with_fields(
                    logger,
                    logging.INFO,
                    "First reply audio written",
                    call_id=self._call_id,
                    pipeline_latency_ms=(time.monotonic() - self._turn_started_at) * 1000,
                )
                self._turn_started_at = None
            self._events.put_nowait(AudioChunk(pcm=pcm))

        elif name == "toolUse":
            # Dispatched as its own task, NOT awaited here. Awaiting it
            # inline blocks this receive loop for the whole duration of
            # the tool call, which stops every other event being processed
            # - the caller's speech, barge-in, and the model's audio all
            # stall behind it. Even a healthy Shopify lookup (~660ms
            # measured on a real call) blocked playback that long, and a
            # tool that hangs wedges the conversation permanently: a real
            # call went silent for 77 seconds after the assistant said
            # "Let me check the current tracking status for you. One
            # moment please", with no further events of any kind, until
            # the caller gave up and hung up. Tools now run concurrently
            # and under a timeout (see _dispatch_tool), so a slow or stuck
            # backend can no longer take the call down with it.
            task = asyncio.create_task(self._dispatch_tool(body))
            # Held so the task isn't garbage-collected mid-flight, and
            # discarded on completion so the set can't grow for the life
            # of the call.
            self._tool_tasks.add(task)
            task.add_done_callback(self._tool_tasks.discard)

        elif name in ("userSpeechStart", "userSpeechEnd"):
            # Undocumented but real - these arrive on every turn and mark
            # exactly when the model considers the caller to have started
            # and stopped speaking. Logged only, deliberately NOT used to
            # clear playback: `userSpeechStart` fires for any caller
            # speech, including a backchannel "mm-hm" that the model
            # correctly decides is not an interruption and keeps talking
            # through. Clearing on it would cut off a reply the model is
            # still delivering. The INTERRUPTED stopReason below is the
            # model's actual barge-in decision, so that is what playback
            # is cleared on.
            log_with_fields(
                logger,
                logging.INFO,
                "Caller speech " + ("started" if name == "userSpeechStart" else "ended"),
                call_id=self._call_id,
            )

        elif name == "contentEnd" and body.get("type") == "AUDIO":
            if body.get("stopReason") == "END_TURN":
                # The whole reply is finished (a PARTIAL_TURN just closes
                # one sentence within it) - flush the accumulated fragments
                # as a single assistant turn and reset the sentence cap.
                spoken = self._flush_assistant_transcript()
                self._spoken_sentences = 0
                if spoken and _FAREWELL_MARKER in _normalize(spoken):
                    task = asyncio.create_task(self._hang_up_after_farewell())
                    self._tool_tasks.add(task)
                    task.add_done_callback(self._tool_tasks.discard)
                elif spoken and _promises_a_lookup(spoken):
                    task = asyncio.create_task(self._nudge_after_lookup_promise())
                    self._tool_tasks.add(task)
                    task.add_done_callback(self._tool_tasks.discard)
                self._turn_audio_started_at = None
                self._turn_audio_seconds = 0.0
                if self._greeting_pending:
                    self._greeting_pending = False
                    self._greeting_spoken = True
                    # END_TURN means the model finished *generating*, not
                    # that the caller finished *hearing*. Nova Sonic
                    # generates faster than real time, so unmuting here
                    # resumed forwarding several seconds before the
                    # greeting had finished playing out - and a real call
                    # then transcribed the tail of our own greeting
                    # ("garden.") as caller speech, treated it as a
                    # barge-in, cut the greeting off and repeated it. The
                    # honest end of playback is when the audio we actually
                    # sent has elapsed, which is the same content-duration
                    # reasoning the old pipeline's PlaybackState arrived at.
                    if self._greeting_audio_started_at is not None:
                        self._mute_inbound_until = (
                            self._greeting_audio_started_at
                            + self._greeting_audio_seconds
                            + _GREETING_ECHO_TAIL_SECONDS
                        )
                    else:
                        self._mute_inbound_until = time.monotonic() + _GREETING_ECHO_TAIL_SECONDS

    @staticmethod
    def _is_interruption_payload(text: str) -> bool:
        """True for the `{ "interrupted" : true }` control payload the
        model sends in place of reply text when the caller barges in."""
        if "interrupted" not in text:
            return False
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return False
        return isinstance(parsed, dict) and parsed.get("interrupted") is True

    def _is_repeated_greeting(self, text: str) -> bool:
        """Whether a reply fragment is the model saying the greeting again.

        Only ever true after the greeting has already been delivered, so
        the greeting itself is never suppressed. Matches on a prefix rather
        than the whole line because the model paraphrases the tail
        ("...How can I help you?" / "...How may I help you today?") while
        the opening is verbatim.
        """
        if not self._greeting_spoken or not self._greeting:
            return False
        prefix = _normalize(self._greeting)[:_GREETING_REPEAT_MATCH_CHARS]
        return bool(prefix) and _normalize(text).startswith(prefix)

    async def _hang_up_after_farewell(self) -> None:
        """Ends the call once the goodbye has finished playing.

        Waits out the remaining audio rather than hanging up on the spot:
        the model produces speech faster than real time, so the goodbye is
        fully generated - and this runs - several seconds before the caller
        has heard it. Cutting the line here would clip the last words off
        every single call. This is the same content-duration reasoning the
        greeting mute uses, and the successor to the old pipeline's fixed
        4-second hangup delay, which was a guess because it had no way to
        know how much audio was outstanding. Here we do.

        Does nothing if the model called end_call itself - that is the
        normal path, and this only covers it forgetting.
        """
        remaining = 0.0
        if self._turn_audio_started_at is not None:
            remaining = self._turn_audio_started_at + self._turn_audio_seconds - time.monotonic()
        await asyncio.sleep(max(0.0, remaining) + _HANGUP_GRACE_SECONDS)

        if self._call_ended or self._closed:
            return
        terminal = next((t for t in self._tools if t.terminal), None)
        if terminal is None:
            return
        log_with_fields(
            logger,
            logging.INFO,
            "Assistant said goodbye without ending the call - hanging up",
            call_id=self._call_id,
            tool_name=terminal.name,
        )
        self._call_ended = True
        try:
            await asyncio.to_thread(terminal.execute, {}, self._call_id)
        except Exception as exc:  # noqa: BLE001 - a failed hangup must not raise into the stream
            log_with_fields(
                logger,
                logging.WARNING,
                "Farewell hangup failed",
                call_id=self._call_id,
                exception_type=type(exc).__name__,
                exception_str=str(exc),
            )

    async def _nudge_after_lookup_promise(self) -> None:
        """Prods the model when it announced a lookup and then went quiet.

        See _LOOKUP_PROMISE_MARKERS. Waits out the promise window and only
        acts if the model has produced nothing at all in the meantime - a
        model that goes on to call the tool by itself emits a toolUse event,
        which advances _last_event_at and makes this a no-op. Reuses the
        stall watchdog's own nudge text, which already handles "if you said
        you would look something up, call that tool now".
        """
        was_silent_since = self._last_event_at
        await asyncio.sleep(_LOOKUP_PROMISE_NUDGE_SECONDS)
        if self._closed or self._call_ended or self._last_event_at != was_silent_since:
            return
        log_with_fields(
            logger,
            logging.INFO,
            "Assistant promised a lookup and went quiet, nudging it",
            call_id=self._call_id,
        )
        with suppress(Exception):
            await self._send_text(role="USER", text=_SILENCE_NUDGE_TEXT, interactive=True)

    def _flush_assistant_transcript(self) -> str | None:
        """Emits the turn's accumulated reply text, and returns it so the
        caller can act on what was actually said."""
        if not self._pending_assistant:
            return None
        text = " ".join(self._pending_assistant).strip()
        self._pending_assistant = []
        if text:
            self._events.put_nowait(AssistantTranscript(text=text))
            return text
        return None

    # -- tools ----------------------------------------------------------

    async def _dispatch_tool(self, body: dict[str, Any]) -> None:
        tool_name = body.get("toolName", "")
        tool_use_id = body.get("toolUseId", "")
        tool = self._tools_by_name.get(tool_name)
        raw_input = body.get("content") or "{}"
        try:
            tool_input = json.loads(raw_input) if isinstance(raw_input, str) else raw_input
        except json.JSONDecodeError:
            tool_input = {}

        refusal = self._unspoken_value_refusal(tool, tool_input)
        if refusal is not None:
            await self._send_tool_result(tool_use_id, refusal)
            return

        signature = f"{tool_name}:{json.dumps(tool_input, sort_keys=True)}"
        self._tool_call_counts[signature] = self._tool_call_counts.get(signature, 0) + 1
        if self._tool_call_counts[signature] > _MAX_IDENTICAL_TOOL_CALLS:
            log_with_fields(
                logger,
                logging.WARNING,
                "Tool called repeatedly with identical arguments, refusing to run it again",
                call_id=self._call_id,
                tool_name=tool_name,
                times_called=self._tool_call_counts[signature],
            )
            await self._send_tool_result(
                tool_use_id, json.dumps({"instruction": _REPEATED_TOOL_CALL_TEXT})
            )
            return

        refusal = self._refusal_for(tool, tool_input)
        if refusal is not None:
            log_with_fields(
                logger,
                logging.INFO,
                "Tool call refused pending confirmation",
                call_id=self._call_id,
                tool_name=tool_name,
            )
            await self._send_tool_result(tool_use_id, refusal)
            return

        started_at = time.monotonic()
        try:
            if tool is None:
                raise ValueError(f"unknown tool: {tool_name}")
            # to_thread, not a direct call: every tool does blocking I/O
            # and this runs on the same event loop as the audio pump.
            #
            # The timeout is the backstop that matters. Each tool sets its
            # own request timeout (Ship24's is 10s), but those only cover
            # the socket - a stuck DNS lookup, for instance, is not
            # covered by urlopen's timeout at all - and a tool that never
            # returns used to mean the model waited forever for a
            # toolResult that never came, which is silence on a live call.
            # Timing out produces an error result the model can actually
            # say something about.
            result = await asyncio.wait_for(
                asyncio.to_thread(tool.execute, tool_input, self._call_id),
                timeout=_TOOL_TIMEOUT_SECONDS,
            )
            status = "success"
        except TimeoutError:
            result = json.dumps(
                {
                    "error": f"The {tool_name} lookup timed out. Tell the caller you "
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
            tool_name=tool_name,
            duration_ms=(time.monotonic() - started_at) * 1000,
            status=status,
            # Logged because a real call showed the model passing a
            # *different* value to the tool than the one it had just read
            # back to the caller and had confirmed ("one zero zero one"
            # confirmed, "100100" looked up). Without the arguments in the
            # logs that mismatch is invisible, and it presents downstream
            # as an unexplained "order not found".
            tool_input=json.dumps(tool_input)[:200],
        )
        await self._send_tool_result(tool_use_id, result)

        if tool is not None and tool.terminal:
            # The normal path. Recorded so _hang_up_after_farewell stands
            # down rather than hanging up an already-ended call.
            self._call_ended = True
            log_with_fields(
                logger,
                logging.INFO,
                "Terminal tool executed",
                call_id=self._call_id,
                tool_name=tool_name,
            )

    def _unspoken_value_refusal(
        self, tool: ToolSpec | None, tool_input: dict[str, Any]
    ) -> str | None:
        """Guards a caller-supplied identifier against the model garbling it.

        Returns a refusal to send back instead of running the tool, or None
        to proceed - after correcting `tool_input` in place when the right
        value is unambiguous.

        Six production calls in one day passed "1001one", "1001order",
        "1001order_number", "101" and "100" for a caller who said
        "one zero zero one" every single time, while the speech
        recognition transcribed them correctly every single time. Each
        wrong value produced a failed lookup, a phantom "order not found"
        callback row, and on one call seeded a 25-call retry loop.
        """
        """Flags a tool argument the caller never actually said.

        Reproduced three times against the live model, differently each
        time: the caller says "one zero zero one", the model reads
        "one zero zero one" back to them correctly, and then passes
        `1001order_number>`, `100100` or `1001one` to the tool - always
        the right digits followed by leaked junk. It comes straight off
        the raw toolUse event, so it is the model's own argument
        generation, not our parsing.

        Deliberately only a warning, not a refusal. The usual outcome is a
        harmless not-found (which already logs a callback automatically),
        whereas refusing on this check risks blocking legitimate lookups
        whenever `_normalize` cannot reconcile how a caller phrased a
        number - "one thousand and one", say. Promote it to a refusal only
        once real call logs show the normalisation holding up; the
        `tool_input` field on the "Tool executed" line is what to measure.
        """
        if tool is None or not tool.confirm_field_not_in_last_message:
            return None
        value = str(tool_input.get(tool.confirm_field_not_in_last_message, ""))
        if not value:
            return None
        candidates = _spoken_identifier_candidates(self._caller_utterances)
        if not candidates or _normalize(value) in candidates:
            return None

        if candidates:
            # Correct to the most recently spoken identifier.
            #
            # This used to require exactly ONE candidate, refusing whenever
            # the caller had said more than one number - which sounded
            # cautious and was actually the worse failure. A real call had
            # the caller correct themselves twice ("one zero zero four",
            # then "one zero zero two five", then "one zero zero two"),
            # which left three candidates, so every lookup was refused
            # until the refusal cap gave up and passed the model's
            # corrupted "10002" through anyway. The caller confirmed the
            # same number four times and never got an answer.
            #
            # Taking the latest is not a guess: a caller who restates a
            # number is correcting the earlier one, which is exactly what
            # SYSTEM_PROMPT's own order-number rules already assume.
            corrected = candidates[-1]
            log_with_fields(
                logger,
                logging.WARNING,
                "Tool argument did not match what the caller said, correcting it",
                call_id=self._call_id,
                tool_name=tool.name,
                field=tool.confirm_field_not_in_last_message,
                model_sent=value,
                using=corrected,
            )
            tool_input[tool.confirm_field_not_in_last_message] = corrected
            return None

        self._unspoken_refusals += 1
        log_with_fields(
            logger,
            logging.WARNING,
            "Tool argument does not match anything the caller said",
            call_id=self._call_id,
            tool_name=tool.name,
            field=tool.confirm_field_not_in_last_message,
            value=value,
            heard=sorted(candidates),
            refusals_so_far=self._unspoken_refusals,
        )
        if self._unspoken_refusals > _MAX_UNSPOKEN_VALUE_REFUSALS:
            # Give up refusing rather than trap a caller whose phrasing we
            # cannot parse - see _MAX_UNSPOKEN_VALUE_REFUSALS.
            return None
        return json.dumps({"instruction": _VALUE_NOT_SPOKEN_TEXT})

    def _refusal_for(self, tool: ToolSpec | None, tool_input: dict[str, Any]) -> str | None:
        if tool is None or not tool.confirm_field_not_in_last_message:
            return None
        value = str(tool_input.get(tool.confirm_field_not_in_last_message, ""))
        if not value or _normalize(value) not in _normalize(self._last_user_text):
            return None
        # Only hand the model characters to speak when they came from the
        # caller's own speech - see _CONFIRM_THIS_VALUE_TEMPLATE. By this
        # point _unspoken_value_refusal has already rewritten `value` to the
        # latest thing the caller actually said whenever it could, so this
        # normally holds; when it does not, fall back to asking the model to
        # read back what it heard.
        if _normalize(value) not in _spoken_identifier_candidates(self._caller_utterances):
            return json.dumps({"instruction": _NOT_YET_CONFIRMED_TEMPLATE})
        return json.dumps(
            {
                "instruction": _CONFIRM_THIS_VALUE_TEMPLATE,
                # Pre-spelled so the model has nothing to reformat: a bare
                # "1002" invites "one thousand and two", and a hyphenated
                # form is read aloud as "one to zero to zero to two".
                "read_back_exactly": _spell_out(value),
            }
        )

    @staticmethod
    def _as_json_object(result: str) -> str:
        """Coerces a tool's return value into the stringified JSON *object*
        Nova Sonic requires for `toolResult.content`.

        Real incident, and it took a whole call down: `search_knowledge_base`
        returns the retrieved passages as plain prose, which every other
        tool here does not (they all return `json.dumps({...})`). The old
        Bedrock Converse API accepted plain text in a toolResult, so this
        was correct for years; Nova Sonic rejects it with
        `ValidationException: Tool Response parsing error` and **closes the
        stream**, which ended the call mid-sentence while the caller was
        asking about the returns policy.

        Fixed here at the boundary rather than in the one offending tool,
        deliberately: tools return `str` by contract (see tool_spec.py, kept
        free of any provider's API shape), so any tool - including one added
        later - can return prose. Normalising once here means no tool can
        ever kill a session this way again, and no future tool author has
        to know this rule exists.
        """
        try:
            parsed = json.loads(result)
        except (json.JSONDecodeError, TypeError):
            return json.dumps({"result": result})
        # A bare string, list or number is valid JSON but not an object,
        # and is rejected the same way.
        if not isinstance(parsed, dict):
            return json.dumps({"result": result})
        return result

    async def _send_tool_result(self, tool_use_id: str, content: str) -> None:
        content_name = str(uuid.uuid4())
        await self._send(
            {
                "event": {
                    "contentStart": {
                        "promptName": self._prompt_name,
                        "contentName": content_name,
                        "interactive": False,
                        "type": "TOOL",
                        "role": "TOOL",
                        "toolResultInputConfiguration": {
                            "toolUseId": tool_use_id,
                            "type": "TEXT",
                            "textInputConfiguration": {"mediaType": "text/plain"},
                        },
                    }
                }
            }
        )
        await self._send(
            {
                "event": {
                    "toolResult": {
                        "promptName": self._prompt_name,
                        "contentName": content_name,
                        # Normalised, never sent raw - see _as_json_object.
                        "content": self._as_json_object(content),
                    }
                }
            }
        )
        await self._send(
            {
                "event": {
                    "contentEnd": {
                        "promptName": self._prompt_name,
                        "contentName": content_name,
                    }
                }
            }
        )
