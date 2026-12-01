"""The tool contract, kept deliberately free of any one model's API shape.

Lives in its own module rather than beside either the tools themselves
(pipeline/tools.py) or whatever currently drives the model
(pipeline/speech_to_speech.py) so that neither has to import the other:
tools.py is business logic, speech_to_speech.py is transport, and this is
the only thing they agree on. `input_schema` is plain JSON Schema, which
maps unchanged onto Nova Sonic's `toolSpec.inputSchema.json` (and mapped
unchanged onto the Bedrock Converse API's before it) - that portability is
why the tools survived the speech-to-speech migration untouched.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolSpec:
    """A tool the model may call mid-turn, and how to actually run it.

    `execute` is a plain synchronous callable: every implementation does
    blocking I/O (a Shopify HTTPS call, a DynamoDB write, a Bedrock
    Knowledge Base query), and the session runs it via `asyncio.to_thread`
    so it can never stall the audio pump. That matters more here than it
    did under the old text pipeline - a real Shopify order lookup measured
    ~700ms on a live call, which would be ~35 dropped 20ms audio frames if
    it ran on the event loop.
    """

    name: str
    description: str
    input_schema: dict[str, Any]  # JSON Schema -> toolSpec.inputSchema.json
    execute: Callable[[dict[str, Any], str], str]  # (input, call_id) -> tool result text
    # True for a tool after which there is nothing left to say - end_call.
    # Once it has run, the turn ends instead of the result being sent back
    # for the model to keep talking: on a real call the model kept
    # re-calling end_call on an already-ended call until the iteration cap
    # stopped it. Enforced in code, deterministically, not by prompt wording.
    terminal: bool = False
    # Names an input_schema field whose value must NOT already appear
    # (case/punctuation-insensitive) in the caller's most recent utterance,
    # or this tool call is refused rather than executed - see
    # speech_to_speech.py's tool dispatch. Real, recurring incident, not
    # hypothetical: SYSTEM_PROMPT's own explicit rule ("never call
    # get_order_status in the same turn as reading a number back... the
    # caller must say it's correct first, in a later turn") was violated
    # under two different models (MiniMax M2.5, then Nova Lite), confirmed
    # both times from real call transcripts. Prompt wording alone had
    # already failed to hold this across one model swap before this
    # existed, so it is mechanically unbypassable instead. The intuition:
    # if the caller's own last utterance already contains this value, they
    # just stated or corrected it - it cannot yet be a confirmation of an
    # earlier read-back, so calling now would be premature regardless of
    # what the model intends.
    #
    # Carried over deliberately to the speech-to-speech pipeline rather
    # than assumed fixed by the model change - the failure it guards
    # against recurred across two unrelated models, so treating a third as
    # inherently safe would be exactly the assumption that broke twice.
    confirm_field_not_in_last_message: str | None = None
