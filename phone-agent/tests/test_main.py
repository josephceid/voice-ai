import os
from unittest.mock import patch

import pytest

# voice_ai.main constructs Settings() at import time, which requires these -
# must be set before the import below runs.
os.environ.setdefault("TWILIO_STREAM_TOKEN", "test-token-for-unit-tests")
os.environ.setdefault("DOMAIN_NAME", "voice-ai-test.example.com")
os.environ.setdefault("TWILIO_ACCOUNT_SID", "ACtest")
os.environ.setdefault("TWILIO_AUTH_TOKEN", "test-auth-token")
os.environ.setdefault("KNOWLEDGE_BASE_ID", "test-kb-id")
os.environ.setdefault("SHOPIFY_SHOP_DOMAIN", "test-store.myshopify.com")
os.environ.setdefault("SHOPIFY_CLIENT_ID", "test-shopify-client-id")
os.environ.setdefault("SHOPIFY_CLIENT_SECRET", "test-shopify-client-secret")
os.environ.setdefault("SHIP24_API_KEY", "test-ship24-key")

from fastapi.testclient import TestClient  # noqa: E402
from twilio.request_validator import RequestValidator  # noqa: E402

from voice_ai.main import (  # noqa: E402
    _RECORDING_STATUS_CALLBACK_URL,
    SYSTEM_PROMPT,
    _build_speech_to_speech,
    _build_twiml,
    app,
    settings,
)
from voice_ai.pipeline.gemini_live import GeminiLiveSpeechToSpeech  # noqa: E402
from voice_ai.pipeline.speech_to_speech import (  # noqa: E402
    _FAREWELL_MARKER,
    NovaSonicSpeechToSpeech,
)


def test_system_prompt_requires_the_word_the_hangup_backstop_matches_on() -> None:
    # This is a contract between SYSTEM_PROMPT and speech_to_speech.py's
    # _FAREWELL_MARKER, not a style assertion, so it is asserted from the
    # constant rather than from a literal here.
    #
    # Real incident: WHEN THE CALL IS DONE was relaxed from a fixed closing
    # line to "say goodbye in your own words, naturally". The backstop
    # matches the literal word, and it - not the model - is what ends most
    # calls, because the model routinely speaks a closing line and never
    # calls end_call. A closing of "have a great day" matched nothing and
    # the call stayed open until the caller hung up. Reword the closing
    # freely; the word has to survive, or the marker has to stop being one.
    assert _FAREWELL_MARKER in SYSTEM_PROMPT.lower()
    assert "call end_call" in SYSTEM_PROMPT


def test_system_prompt_forbids_looking_up_an_order_in_the_read_back_turn() -> None:
    # Regression guard for SYSTEM_PROMPT edit 8 (see main.py's comment):
    # on a real call the model read the order number back and called
    # get_order_status in the same turn, answering before the caller had
    # confirmed. The rule that closes that gap must survive future prompt
    # rewording - it's a turn-boundary instruction, not a style choice.
    assert "Never call get_order_status in the same turn as reading a" in SYSTEM_PROMPT
    assert "Only once the caller has confirmed the number, call get_order_status" in SYSTEM_PROMPT


def test_system_prompt_forbids_clumping_letters_in_the_order_number_read_back() -> None:
    # Regression guard for SYSTEM_PROMPT edit 9 (see main.py's comment): a
    # real call had the caller say "UITHPUHEH" correctly and STT capture it
    # correctly, but the assistant's own read-back text grouped it as
    # "UITHP UHEH" - two clumps Cartesia would speak as garbled pseudo-words
    # rather than nine individual letters - and the caller (reasonably)
    # rejected a read-back that was textually correct but audibly wrong.
    # "Digit by digit" alone wasn't a strong enough constraint on the
    # model's own text formatting; this locks in the explicit one.
    assert "Spell out each letter and digit separately" in SYSTEM_PROMPT
    assert "Never group them into clusters of more than one character" in SYSTEM_PROMPT


def test_system_prompt_order_number_read_back_specifies_commas_not_hyphens() -> None:
    # Regression guard for SYSTEM_PROMPT edit 15 (see main.py's comment): a
    # real call had the model correctly separate every character but with
    # hyphens ("1 - 0 - 0 - 1"), and Polly's neural voice read it aloud as
    # "one to zero to zero to one" - the classic text-to-speech behaviour
    # of reading a hyphen between numbers as a range. This locks in the
    # explicit comma instruction that fixed it, without reintroducing a
    # concrete digit example (edit 11's own lesson: any concrete
    # alphanumeric string here risks being parroted as real data).
    assert "separated by commas - never" in SYSTEM_PROMPT
    assert "by hyphens or dashes" in SYSTEM_PROMPT


def test_system_prompt_order_number_read_back_has_no_literal_example_to_parrot() -> None:
    # Regression guard for SYSTEM_PROMPT edit 11 (see main.py's comment):
    # a real call after the Nova Lite switch had the caller say "1021",
    # and the assistant read back edit 9's own literal example string
    # verbatim ("Let me confirm that. U, I, T, H, P, U, H, E, H.") instead
    # of any transformation of "1021" - Nova Lite treated the illustrative
    # example embedded in its own instructions as real content to
    # reproduce. The fix was removing the concrete example outright, not
    # swapping in a different one (any concrete alphanumeric string here
    # carries the same risk) - this locks in that no such string exists in
    # this instruction, and that the caller's-own-characters guard is
    # present instead.
    assert "U, I, T, H, P, U, H, E, H" not in SYSTEM_PROMPT
    assert "UITHP UHEH" not in SYSTEM_PROMPT


def test_system_prompt_lets_the_caller_change_topic_after_a_failure() -> None:
    # Regression guard for SYSTEM_PROMPT edit 12 (see main.py's comment): a
    # real call had get_order_status fail (a genuine Shopify outage), and
    # the assistant then refused a follow-up product question outright,
    # still demanding an order number - nothing told it a topic change was
    # allowed. Locks in the new shared rule that fixed it.
    assert "IF THE CALLER ASKS ABOUT SOMETHING ELSE" in SYSTEM_PROMPT
    assert "Always follow them" in SYSTEM_PROMPT


def test_system_prompt_does_not_end_call_immediately_after_a_lookup_failure() -> None:
    # Regression guard for SYSTEM_PROMPT edit 12: pairing log_callback_request
    # with an immediate end_call (the original wording) would have made the
    # real incident above impossible to recover from - the call would end
    # before the caller got a chance to ask about something else. It must
    # ask if there's anything else first, same as every other resolution.
    assert "lookup_failed" in SYSTEM_PROMPT
    assert "Ask if there's anything" in SYSTEM_PROMPT
    assert "never immediately\nafter logging the callback" in SYSTEM_PROMPT


def test_system_prompt_forces_a_product_check_before_a_decking_quote() -> None:
    # Regression guard for SYSTEM_PROMPT edit 14: a real call had the
    # caller say "decking" with no specific type, and the model called
    # get_decking_quote with that vague name instead of asking which type
    # first, landing on a no_verified_rule dead end for what was possibly
    # meant to be the standard 3.6m board. Locks in the stronger
    # stop-and-wait instruction that fixed it.
    assert "and wait for their" in SYSTEM_PROMPT
    assert "Never call get_decking_quote" in SYSTEM_PROMPT


def test_system_prompt_decking_quote_refusals_fit_the_two_sentence_cap() -> None:
    # Regression guard for SYSTEM_PROMPT edit 14: the old wording asked for
    # three separate sentences (no rate / don't want to guess / logged, team
    # will follow up) but call_handler.py only ever speaks two - the caller
    # never heard that a callback had been logged. Both refusals are now
    # exact two-sentence quoted examples that fit within the cap.
    assert "confirmed rate for that product, and I'd rather not guess." in SYSTEM_PROMPT
    assert "I've\n     logged it for the team to follow up." in SYSTEM_PROMPT
    assert "never say any letters or digits used as examples" in SYSTEM_PROMPT


def test_system_prompt_only_offers_live_tracking_when_a_tracking_number_exists() -> None:
    # Regression guard for SYSTEM_PROMPT edit 10 (see main.py's comment):
    # get_tracking_details must only be called with a real tracking_number
    # from get_order_status, and a null one must still fall back to
    # send_tracking_email - the prompt shouldn't lose that fallback now
    # that live tracking exists.
    assert "call get_tracking_details with that tracking_number" in SYSTEM_PROMPT
    assert "straight to the send_tracking_email fallback above" in SYSTEM_PROMPT


def test_system_prompt_forbids_promising_a_lookup_instead_of_doing_it() -> None:
    # Regression guard for SYSTEM_PROMPT edit 17. Two real calls died in
    # silence on the identical sentence: "Let me check the current
    # tracking status for you. One moment please." Under the old text
    # pipeline the interim line and the tool call happened in one reply(),
    # so announcing the lookup was harmless and even helpful. Under
    # speech-to-speech, speaking ENDS the turn - so the model waited for
    # the caller while the caller waited for the model, and the call died.
    # The prompt must never again tell the model to announce a lookup
    # before making it.
    assert "NEVER PROMISE TO DO SOMETHING INSTEAD OF DOING IT" in SYSTEM_PROMPT
    assert "one moment please" in SYSTEM_PROMPT.lower()
    # The specific instruction that caused it must stay gone.
    assert "this can take a moment" not in SYSTEM_PROMPT


def test_system_prompt_tries_the_general_product_line_when_a_colour_wont_match() -> None:
    # Regression guard for SYSTEM_PROMPT edit 24 (see main.py's comment).
    # Real call: the caller asked about a decking board and named
    # something get_product_price's search never matched, across three
    # attempts. It read like an ASR mishearing of "composite" from the
    # DynamoDB transcript alone - that first fix was wrong. An AWS
    # Transcribe pass over the actual recording (this project's own
    # established check) showed the assistant's audio saying
    # "anthracite" at the exact point the transcript said "amphosite" -
    # a real colour, not a material, and colour isn't searchable yet.
    # The model must stop retrying the identical word and fall back to
    # the general product line instead.
    assert "Colour and finish are not searchable yet" in SYSTEM_PROMPT
    assert "don't\nsearch that same word again" in SYSTEM_PROMPT
    assert "Try the\ngeneral product line on its own instead" in SYSTEM_PROMPT


def test_system_prompt_never_offers_a_restock_date_it_cannot_deliver() -> None:
    # Regression guard for SYSTEM_PROMPT edit 24. On the same real call,
    # once a product was found out of stock the model spontaneously
    # offered "would you like me to check when it might be back in
    # stock" - a capability get_product_price does not have - and then,
    # when taken up on it, admitted "I don't have a tool to check future
    # stock dates directly" instead of logging a callback. The prompt
    # must steer restock questions to IF YOU DON'T HAVE A VERIFIED
    # ANSWER instead of letting the model improvise a promise it can't
    # keep.
    assert "Never\noffer to check when it will be back in stock" in SYSTEM_PROMPT
    assert "under IF YOU DON'T HAVE A VERIFIED ANSWER below" in SYSTEM_PROMPT


def test_system_prompt_forbids_naming_its_own_implementation_to_the_caller() -> None:
    # Regression guard for SYSTEM_PROMPT edit 24: the same real call had
    # the assistant say "I don't have a tool to check future stock dates
    # directly" - naming its own internal mechanism out loud, which reads
    # as broken/robotic rather than like a person who simply can't help
    # with that. Deliberately does NOT forbid "system" ("not showing in
    # our system" is ordinary call-centre phrasing, used elsewhere in
    # this prompt and in real calls) - only the words no human agent
    # would actually say.
    assert "NEVER DESCRIBE YOUR OWN MACHINERY" in SYSTEM_PROMPT
    assert '"tool", "function", "API", or "database"' in SYSTEM_PROMPT


def test_system_prompt_forbids_offering_an_order_lookup_by_name_or_postcode() -> None:
    # Regression guard for SYSTEM_PROMPT edit 25: a real call had the
    # model offer "If not, I can try looking it up with your name and
    # postcode" when the caller didn't have their order number handy -
    # get_order_status(order_number: str) has no such parameter, and no
    # tool anywhere in this project can look up an order any other way.
    # Locks in the explicit order-number-only instruction that fixed it.
    assert "Order lookups\n   only work by order number" in SYSTEM_PROMPT
    assert "there is no way to look one up by name,\n   postcode" in SYSTEM_PROMPT


def test_system_prompt_forbids_inventing_any_lookup_method_generally() -> None:
    # Regression guard for SYSTEM_PROMPT edit 25: the name/postcode
    # incident above is the same failure category as edit 24's
    # restock-date promise (test_system_prompt_never_offers_a_restock_date_it_cannot_deliver),
    # just a different specific instance - this locks in the new shared
    # rule that generalises both instead of leaving it a one-off point
    # fix each time it recurs somewhere new.
    assert "NEVER OFFER A LOOKUP METHOD YOU DON'T HAVE" in SYSTEM_PROMPT
    assert "unless it is one of your real tools" in SYSTEM_PROMPT


def test_system_prompt_keeps_order_status_and_decking_quotes_terse() -> None:
    # Regression guard for SYSTEM_PROMPT edit 26 (deliberate tuning
    # request, not a real-incident fix): order status/tracking and
    # decking-quote replies should be as terse as the facts allow, not
    # the general one-to-three-sentence default every other reply gets.
    assert (
        "For order status, tracking, and decking quotes specifically: be as\n"
        "terse as the facts allow." in SYSTEM_PROMPT
    )


def test_system_prompt_allows_fuller_knowledge_base_answers() -> None:
    # Regression guard for SYSTEM_PROMPT edit 26: the terser style above
    # must not bleed into knowledge-base-sourced answers (policy,
    # delivery, products, materials), which may need the fuller end of
    # the existing sentence-count range to actually answer the question.
    assert "the fuller end of the one-to-three-\nsentence range is fine" in SYSTEM_PROMPT


def test_system_prompt_asks_the_caller_to_repeat_unclear_speech() -> None:
    # Regression guard for SYSTEM_PROMPT edit 27: a real call had the
    # caller's opening request come through genuinely muffled (confirmed
    # independently via Transcribe, not just suspected - Gemini's own
    # input_transcription and Transcribe disagreed with each other, and
    # neither was a confident, sensible request), but the model guessed a
    # specific interpretation and ran with it rather than asking the
    # caller to repeat themselves. This is THE GOLDEN RULE's "never
    # guess" discipline applied to what the caller said, not just to
    # business facts.
    assert "IF YOU DIDN'T CLEARLY HEAR THEM" in SYSTEM_PROMPT
    assert "ask them to repeat or rephrase it" in SYSTEM_PROMPT


def test_build_twiml_embeds_the_stream_url_and_token_as_a_parameter() -> None:
    # Regression check: <Stream url> must NOT carry the token as a query
    # string - Twilio's docs are explicit that url does not support query
    # string parameters at all, so it has to be a <Parameter> child
    # instead. This bit us once already (Twilio silently drops it,
    # call_handler.py then rejects the connection for a missing token).
    xml = _build_twiml("voice-ai.example.com", "abc123", "+441234567890")

    assert '<Stream url="wss://voice-ai.example.com/media-stream">' in xml
    assert "?token=" not in xml
    assert '<Parameter name="token" value="abc123" />' in xml
    assert '<Parameter name="from" value="+441234567890" />' in xml
    assert xml.startswith('<?xml version="1.0" encoding="UTF-8"?>')


def test_build_twiml_escapes_xml_special_characters() -> None:
    xml = _build_twiml("example.com", "a&b<c>", "a&b<c>")

    assert xml.count("a&amp;b&lt;c&gt;") == 2
    assert "a&b<c>" not in xml


def test_build_twiml_has_no_say_verb() -> None:
    # Regression check: the greeting used to be a <Say> here, spoken by
    # Twilio itself using Polly - moved into CallHandler's own `greeting`
    # (spoken through this pipeline's own TTS instead) so the greeting and
    # the AI's replies share the same voice. If <Say> reappears here, the
    # greeting is being spoken twice (once by Twilio, once by our own
    # pipeline) or the voices have drifted apart again.
    xml = _build_twiml("voice-ai.example.com", "abc123", "+441234567890")

    assert "<Say" not in xml


def test_build_twiml_starts_recording_before_connecting_the_stream() -> None:
    # <Start><Recording> - not the REST API (see pipeline/recording.py for
    # why) - must be the very first element, ahead of <Connect>, so the
    # recording captures the greeting's "may be recorded" disclosure too -
    # now spoken from inside the WebSocket session rather than by <Say>,
    # but still the first thing said once the stream connects.
    xml = _build_twiml("voice-ai.example.com", "abc123", "+441234567890")

    assert '<Start><Recording channels="dual"' in xml
    assert "recordingStatusCallback=" in xml
    assert xml.index("<Start>") < xml.index("<Connect>")


def test_twiml_endpoint_embeds_the_caller_number_from_a_post_request() -> None:
    client = TestClient(app)

    response = client.post("/twiml", data={"From": "+441234567890"})

    assert '<Parameter name="from" value="+441234567890" />' in response.text


def test_twiml_endpoint_embeds_the_caller_number_from_a_get_request() -> None:
    # Twilio sends `From` as a query param instead of a form field if the
    # console's Voice webhook is configured for GET rather than POST.
    client = TestClient(app)

    response = client.get("/twiml", params={"From": "+441234567890"})

    assert '<Parameter name="from" value="+441234567890" />' in response.text


def test_twiml_endpoint_tolerates_a_missing_caller_number() -> None:
    # Withheld caller ID, or a request missing `From` entirely - shouldn't
    # 500, just produce an empty value (see call_handler.py's handling of
    # a missing/"anonymous" caller_number).
    client = TestClient(app)

    response = client.post("/twiml", data={})

    assert response.status_code == 200
    assert '<Parameter name="from" value="" />' in response.text


def _signed_recording_status_params(**overrides: str) -> tuple[dict[str, str], str]:
    params = {
        "CallSid": "CA123",
        "RecordingSid": "RE123",
        "RecordingUrl": "https://api.twilio.com/recordings/RE123",
        "RecordingStatus": "completed",
        **overrides,
    }
    validator = RequestValidator(os.environ["TWILIO_AUTH_TOKEN"])
    signature = validator.compute_signature(_RECORDING_STATUS_CALLBACK_URL, params)
    return params, signature


def test_recording_status_stores_the_recording_on_a_valid_completed_callback() -> None:
    params, signature = _signed_recording_status_params()
    client = TestClient(app)

    with patch("voice_ai.main._recording_store.store_recording") as mock_store:
        response = client.post(
            "/recording-status", data=params, headers={"X-Twilio-Signature": signature}
        )

    assert response.status_code == 204
    mock_store.assert_called_once_with(
        call_id="CA123",
        recording_sid="RE123",
        recording_url="https://api.twilio.com/recordings/RE123",
    )


def test_recording_status_rejects_an_invalid_signature() -> None:
    params, _real_signature = _signed_recording_status_params()
    client = TestClient(app)

    with patch("voice_ai.main._recording_store.store_recording") as mock_store:
        response = client.post(
            "/recording-status", data=params, headers={"X-Twilio-Signature": "wrong"}
        )

    assert response.status_code == 403
    mock_store.assert_not_called()


def test_recording_status_does_not_store_a_non_completed_recording() -> None:
    params, signature = _signed_recording_status_params(RecordingStatus="in-progress")
    client = TestClient(app)

    with patch("voice_ai.main._recording_store.store_recording") as mock_store:
        response = client.post(
            "/recording-status", data=params, headers={"X-Twilio-Signature": signature}
        )

    assert response.status_code == 204
    mock_store.assert_not_called()


def test_build_speech_to_speech_defaults_to_nova() -> None:
    # speech_provider defaults to "nova" - every deployment before this
    # branch existed, and still what a real Nova deployment's env leaves
    # unset. Must stay the default so an unrelated env change can never
    # silently move Nova traffic onto Gemini.
    with patch.object(settings, "speech_provider", "nova"):
        result = _build_speech_to_speech([])

    assert isinstance(result, NovaSonicSpeechToSpeech)


def test_build_speech_to_speech_picks_gemini_when_configured() -> None:
    with (
        patch.object(settings, "speech_provider", "gemini"),
        patch.object(settings, "gemini_api_key", "test-gemini-key"),
    ):
        result = _build_speech_to_speech([])

    assert isinstance(result, GeminiLiveSpeechToSpeech)


def test_build_speech_to_speech_refuses_gemini_with_no_api_key() -> None:
    # Settings() must not fail to construct on the Nova deployment (whose
    # env never sets gemini_api_key at all - see config.py's own comment),
    # so this is a plain "" default rather than a required field. The
    # failure has to happen here instead, loudly, the moment a Gemini
    # deployment is actually selected without a real key.
    with (
        patch.object(settings, "speech_provider", "gemini"),
        patch.object(settings, "gemini_api_key", ""),
        pytest.raises(RuntimeError, match="gemini_api_key is not set"),
    ):
        _build_speech_to_speech([])
