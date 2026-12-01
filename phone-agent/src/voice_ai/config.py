from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="")

    aws_region: str = "eu-west-2"
    environment: str = "dev"

    sessions_table_name: str = "voice-ai-sessions-dev"
    callback_requests_table_name: str = "voice-ai-callback-requests-dev"
    recordings_bucket_name: str = "voice-ai-recordings-dev"
    # Amazon Nova 2 Sonic - a single speech-to-speech model that replaced
    # the entire VAD -> STT -> LLM -> TTS pipeline (webrtcvad, Amazon
    # Transcribe streaming, Nova Lite via the Converse API, and Polly),
    # along with all the machinery in call_handler.py that existed to glue
    # those four together. See pipeline/speech_to_speech.py's module
    # docstring for what was verified against the live service before this
    # switch, and CLAUDE.md for the bugs the old design kept producing.
    #
    # NOTE THE REGION: this is the one thing in this system that does not
    # run in eu-west-2. Nova 2 Sonic is genuinely not offered there -
    # confirmed with `bedrock list-foundation-models` across every EU
    # region, not assumed - and eu-north-1 (Stockholm) is the only EU
    # region that has it. Chosen over us-east-1/us-west-2/ap-northeast-1
    # (which also have it) to keep call audio inside the EU, and because
    # it is ~30-40ms RTT from London rather than ~80-90ms transatlantic.
    # Everything else - DynamoDB, S3, the Knowledge Base, Secrets Manager -
    # stays in aws_region.
    speech_model_region: str = "eu-north-1"
    speech_model_id: str = "amazon.nova-2-sonic-v1:0"
    # "amy" is the only en-GB voice Nova 2 Sonic offers (its voice table
    # lists exactly one voice per locale, feminine and masculine where
    # both exist; en-GB has only the feminine one). Conveniently the same
    # voice name this project already used via Polly, so callers do not
    # hear the switch as a change of voice.
    speech_voice_id: str = "amy"
    # HIGH | MEDIUM | LOW - how quickly the model decides the caller has
    # finished speaking. This replaces call_handler.py's old
    # _UTTERANCE_SILENCE_SECONDS, which was a 1.2-second wait bolted on
    # top of Amazon Transcribe's endpointing because Transcribe finalized
    # a caller's order number mid-pause and exposed no sensitivity knob of
    # its own (verified at the time by inspecting the real API signature).
    # This model does expose one, and it costs no fixed latency. LOW is
    # the setting to reach for if callers reading out long order numbers
    # get cut off mid-number again - that is the exact failure it is
    # described as helping with ("better for thoughtful or hesitant
    # speakers").
    speech_endpointing_sensitivity: str = "MEDIUM"
    # Real replies are 1-2 short sentences per SYSTEM_PROMPT's STYLE
    # section. Kept as a backstop rather than a limit expected to bind:
    # this project has had three separate incidents of a model producing
    # far more than intended (a 47.55s reply, a 19s one, and a rambling
    # 29.8s one observed on this very model during migration testing).
    # The hard, deterministic guard is
    # speech_to_speech._MAX_SPOKEN_SENTENCES_PER_REPLY, which drops whole
    # trailing sentences; this only bounds generation.
    speech_max_output_tokens: int = 512

    # Required, no default: this authenticates Twilio's WebSocket connection
    # (see main.py) - injected by ECS from Secrets Manager in a real
    # deployment (compute_stack.py), or set in a local .env for dev. An
    # unset value should fail startup loudly rather than silently accept
    # any connection.
    twilio_stream_token: str

    # Required, no default: this project's own public hostname - used to
    # build the fixed /recording-status callback URL (main.py), which is
    # deliberately never derived from an incoming request (see the comment
    # there on why that would break signature validation behind the ALB).
    domain_name: str

    # Required, no default: your actual Twilio account credentials (not
    # this project's own twilio_stream_token, which is unrelated) - needed
    # to call Twilio's REST API to start/download recordings, and to
    # validate the recording-status callback's signature. Injected from
    # Secrets Manager in a real deployment (compute_stack.py) - see
    # infra/infra/voice_infra_stack.py's TwilioApiCredentials secret for
    # the one-time manual setup step this needs.
    twilio_account_sid: str
    twilio_auth_token: str

    # Which speech-to-speech provider this deployment uses - "nova" (the
    # default, matching every deployment before this field existed) or
    # "gemini". main.py's build_call_handler() branches on this; nothing
    # else in the app knows or cares, since SpeechToSpeech
    # (pipeline/speech_to_speech.py) is the seam both providers implement
    # identically. Deliberately a plain string, not a two-value enum -
    # this is read once from an env var and only ever compared to a
    # literal, an enum would add ceremony without adding safety.
    # Genuinely two separate ECS services (see infra/infra/
    # gemini_compute_stack.py), not a per-call runtime switch - Nova's own
    # deployment never sets this and so is entirely unaffected by
    # anything below.
    speech_provider: str = "nova"
    # Required only when speech_provider="gemini" - validated explicitly
    # in main.py's wiring (a plain pydantic default of "" rather than a
    # required field, since the Nova deployment's .env/task definition
    # never sets this at all and Settings() must not fail to construct
    # there). Get one from Google AI Studio (aistudio.google.com) - see
    # infra/infra/gemini_compute_stack.py's GeminiCredentials secret for
    # the one-time manual setup step. Deliberately the simple API-key path
    # (Google AI Studio), not Vertex AI with a service account - this is
    # an experiment on a second, non-production Twilio number, not a
    # production data-residency decision; Vertex would be the one to
    # revisit if this graduates beyond a spike (see the conversation this
    # was built in for why that distinction was made explicitly at the
    # time, not assumed).
    gemini_api_key: str = ""
    # "gemini-3.1-flash-live-preview" - confirmed as the real, current
    # model id for Gemini Live's native-audio model (not guessed or
    # inferred from an older model generation) - see pipeline/
    # gemini_live.py's own module docstring for what else about this
    # model was verified before building against it, and what remains
    # unverified pending a live test call.
    gemini_model_id: str = "gemini-3.1-flash-live-preview"
    # UNVERIFIED placeholder, not a considered choice the way Nova's
    # speech_voice_id="amy" was (confirmed as the one en-GB voice, matching
    # the project's prior Polly voice exactly) - see gemini_live.py's
    # module docstring. Confirm by ear against a real call.
    gemini_voice_name: str = "Kore"
    gemini_language_code: str = "en-GB"
    gemini_max_output_tokens: int = 512

    health_port: int = 8080

    # Twilio Media Streams audio is 8kHz mono - mu-law on the wire,
    # decoded to 16-bit PCM at the boundary (audio_codec.py). Nova 2 Sonic
    # accepts and returns 8kHz PCM directly (confirmed against the live
    # service), so there is still no resampling anywhere in this pipeline.
    # See README.md "Audio format".
    sample_rate_hz: int = 8000
    # 90 days, not the original 1 hour - the customer portal's Calls/Overview
    # pages (web/) read this table directly, so a session needs to outlive
    # the call by more than long enough for staff to actually look at it.
    # Matches recordings_bucket's existing 90-day S3 lifecycle (infra/infra/
    # voice_infra_stack.py) so the transcript/metadata and the audio expire
    # together rather than one outliving the other.
    session_ttl_seconds: int = 60 * 60 * 24 * 90

    # Required, no default: the Bedrock Knowledge Base backing
    # search_knowledge_base (pipeline/tools.py / pipeline/knowledge_base.py) -
    # built in infra/infra/voice_infra_stack.py, injected as a plain env var
    # (not a secret, it's a resource ID) by compute_stack.py.
    knowledge_base_id: str

    # Required, no default: Shopify custom app credentials backing
    # ShopifyOrderLookup (pipeline/shopify.py), which replaced
    # MockOrderLookup as the live order-status backend. client_id/
    # client_secret, NOT a pre-issued static access token - see
    # shopify.py's module docstring for why (Shopify changed how new
    # custom apps authenticate as of 2026-01-01). Injected from Secrets
    # Manager in a real deployment - see infra/infra/voice_infra_stack.py's
    # ShopifyCredentials secret for the one-time manual setup step.
    shopify_shop_domain: str
    shopify_client_id: str
    shopify_client_secret: str

    # Required, no default: live courier tracking backing get_tracking_details
    # (pipeline/tools.py / pipeline/ship24.py's Ship24TrackingLookup) - lets
    # the assistant answer "where is it exactly" with a real courier status
    # once get_order_status has returned a tracking_number, instead of only
    # ever deflecting to send_tracking_email. Injected from Secrets Manager
    # in a real deployment - see infra/infra/voice_infra_stack.py's
    # Ship24Credentials secret for the one-time manual setup step.
    ship24_api_key: str


settings = Settings()
