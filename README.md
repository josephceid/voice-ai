# Voice & chat AI agents for e-commerce customer service

Production AI agents built for a UK garden-products retailer, extracted here
to show the work. The retailer's name, product ranges, store, AWS accounts and
domains are masked: the shop appears as the fictional **Greenleaf Gardens**,
its ranges as `LeafDeck`, `LeafRail` and so on.

Everything ran on AWS (`eu-west-2`), against a live Shopify store.

| Folder | What it is |
|---|---|
| [`phone-agent/`](phone-agent) | A phone agent: a Twilio number streams call audio over a WebSocket into a **speech-to-speech model** (Amazon Nova 2 Sonic, with Google Gemini Live as an alternative provider), which talks to the caller and calls tools mid-conversation. |
| [`chat-agent/`](chat-agent) | The storefront chat agent: a **Strands** agent hosted on **Bedrock AgentCore**, using Claude on Bedrock, that quotes materials, tracks orders, prices products and adds items to the basket. |
| [`live-chat/`](live-chat) | A WebSocket service that lets a **human agent take over** a chat mid-conversation, plus a scheduled **AI review** of every finished chat for the staff portal. |

## Highlights

**Real-time voice (`phone-agent/`)**
- Twilio Media Streams mu-law audio piped straight into Nova 2 Sonic over a
  Bedrock bidirectional stream, with no separate speech-to-text or
  text-to-speech stage. It replaced an earlier four-stage
  VAD → STT → LLM → TTS pipeline.
- Barge-in, a greeting the model can't produce on its own (the model only
  speaks in response to input), concurrent tool dispatch so a slow lookup
  never blocks the audio loop, and a stall watchdog.
- A second provider (Gemini Live) behind the same session interface.
- Call recording, programmatic hang-up and a local harness that streams a
  WAV file at real-time speed to exercise the whole pipeline without a phone.

**Tools the models can't be trusted to do themselves**
- Material quotes calculated by code from per-product data, never by the
  model: boards per m², pallet rounding, trims by length, balustrade kits
  per run, wall panels as a grid (`material_calculator.py`).
- Live Shopify catalogue search, order lookup and courier tracking (Ship24).
- Guards against known model failures: refusing a measurement, colour or
  order number the customer never actually said, and building quote and
  order cards from tool results rather than from text the model wrote.

**Chat agent (`chat-agent/`)**
- A Strands agent on Bedrock AgentCore, behind a small public proxy Lambda.
- Replies are stored as typed parts (text, options, an order-status card, a
  quote card) so each channel renders them its own way.
- Hands off to a human agent through the live-chat service.

**Live chat and AI review (`live-chat/`)**
- An API Gateway WebSocket backend for human takeover, with several chats
  per agent and a typing indicator that can't get stuck.
- Every finished chat is reviewed by a model: a summary, topic, priority,
  whether a person needs to act and why, and a next step. The quote value
  and whether it went in the basket are computed by code, not asked of the
  model.

## Running the tests

Each folder is its own [uv](https://docs.astral.sh/uv/) project. All AWS
clients are mocked, so no credentials are needed.

```
cd phone-agent && uv sync --extra dev && uv run pytest
cd chat-agent  && uv sync && uv run pytest
cd live-chat   && uv sync --extra dev && uv run pytest

# lint from the repo root
uvx ruff@0.6.8 check .
```

Running the agents for real needs AWS (Bedrock access), Twilio and Shopify
credentials, supplied as environment variables. The infrastructure (AWS CDK)
and the staff portal and storefront widget are not included.
