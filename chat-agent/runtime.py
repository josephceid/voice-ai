import logging
from typing import Any

from bedrock_agentcore.runtime import BedrockAgentCoreApp, RequestContext
from strands import Agent
from strands.hooks import AfterToolCallEvent

from cards import capture_cards, start_turn, turn_cards
from greenleaf import configure_logging, create_agent, system_prompt
from parts import from_model_text
from tools.get_decking_quote import get_decking_quote
from tools.get_order_status import get_order_status
from tools.get_product_price import get_product_price
from tools.request_live_agent import request_live_agent
from tools.search_knowledge_base import search_knowledge_base

configure_logging()
logger = logging.getLogger(__name__)

app = BedrockAgentCoreApp()

# AgentCore routes every request for a session to the same instance, so the
# conversation can live in memory for as long as that instance does.
_agents: dict[str, Agent] = {}


@app.entrypoint
def invoke(payload: dict[str, Any], context: RequestContext) -> dict[str, Any]:
    # AgentCore's session is the conversation.
    conversation_id = context.session_id or payload["conversation_id"]
    message = payload["message"]
    channel = payload.get("channel", "web")
    trade_session = payload.get("trade_session") is True
    logger.info(
        "Message for conversation %s (channel=%s, trade=%s)",
        conversation_id,
        channel,
        trade_session,
    )

    agent = _agents.get(conversation_id)
    if agent is None:
        logger.info("Starting a new agent for conversation %s", conversation_id)
        agent = create_agent(
            tools=[
                get_order_status,
                get_product_price,
                get_decking_quote,
                search_knowledge_base,
                request_live_agent,
            ],
            callback_handler=None,
        )
        agent.add_hook(capture_cards, AfterToolCallEvent)
        _agents[conversation_id] = agent

    # A customer can sign in to a trade account part-way through a chat.
    agent.system_prompt = system_prompt(trade_session)
    start_turn(agent)
    result = agent(
        message,
        invocation_state={
            "conversation_id": conversation_id,
            "channel": channel,
            "trade_session": trade_session,
        },
    )
    return {"parts": from_model_text(str(result)) + turn_cards(agent)}


if __name__ == "__main__":
    app.run()
