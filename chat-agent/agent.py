import os
import uuid

from dotenv import load_dotenv

from greenleaf import configure_logging, create_agent
from live_chat import LiveChat

load_dotenv()
configure_logging()

agent = create_agent(load_tools_from_directory=True)

if __name__ == "__main__":
    conversation_id = str(uuid.uuid4())
    live_chat: LiveChat | None = None
    while True:
        message = input("\nYou: ")
        if message in ("exit", "quit"):
            break
        if live_chat and not live_chat.ended.is_set():
            live_chat.send(message)
            continue
        if live_chat:
            message = f"{live_chat.handback_note()}\n\n{message}"
            live_chat = None

        agent(message, invocation_state={"conversation_id": conversation_id, "channel": "terminal"})
        if agent.state.get("handoff_started"):
            agent.state.delete("handoff_started")
            live_chat = LiveChat(os.environ["CHAT_LIVE_WEBSOCKET_URL"], conversation_id)

    if live_chat:
        live_chat.close()
