import json
import logging
import threading
import urllib.parse

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection, connect

logger = logging.getLogger(__name__)


class LiveChat:
    def __init__(self, url: str, session_id: str):
        query = urllib.parse.urlencode({"role": "customer", "session_id": session_id})
        self.session_id = session_id
        self.connection: ClientConnection = connect(f"{url}?{query}")
        self.ended = threading.Event()
        self.transcript: list[str] = []
        logger.info("Connected to live chat as customer for session %s", session_id)
        threading.Thread(target=self._receive, daemon=True).start()

    def send(self, text: str) -> None:
        logger.info("Sending message to agent for session %s", self.session_id)
        self.connection.send(json.dumps({"action": "message", "text": text}))
        self.transcript.append(f"Customer: {text}")

    def handback_note(self) -> str:
        lines = "\n".join(self.transcript) or "(no messages)"
        return (
            "[The live chat with a team member has ended and the customer is back "
            f"with you. What was said:\n{lines}]"
        )

    def close(self) -> None:
        self.connection.close()

    def _receive(self) -> None:
        try:
            for raw in self.connection:
                event = json.loads(raw)
                logger.info("Live chat event: %s", event.get("type"))
                if event.get("type") == "agent_joined":
                    print(f"\n{event.get('agent_name') or 'A team member'} has joined the chat.")
                elif event.get("type") == "message":
                    line = f"{event.get('agent_name') or 'Agent'}: {event.get('text')}"
                    self.transcript.append(line)
                    print(f"\n{line}")
                elif event.get("type") == "chat_ended":
                    print("\nThe team member has ended the chat. You're back with the assistant.")
                    self.ended.set()
                    self.close()
        except ConnectionClosed:
            logger.info("Live chat connection closed for session %s", self.session_id)
        self.ended.set()
