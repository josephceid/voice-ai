from typing import Any

import pytest

import conversation_service
from conversation_service import handle_customer_message


class FakeConversations:
    def __init__(self) -> None:
        self.items: dict[str, dict[str, Any]] = {}
        self.contacts: list[tuple[str, str | None, str | None, str]] = []

    def create(self, conversation_id: str, channel: str) -> None:
        self.items.setdefault(conversation_id, {"status": "bot", "channel": channel})

    def get(self, conversation_id: str) -> dict[str, Any]:
        return dict(self.items.get(conversation_id, {}))

    def record_storefront_email(self, conversation_id: str, email: str) -> None:
        self.items[conversation_id].setdefault("storefront_email", email)

    def record_contact_details(
        self, conversation_id: str, email: str | None, phone: str | None, source: str
    ) -> None:
        self.contacts.append((conversation_id, email, phone, source))

    def record_message_at(self, conversation_id: str, at: str) -> None:
        self.items[conversation_id]["last_message_at"] = at


class FakeMessages:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def append(
        self, conversation_id: str, author: str, parts: list[Any], channel: str
    ) -> dict[str, Any]:
        item = {
            "conversation_id": conversation_id,
            "author": author,
            "parts": parts,
            "channel": channel,
            "created_at": f"2026-10-31T00:00:{len(self.items):02d}.000000Z",
        }
        self.items.append(item)
        return item

    def list(self, conversation_id: str) -> list[dict[str, Any]]:
        return [m for m in self.items if m["conversation_id"] == conversation_id]


@pytest.fixture
def stores(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeConversations, FakeMessages]:
    conversations, messages = FakeConversations(), FakeMessages()
    monkeypatch.setattr(conversation_service, "conversations", lambda: conversations)
    monkeypatch.setattr(conversation_service, "messages", lambda: messages)
    return conversations, messages


def _text(text: str) -> dict[str, str]:
    return {"type": "text", "text": text}


def test_a_message_and_its_reply_are_both_stored(
    stores: tuple[FakeConversations, FakeMessages],
) -> None:
    conversations, messages = stores
    asked: list[tuple[Any, ...]] = []

    def agent(*args: Any) -> list[dict[str, str]]:
        asked.append(args)
        return [_text("Hello!")]

    reply = handle_customer_message("c1", "web", "hi", agent, storefront_email="a@b.com")

    assert reply.parts == [_text("Hello!")]
    assert reply.status == "bot"
    assert asked == [("c1", "web", "hi", False)]
    assert [(m["author"], m["parts"]) for m in messages.items] == [
        ("customer", [_text("hi")]),
        ("bot", [_text("Hello!")]),
    ]
    assert conversations.items["c1"]["storefront_email"] == "a@b.com"
    assert conversations.items["c1"]["last_message_at"] == messages.items[-1]["created_at"]


def test_the_bot_stays_quiet_while_a_human_has_the_conversation(
    stores: tuple[FakeConversations, FakeMessages],
) -> None:
    conversations, messages = stores
    conversations.items["c1"] = {"status": "live"}

    def agent(*_args: Any) -> list[Any]:
        raise AssertionError("the agent must not be called")

    reply = handle_customer_message("c1", "web", "are you there?", agent)

    assert reply.parts is None
    assert reply.status == "live"
    # The customer's message is still kept for the human.
    assert [m["author"] for m in messages.items] == ["customer"]


def test_a_failed_agent_call_still_gets_a_reply(
    stores: tuple[FakeConversations, FakeMessages],
) -> None:
    def agent(*_args: Any) -> list[Any]:
        raise RuntimeError("AgentCore down")

    reply = handle_customer_message("c1", "web", "hi", agent)

    assert reply.parts is not None
    assert "trouble" in reply.parts[0]["text"]


def test_an_email_the_customer_typed_is_recorded(
    stores: tuple[FakeConversations, FakeMessages],
) -> None:
    conversations, _ = stores

    handle_customer_message("c1", "web", "it's jo@example.com", lambda *_a: [_text("ok")])

    assert conversations.contacts == [("c1", "jo@example.com", None, "chat message")]


def test_the_bot_is_told_what_was_said_while_a_human_had_the_chat(
    stores: tuple[FakeConversations, FakeMessages],
) -> None:
    _, messages = stores
    messages.append("c1", "bot", [_text("Connecting you now.")], "web")
    messages.append("c1", "agent", [_text("Hi, Sam here")], "web")
    messages.append("c1", "customer", [_text("thanks Sam")], "web")
    asked: list[str] = []

    def agent(_cid: str, _channel: str, message: str, _trade: bool) -> list[Any]:
        asked.append(message)
        return [_text("Welcome back")]

    handle_customer_message("c1", "web", "hi bot", agent)

    assert asked[0].startswith("[The live chat with a team member has ended")
    assert "Team member: Hi, Sam here\nCustomer: thanks Sam]" in asked[0]
    assert asked[0].endswith("\n\nhi bot")
