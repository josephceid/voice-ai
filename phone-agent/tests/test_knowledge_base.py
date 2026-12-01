from unittest.mock import MagicMock, patch

from voice_ai.pipeline.knowledge_base import KnowledgeBaseSearch


def _search_with_fake_client(retrieve_return: dict) -> tuple[KnowledgeBaseSearch, MagicMock]:
    fake_client = MagicMock()
    fake_client.retrieve.return_value = retrieve_return

    with patch("boto3.client", return_value=fake_client):
        search = KnowledgeBaseSearch(knowledge_base_id="kb-123", region="eu-west-2")

    return search, fake_client


def test_search_calls_retrieve_with_the_knowledge_base_id_and_query() -> None:
    search, fake_client = _search_with_fake_client({"retrievalResults": []})

    search.search("what is the returns policy")

    fake_client.retrieve.assert_called_once_with(
        knowledgeBaseId="kb-123",
        retrievalQuery={"text": "what is the returns policy"},
    )


def test_search_joins_multiple_passages() -> None:
    search, _ = _search_with_fake_client(
        {
            "retrievalResults": [
                {"content": {"text": "Passage one"}},
                {"content": {"text": "Passage two"}},
            ]
        }
    )

    result = search.search("query")

    assert "Passage one" in result
    assert "Passage two" in result


def test_search_returns_an_explicit_no_results_message_when_empty() -> None:
    search, _ = _search_with_fake_client({"retrievalResults": []})

    result = search.search("something obscure")

    assert result != ""
    assert "No matching information" in result


def test_search_returns_no_results_message_when_key_is_missing_entirely() -> None:
    search, _ = _search_with_fake_client({})

    result = search.search("something obscure")

    assert "No matching information" in result
