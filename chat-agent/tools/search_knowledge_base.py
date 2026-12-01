import logging
import os
import time
from functools import cache

import boto3
from strands import tool

logger = logging.getLogger(__name__)


@tool
def search_knowledge_base(query: str) -> str:
    """
    Search the knowledge base for the given query.
    Returns the answer as a string if found, otherwise an empty string.
    """
    kb = _knowledge_base()
    return kb.search(query)


_NO_RESULTS_TEXT = (
    "No matching information was found in the knowledge base for this query. "
    "Do not guess or invent an answer - tell the customer you're not sure about that."
)


class KnowledgeBase:
    def __init__(self):
        self.client = boto3.client("bedrock-agent-runtime")
        self.knowledge_base_id = os.environ["KNOWLEDGE_BASE_ID"]

    def search(self, query: str) -> str:
        logger.info("Searching knowledge base %s for: %s", self.knowledge_base_id, query)
        started = time.monotonic()
        try:
            response = self.client.retrieve(
                knowledgeBaseId=self.knowledge_base_id,
                retrievalQuery={"text": query},
            )
        except Exception:
            logger.exception("Knowledge base search failed for: %s", query)
            raise
        results = response.get("retrievalResults", [])
        logger.info(
            "Knowledge base returned %d results in %dms",
            len(results),
            (time.monotonic() - started) * 1000,
        )
        for result in results:
            logger.info(
                "  score=%.2f source=%s text=%r",
                result.get("score", 0),
                result.get("location", {}).get("s3Location", {}).get("uri"),
                result.get("content", {}).get("text", "")[:120],
            )
        if not results:
            return _NO_RESULTS_TEXT

        # No results is a real, expected outcome (see _NO_RESULTS_TEXT above) -
        # an empty string here would look indistinguishable from a transient
        # failure to the model, so it's spelled out explicitly instead.
        passages = [
            result["content"]["text"] for result in results if result.get("content", {}).get("text")
        ]
        return "\n\n---\n\n".join(passages) if passages else _NO_RESULTS_TEXT


@cache
def _knowledge_base() -> KnowledgeBase:
    kb = KnowledgeBase()
    # Populate the knowledge base with entries from the credentials or other sources if needed
    return kb
