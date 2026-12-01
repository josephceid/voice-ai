"""Retrieval against the Bedrock Knowledge Base built in
infra/infra/voice_infra_stack.py (S3 Vectors-backed - see that file for why).

Uses Bedrock's Retrieve API, not RetrieveAndGenerate: this returns raw
relevant passages as text, which the tool result feeds back into the same
conversation already handling the call (see pipeline/speech_to_speech.py) to
synthesize in its own voice - consistent with how every other tool in this
codebase works (tool returns data, the model reasons over it), rather than
introducing a second, separately-prompted generation step with its own
citation formatting.
"""

import logging

from voice_ai.logging_utils import log_with_fields

logger = logging.getLogger(__name__)

_NO_RESULTS_TEXT = (
    "No matching information was found in the knowledge base for this query. "
    "Do not guess or invent an answer - tell the caller you're not able to "
    "confirm that and offer a callback if it matters to them."
)


class KnowledgeBaseSearch:
    def __init__(self, knowledge_base_id: str, region: str) -> None:
        import boto3

        self._client = boto3.client("bedrock-agent-runtime", region_name=region)
        self._knowledge_base_id = knowledge_base_id

    def search(self, query: str) -> str:
        # Plain sync boto3 call, deliberately NOT asyncio.to_thread-wrapped -
        # same reasoning as CallbackStore.log_callback_request (pipeline/tools.py):
        # this runs from the session's tool-dispatch thread
        # (pipeline/speech_to_speech.py), which is already off the event loop.
        response = self._client.retrieve(
            knowledgeBaseId=self._knowledge_base_id,
            retrievalQuery={"text": query},
        )
        results = response.get("retrievalResults", [])
        if not results:
            log_with_fields(
                logger, logging.INFO, "Knowledge base search returned no results", query=query
            )
            return _NO_RESULTS_TEXT

        # No results is a real, expected outcome (see _NO_RESULTS_TEXT above) -
        # an empty string here would look indistinguishable from a transient
        # failure to the model, so it's spelled out explicitly instead.
        passages = [
            result["content"]["text"] for result in results if result.get("content", {}).get("text")
        ]
        return "\n\n---\n\n".join(passages) if passages else _NO_RESULTS_TEXT
