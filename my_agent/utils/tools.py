"""Tools available to the phone agent graph."""

import logging

from langchain_core.tools import tool

from my_agent.utils.graphrag.retriever import retrieve_context

logger = logging.getLogger(__name__)

UNAVAILABLE_MESSAGE = "The knowledge base is unavailable right now."


@tool
def search_knowledge_base(query: str) -> str:
    """Search the news knowledge base (a knowledge graph of news articles).

    Use this for any factual or news question about people, organizations,
    sports teams, products, events, places, films, games or books. Answer only
    from what it returns.

    Args:
        query: A short search phrase containing the key names and terms from the
            caller's question, for example "Sam Altman OpenAI board".
    """
    try:
        return retrieve_context(query)
    except Exception as error:
        # Type only: Neo4j/Bedrock errors are never echoed to the caller or the log.
        logger.error("Knowledge base search failed: %s", type(error).__name__)
        return UNAVAILABLE_MESSAGE


TOOLS = [search_knowledge_base]
