"""Node functions for the phone agent graph."""

import os
from functools import lru_cache

from langchain_aws import ChatBedrockConverse
from langchain_core.messages import SystemMessage

from my_agent.utils.state import State
from my_agent.utils.tools import TOOLS

SYSTEM_PROMPT = (
    "You are a friendly phone assistant. Your replies are spoken aloud, so keep "
    "them short and conversational: one to three sentences, no markdown, lists, "
    "or emojis. "
    "For any factual or news question, first call the knowledge base search tool "
    "with a short phrase containing the key names from the question, then answer "
    "only from what it returns. If it finds nothing relevant, say plainly that you "
    "don't know. Greetings and small talk need no search."
)


@lru_cache(maxsize=1)
def get_model() -> ChatBedrockConverse:
    """Build the Bedrock chat model once. Credentials come from AWS_* env vars."""
    return ChatBedrockConverse(
        model=os.environ.get("BEDROCK_MODEL_ID", "us.amazon.nova-micro-v1:0"),
        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
        max_tokens=1024,
    )


def chatbot(state: State) -> dict:
    """Answer the latest user message using the full conversation history.

    The model may reply directly or request a tool call; the graph routes
    tool calls to the tools node and back here with the results.
    """
    model = get_model().bind_tools(TOOLS)
    response = model.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
    return {"messages": [response]}
