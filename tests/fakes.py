"""Test doubles for the Bedrock boundary and small message helpers."""

from langchain_core.messages import AIMessage, HumanMessage


class ScriptedChatModel:
    """Stands in for ChatBedrockConverse: records every input, replies from a script.

    Each script item is either reply text (returned as an AIMessage), an AIMessage
    (returned as-is), or an exception instance (raised).
    """

    def __init__(self, script):
        self._script = iter(script)
        self.calls = []
        self.bound_tools = None

    def bind_tools(self, tools, **kwargs):
        """Record the tools; the scripted replies decide whether tools get called."""
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages, *args, **kwargs):
        self.calls.append(list(messages))
        item = next(self._script)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, AIMessage):
            return item
        return AIMessage(item)


class FakeNeo4jGraph:
    """Stands in for Neo4jGraph on the query side: records every (cypher, params)
    and answers from rows scripted per Cypher constant.

    A scripted value may be a list of rows or an exception instance (raised).
    Unscripted queries return no rows.
    """

    def __init__(self, responses=None):
        self.responses = dict(responses or {})
        self.calls = []

    def query(self, cypher, params=None):
        self.calls.append((cypher, params or {}))
        response = self.responses.get(cypher, [])
        if isinstance(response, BaseException):
            raise response
        return list(response)

    def queries(self):
        return [cypher for cypher, _ in self.calls]


def as_pairs(messages):
    """Reduce messages to (type, content) so assertions ignore generated ids."""
    return [(message.type, message.content) for message in messages]


def alternating_history(turns):
    """Build `turns` human/AI exchanges: human-0, ai-0, human-1, ai-1, ..."""
    history = []
    for index in range(turns):
        history.append(HumanMessage(f"human-{index}"))
        history.append(AIMessage(f"ai-{index}"))
    return history
