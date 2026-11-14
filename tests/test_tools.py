"""The search_knowledge_base tool: its contract with the model and its failure mode."""

from my_agent.utils import tools
from my_agent.utils.tools import TOOLS, UNAVAILABLE_MESSAGE, search_knowledge_base


def test_tool_is_exposed_under_its_function_name():
    assert search_knowledge_base.name == "search_knowledge_base"


def test_tool_takes_a_single_query_argument():
    assert list(search_knowledge_base.args) == ["query"]


def test_tools_list_contains_only_the_knowledge_base_search():
    assert TOOLS == [search_knowledge_base]


def test_tool_returns_the_retrieved_context_for_its_query(monkeypatch):
    monkeypatch.setattr(tools, "retrieve_context", lambda q: f"context for {q}")

    result = search_knowledge_base.invoke({"query": "Sam Altman OpenAI"})

    assert result == "context for Sam Altman OpenAI"


def test_tool_returns_unavailable_message_when_retrieval_fails(monkeypatch):
    def broken(query):
        raise ConnectionError("neo4j down")

    monkeypatch.setattr(tools, "retrieve_context", broken)

    result = search_knowledge_base.invoke({"query": "anything"})

    assert result == UNAVAILABLE_MESSAGE


def test_failure_message_does_not_leak_the_underlying_error(monkeypatch):
    def broken(query):
        raise ConnectionError("bolt://secret-host:7687 refused")

    monkeypatch.setattr(tools, "retrieve_context", broken)

    result = search_knowledge_base.invoke({"query": "anything"})

    assert "secret-host" not in result
