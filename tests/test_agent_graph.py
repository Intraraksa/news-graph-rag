"""Unit tests for my_agent.agent: graph topology, invoke contract and exported graph."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from my_agent import agent
from my_agent.utils import tools
from tests.fakes import as_pairs


def search_call(query, call_id="call_1"):
    """An AI turn that asks for one knowledge base search."""
    return AIMessage(
        "",
        tool_calls=[{"name": "search_knowledge_base", "args": {"query": query}, "id": call_id}],
    )


@pytest.fixture
def fake_retrieval(monkeypatch):
    """Answer every knowledge base search with a fixed context string."""
    monkeypatch.setattr(tools, "retrieve_context", lambda query: f"FACTS about {query}")


# --- topology ------------------------------------------------------------------


def test_build_graph_has_chatbot_and_tools_nodes():
    graph = agent.build_graph()

    assert sorted(graph.get_graph().nodes) == ["__end__", "__start__", "chatbot", "tools"]


def test_build_graph_loops_chatbot_through_tools_and_can_end():
    graph = agent.build_graph()

    edges = {(edge.source, edge.target) for edge in graph.get_graph().edges}

    assert edges == {
        ("__start__", "chatbot"),
        ("chatbot", "tools"),
        ("chatbot", "__end__"),
        ("tools", "chatbot"),
    }


def test_build_graph_attaches_the_given_checkpointer(saver):
    graph = agent.build_graph(checkpointer=saver)

    assert graph.checkpointer is saver


def test_exported_graph_has_no_checkpointer():
    assert agent.graph.checkpointer is None


def test_chatbot_model_is_bound_to_the_knowledge_base_tool(scripted_model):
    model = scripted_model("Hello")

    agent.build_graph().invoke({"messages": [HumanMessage("Hi")]})

    assert model.bound_tools == [tools.search_knowledge_base]


# --- direct replies (no tool call) --------------------------------------------------


def test_invoke_returns_human_message_followed_by_ai_reply(scripted_model):
    scripted_model("We open at nine.")
    graph = agent.build_graph()

    result = graph.invoke({"messages": [HumanMessage("When do you open?")]})

    assert as_pairs(result["messages"]) == [
        ("human", "When do you open?"),
        ("ai", "We open at nine."),
    ]


def test_invoke_does_not_store_system_prompt_in_state(scripted_model):
    scripted_model("Hello")
    graph = agent.build_graph()

    result = graph.invoke({"messages": [HumanMessage("Hi")]})

    assert [message.type for message in result["messages"]] == ["human", "ai"]


def test_invoke_propagates_model_exception(scripted_model):
    scripted_model(RuntimeError("bedrock unavailable"))
    graph = agent.build_graph()

    with pytest.raises(RuntimeError, match="bedrock unavailable"):
        graph.invoke({"messages": [HumanMessage("Hi")]})


# --- tool round trip ------------------------------------------------------------


def test_tool_call_produces_human_call_result_reply_sequence(scripted_model, fake_retrieval):
    scripted_model(search_call("Hamas Israel"), "Hamas attacked Israel in October.")
    graph = agent.build_graph()

    result = graph.invoke({"messages": [HumanMessage("What happened in Israel?")]})

    assert [message.type for message in result["messages"]] == ["human", "ai", "tool", "ai"]


def test_tool_message_carries_the_retrieved_context(scripted_model, fake_retrieval):
    scripted_model(search_call("Hamas Israel"), "Done.")
    graph = agent.build_graph()

    result = graph.invoke({"messages": [HumanMessage("What happened in Israel?")]})

    assert result["messages"][2].content == "FACTS about Hamas Israel"


def test_model_sees_the_tool_result_before_its_final_reply(scripted_model, fake_retrieval):
    model = scripted_model(search_call("Hamas Israel"), "Done.")
    graph = agent.build_graph()

    graph.invoke({"messages": [HumanMessage("What happened in Israel?")]})

    assert model.calls[1][-1].content == "FACTS about Hamas Israel"


def test_final_reply_follows_the_tool_result(scripted_model, fake_retrieval):
    scripted_model(search_call("Hamas Israel"), "Hamas attacked Israel in October.")
    graph = agent.build_graph()

    result = graph.invoke({"messages": [HumanMessage("What happened in Israel?")]})

    assert result["messages"][-1].content == "Hamas attacked Israel in October."
