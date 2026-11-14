"""Conversation memory: per-thread history via the checkpointer and add_messages reducer."""

from langchain_core.messages import HumanMessage

from my_agent.agent import build_graph
from tests.fakes import as_pairs


def _turn(graph, text, thread_id):
    return graph.invoke(
        {"messages": [HumanMessage(text)]},
        {"configurable": {"thread_id": thread_id}},
    )


def test_same_thread_sends_earlier_turns_to_model(scripted_model, saver):
    model = scripted_model("Hi Ana.", "Your name is Ana.")
    graph = build_graph(checkpointer=saver)
    _turn(graph, "My name is Ana.", "caller-1")

    _turn(graph, "What is my name?", "caller-1")

    assert as_pairs(model.calls[1][1:]) == [
        ("human", "My name is Ana."),
        ("ai", "Hi Ana."),
        ("human", "What is my name?"),
    ]


def test_same_thread_state_accumulates_all_turns(scripted_model, saver):
    scripted_model("Hi Ana.", "Your name is Ana.")
    graph = build_graph(checkpointer=saver)
    _turn(graph, "My name is Ana.", "caller-1")

    result = _turn(graph, "What is my name?", "caller-1")

    assert as_pairs(result["messages"]) == [
        ("human", "My name is Ana."),
        ("ai", "Hi Ana."),
        ("human", "What is my name?"),
        ("ai", "Your name is Ana."),
    ]


def test_different_thread_does_not_see_other_thread_history(scripted_model, saver):
    model = scripted_model("Hi Ana.", "I do not know your name.")
    graph = build_graph(checkpointer=saver)
    _turn(graph, "My name is Ana.", "caller-1")

    _turn(graph, "What is my name?", "caller-2")

    assert as_pairs(model.calls[1][1:]) == [("human", "What is my name?")]


def test_without_checkpointer_second_invoke_has_no_memory(scripted_model):
    model = scripted_model("Hi Ana.", "I do not know your name.")
    graph = build_graph()
    _turn(graph, "My name is Ana.", "caller-1")

    _turn(graph, "What is my name?", "caller-1")

    assert as_pairs(model.calls[1][1:]) == [("human", "What is my name?")]
