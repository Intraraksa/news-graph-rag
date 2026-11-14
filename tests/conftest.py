"""Shared fixtures. No test in this suite may construct a real Bedrock or Neo4j client."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from my_agent.utils import nodes
from my_agent.utils.graphrag import extractor, llm, store
from tests.fakes import ScriptedChatModel


# Captured at import so teardown can clear the real caches even while a test has
# monkeypatched them (monkeypatch undo runs after this fixture's teardown).
_REAL_CACHED = (
    nodes.get_model,
    llm.get_extraction_llm,
    extractor.get_graph_transformer,
    store.get_neo4j_graph,
)


def _refuse_real_bedrock(*args, **kwargs):
    raise AssertionError("A unit test tried to construct a real ChatBedrockConverse")


def _refuse_real_neo4j(*args, **kwargs):
    raise AssertionError("A unit test tried to connect to a real Neo4j database")


def _clear_caches():
    for cached in _REAL_CACHED:
        cached.cache_clear()


@pytest.fixture(autouse=True)
def no_real_bedrock(monkeypatch):
    """Guard: block real model construction and keep model caches test-local."""
    _clear_caches()
    monkeypatch.setattr(nodes, "ChatBedrockConverse", _refuse_real_bedrock)
    monkeypatch.setattr(llm, "ChatBedrockConverse", _refuse_real_bedrock)
    monkeypatch.setattr(store, "Neo4jGraph", _refuse_real_neo4j)
    yield
    _clear_caches()


@pytest.fixture
def scripted_model(monkeypatch):
    """Factory: install a ScriptedChatModel as the node's model and return it."""

    def install(*script):
        model = ScriptedChatModel(script)
        monkeypatch.setattr(nodes, "get_model", lambda: model)
        return model

    return install


@pytest.fixture
def saver():
    """A fresh in-memory checkpointer per test."""
    return InMemorySaver()
