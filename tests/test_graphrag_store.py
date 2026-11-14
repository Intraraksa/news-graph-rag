"""GraphRAG step 6: writing the graph to Neo4j (the Neo4jGraph boundary is faked)."""

import pytest
from langchain_core.documents import Document
from langchain_neo4j.graphs.graph_document import GraphDocument, Node

from my_agent.utils.graphrag import store
from my_agent.utils.graphrag.schema import DOCUMENT_FULLTEXT_INDEX, ENTITY_FULLTEXT_INDEX

SECRET = "s3cret-pass"


class FakeGraph:
    """Stands in for Neo4jGraph: records calls, returns scripted query rows."""

    def __init__(self, rows=()):
        self.rows = list(rows)
        self.queries = []
        self.writes = []
        self.calls = []

    def query(self, cypher, params=None):
        self.queries.append(cypher)
        self.calls.append("query")
        return self.rows

    def add_graph_documents(self, graph_docs, **kwargs):
        self.writes.append(kwargs)
        self.calls.append("add_graph_documents")

    def refresh_schema(self):
        self.calls.append("refresh_schema")


def graph_doc(chunk_id):
    source = Document(page_content="Salah", metadata={"chunk_id": chunk_id, "id": chunk_id})
    return GraphDocument(nodes=[Node(id="salah", type="Person")], relationships=[], source=source)


@pytest.fixture
def neo4j_env(monkeypatch):
    monkeypatch.setenv("NEO4J_URI", "neo4j+s://example.databases.neo4j.io")
    monkeypatch.setenv("NEO4J_USERNAME", "reader")
    monkeypatch.setenv("NEO4J_PASSWORD", SECRET)
    monkeypatch.delenv("NEO4J_DATABASE", raising=False)


@pytest.fixture
def recorded_client(monkeypatch):
    """Replace the Neo4jGraph class with a recorder of its constructor kwargs."""
    seen = {}

    def fake_client(**kwargs):
        seen.update(kwargs)
        return FakeGraph()

    monkeypatch.setattr(store, "Neo4jGraph", fake_client)
    return seen


def test_missing_uri_raises_naming_the_key(neo4j_env, monkeypatch):
    monkeypatch.setenv("NEO4J_URI", "")

    with pytest.raises(ValueError, match="NEO4J_URI"):
        store.get_neo4j_graph()


def test_missing_setting_error_never_contains_the_password(neo4j_env, monkeypatch):
    monkeypatch.delenv("NEO4J_URI")

    with pytest.raises(ValueError) as error:
        store.get_neo4j_graph()

    assert SECRET not in str(error.value)


def test_client_is_built_from_the_env_settings(neo4j_env, recorded_client):
    store.get_neo4j_graph()

    assert (
        recorded_client["url"],
        recorded_client["username"],
        recorded_client["password"],
    ) == ("neo4j+s://example.databases.neo4j.io", "reader", SECRET)


def test_database_defaults_to_neo4j(neo4j_env, recorded_client):
    store.get_neo4j_graph()

    assert recorded_client["database"] == "neo4j"


def test_every_schema_statement_is_idempotent():
    graph = FakeGraph()

    store.ensure_schema(graph)

    assert all("IF NOT EXISTS" in q for q in graph.queries)


def test_schema_creates_the_entity_fulltext_index():
    graph = FakeGraph()

    store.ensure_schema(graph)

    assert any(f"FULLTEXT INDEX {ENTITY_FULLTEXT_INDEX} " in q for q in graph.queries)


def test_schema_creates_the_document_text_fulltext_index():
    graph = FakeGraph()

    store.ensure_schema(graph)

    assert any(
        f"FULLTEXT INDEX {DOCUMENT_FULLTEXT_INDEX} " in q and "[d.text, d.title]" in q
        for q in graph.queries
    )


def test_save_writes_entities_with_base_label_and_source_documents():
    graph = FakeGraph()

    store.save_graph([graph_doc("a:0")], graph)

    assert graph.writes == [{"baseEntityLabel": True, "include_source": True}]


def test_save_refreshes_the_schema_after_writing():
    graph = FakeGraph()

    store.save_graph([graph_doc("a:0")], graph)

    assert graph.calls == ["add_graph_documents", "refresh_schema"]


def test_saving_nothing_leaves_the_database_untouched():
    graph = FakeGraph()

    store.save_graph([], graph)

    assert graph.calls == []


def test_stored_chunk_ids_come_from_the_document_rows():
    graph = FakeGraph(rows=[{"chunk_id": "a:0"}, {"chunk_id": "b:2"}])

    assert store.stored_chunk_ids(graph) == frozenset({"a:0", "b:2"})
