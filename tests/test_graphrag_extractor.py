"""GraphRAG step 4: extracting entities and relationships from chunks."""

import json

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_neo4j.graphs.graph_document import GraphDocument, Node, Relationship

from my_agent.utils.graphrag import extractor
from my_agent.utils.graphrag.extractor import extract_graph, get_graph_transformer


def chunk(chunk_id, text="Salah plays for Liverpool."):
    return Document(page_content=text, metadata={"chunk_id": chunk_id})


def graph_for(document, *, with_nodes=True):
    if not with_nodes:
        return GraphDocument(nodes=[], relationships=[], source=document)
    player = Node(id="Mohamed Salah", type="Person")
    team = Node(id="Liverpool", type="Team")
    return GraphDocument(
        nodes=[player, team],
        relationships=[Relationship(source=player, target=team, type="PLAYS_FOR")],
        source=document,
    )


class ScriptedTransformer:
    """Stands in for LLMGraphTransformer: per chunk_id, return a graph, an empty graph, or raise."""

    def __init__(self, failing=(), empty=()):
        self.failing = set(failing)
        self.empty = set(empty)
        self.seen = []

    def process_response(self, document):
        chunk_id = document.metadata["chunk_id"]
        self.seen.append(chunk_id)
        if chunk_id in self.failing:
            raise RuntimeError("ThrottlingException")
        return graph_for(document, with_nodes=chunk_id not in self.empty)


def test_each_chunk_becomes_a_graph_document_sourced_from_that_chunk():
    chunks = [chunk("a:0"), chunk("a:1")]

    result = extract_graph(chunks, transformer=ScriptedTransformer())

    assert [g.source.metadata["chunk_id"] for g in result] == ["a:0", "a:1"]
    assert [n.id for n in result[0].nodes] == ["Mohamed Salah", "Liverpool"]


def test_a_failing_chunk_is_skipped_and_the_rest_still_return():
    chunks = [chunk("a:0"), chunk("a:1"), chunk("a:2")]

    result = extract_graph(chunks, transformer=ScriptedTransformer(failing={"a:1"}))

    assert [g.source.metadata["chunk_id"] for g in result] == ["a:0", "a:2"]


def test_all_chunks_failing_raises_instead_of_returning_an_empty_graph():
    chunks = [chunk("a:0"), chunk("a:1")]

    with pytest.raises(RuntimeError, match="all 2 chunks"):
        extract_graph(chunks, transformer=ScriptedTransformer(failing={"a:0", "a:1"}))


def test_chunks_already_stored_are_not_sent_to_the_llm():
    transformer = ScriptedTransformer()
    chunks = [chunk("a:0"), chunk("a:1"), chunk("a:2")]

    result = extract_graph(chunks, transformer=transformer, skip_chunk_ids={"a:0", "a:2"})

    assert transformer.seen == ["a:1"]
    assert [g.source.metadata["chunk_id"] for g in result] == ["a:1"]


def test_a_result_without_entities_is_dropped():
    chunks = [chunk("a:0"), chunk("a:1")]

    result = extract_graph(chunks, transformer=ScriptedTransformer(empty={"a:0"}))

    assert [g.source.metadata["chunk_id"] for g in result] == ["a:1"]


@pytest.mark.parametrize(
    ("chunks", "skip"),
    [([], frozenset()), ([chunk("a:0")], frozenset({"a:0"}))],
    ids=["no-chunks", "all-skipped"],
)
def test_nothing_to_extract_returns_empty_without_building_the_llm(monkeypatch, chunks, skip):
    def refuse():
        raise AssertionError("transformer should not be built")

    monkeypatch.setattr(extractor, "get_graph_transformer", refuse)

    assert extract_graph(chunks, skip_chunk_ids=skip) == []


def test_json_mode_transformer_keeps_only_schema_labels(monkeypatch):
    triples = [
        {"head": "Ada Lovelace", "head_type": "Person", "relation": "WORKS_FOR",
         "tail": "Babbage Co", "tail_type": "Organization"},
        {"head": "Ada Lovelace", "head_type": "Person", "relation": "LIKES",
         "tail": "Babbage Co", "tail_type": "Organization"},
        {"head": "Tea", "head_type": "Beverage", "relation": "RELATED_TO",
         "tail": "Ada Lovelace", "tail_type": "Person"},
    ]
    model = GenericFakeChatModel(messages=iter([AIMessage(json.dumps(triples))]))
    monkeypatch.setattr(extractor, "get_extraction_llm", lambda: model)
    monkeypatch.setenv("GRAPHRAG_IGNORE_TOOL_USAGE", "true")

    graph = get_graph_transformer().process_response(chunk("a:0", "Ada worked for Babbage Co."))

    assert sorted((n.id, n.type) for n in graph.nodes) == [
        ("Ada Lovelace", "Person"),
        ("Babbage Co", "Organization"),
    ]
    assert [(r.source.id, r.type, r.target.id) for r in graph.relationships] == [
        ("Ada Lovelace", "WORKS_FOR", "Babbage Co"),
    ]
