"""GraphRAG pipeline: the GRAPHRAG_DOC_LIMIT setting that caps ingestion size."""

import pytest
from langchain_core.documents import Document

from my_agent.utils.graphrag import pipeline


@pytest.mark.parametrize("raw", ["", "  "], ids=["empty", "blank"])
def test_empty_doc_limit_means_all_documents(monkeypatch, raw):
    monkeypatch.setenv("GRAPHRAG_DOC_LIMIT", raw)

    assert pipeline.doc_limit_from_env() is None


def test_unset_doc_limit_means_all_documents(monkeypatch):
    monkeypatch.delenv("GRAPHRAG_DOC_LIMIT", raising=False)

    assert pipeline.doc_limit_from_env() is None


def test_doc_limit_is_read_as_an_integer(monkeypatch):
    monkeypatch.setenv("GRAPHRAG_DOC_LIMIT", " 10 ")

    assert pipeline.doc_limit_from_env() == 10


@pytest.mark.parametrize("raw", ["0", "-3", "ten", "2.5"])
def test_invalid_doc_limit_raises_instead_of_ingesting_everything(monkeypatch, raw):
    monkeypatch.setenv("GRAPHRAG_DOC_LIMIT", raw)

    with pytest.raises(ValueError, match="GRAPHRAG_DOC_LIMIT"):
        pipeline.doc_limit_from_env()


def chunk(chunk_id):
    return Document(page_content=f"text of {chunk_id}", metadata={"chunk_id": chunk_id})


@pytest.fixture
def stubbed_pipeline(monkeypatch):
    """Stub every pipeline step; record the loader limit and the chunks sent to extraction.

    The loader yields chunks "a:0" and "a:1"; set seen["stored"] to fake what Neo4j holds.
    """
    seen = {"stored": frozenset()}

    def fake_load(path, *, limit=None):
        seen["limit"] = limit
        return [chunk("a:0"), chunk("a:1")]

    def fake_extract(chunks, *, skip_chunk_ids=frozenset()):
        seen["extracted"] = [c.metadata["chunk_id"] for c in chunks]
        return []

    monkeypatch.setattr(pipeline, "load_documents", fake_load)
    monkeypatch.setattr(pipeline, "chunk_documents", lambda docs: docs)
    monkeypatch.setattr(pipeline, "extract_graph", fake_extract)
    monkeypatch.setattr(pipeline, "build_graph", lambda graph_docs: graph_docs)
    monkeypatch.setattr(pipeline, "ensure_schema", lambda: None)
    monkeypatch.setattr(pipeline, "stored_chunk_ids", lambda: seen["stored"])
    monkeypatch.setattr(pipeline, "save_graph", lambda graph_docs: None)
    return seen


def test_ingest_passes_the_env_doc_limit_to_the_loader(monkeypatch, stubbed_pipeline):
    monkeypatch.setenv("GRAPHRAG_DOC_LIMIT", "10")

    pipeline.ingest("data")

    assert stubbed_pipeline["limit"] == 10


def test_an_explicit_limit_overrides_the_env_value(monkeypatch, stubbed_pipeline):
    monkeypatch.setenv("GRAPHRAG_DOC_LIMIT", "10")

    pipeline.ingest("data", limit=2)

    assert stubbed_pipeline["limit"] == 2


def test_chunks_already_in_neo4j_are_not_extracted_again(stubbed_pipeline):
    stubbed_pipeline["stored"] = frozenset({"a:0"})

    pipeline.ingest("data", limit=1)

    assert stubbed_pipeline["extracted"] == ["a:1"]


def test_extraction_is_skipped_when_every_chunk_is_already_stored(stubbed_pipeline):
    stubbed_pipeline["stored"] = frozenset({"a:0", "a:1"})

    pipeline.ingest("data", limit=1)

    assert "extracted" not in stubbed_pipeline
