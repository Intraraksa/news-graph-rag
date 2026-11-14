"""Offline ingestion: run steps 1-6 end to end.

Usage: .venv/Scripts/python -m my_agent.utils.graphrag.pipeline data/

Set GRAPHRAG_DOC_LIMIT in .env to ingest only the first N documents
(sorted by path); leave it empty to ingest everything.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from my_agent.utils.graphrag.chunker import chunk_documents
from my_agent.utils.graphrag.extractor import extract_graph
from my_agent.utils.graphrag.graph_builder import build_graph
from my_agent.utils.graphrag.loader import load_documents
from my_agent.utils.graphrag.store import ensure_schema, save_graph, stored_chunk_ids

logger = logging.getLogger(__name__)


def doc_limit_from_env() -> int | None:
    """Read GRAPHRAG_DOC_LIMIT: a positive int, or None (empty/unset) for all documents.

    Raises ValueError for anything else, so a typo never silently ingests the full corpus.
    """
    raw = os.environ.get("GRAPHRAG_DOC_LIMIT", "").strip()
    if not raw:
        return None
    try:
        limit = int(raw)
    except ValueError:
        raise ValueError(f"GRAPHRAG_DOC_LIMIT must be a positive integer, got {raw!r}") from None
    if limit <= 0:
        raise ValueError(f"GRAPHRAG_DOC_LIMIT must be a positive integer, got {raw!r}")
    return limit


def ingest(path: str | Path, *, limit: int | None = None) -> None:
    """Load, chunk, extract, build and store a knowledge graph from `path`.

    `limit` caps the number of documents; by default it comes from GRAPHRAG_DOC_LIMIT.
    """
    if limit is None:
        limit = doc_limit_from_env()
    logger.info("Document limit: %s", limit if limit is not None else "none (all documents)")
    docs = load_documents(path, limit=limit)
    chunks = chunk_documents(docs)
    logger.info("Loaded %d documents into %d chunks", len(docs), len(chunks))

    # Neo4j first: bad credentials or a missing APOC fail before any Bedrock call.
    ensure_schema()
    skip = stored_chunk_ids()
    pending = [c for c in chunks if c.metadata.get("chunk_id") not in skip]
    logger.info(
        "%d chunks already stored, %d to extract", len(chunks) - len(pending), len(pending)
    )
    if not pending:
        logger.info("All chunks are already in Neo4j; nothing to do")
        return

    graph_docs = build_graph(extract_graph(pending, skip_chunk_ids=skip))
    save_graph(graph_docs)
    logger.info("Stored %d graph documents in Neo4j", len(graph_docs))


if __name__ == "__main__":
    from dotenv import load_dotenv

    logging.basicConfig(level=logging.INFO)
    load_dotenv()
    if len(sys.argv) != 2:
        sys.exit("usage: python -m my_agent.utils.graphrag.pipeline <path>")
    ingest(sys.argv[1])
