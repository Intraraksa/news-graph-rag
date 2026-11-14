"""Step 6: store the knowledge graph in Neo4j (primary database).

Connection settings come from NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD /
NEO4J_DATABASE in .env. Never print their values.

Every function takes an optional `graph=` so tests can pass a fake; by default
it uses the cached client from `get_neo4j_graph()`.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import TYPE_CHECKING

from langchain_neo4j import Neo4jGraph

from my_agent.utils.graphrag.schema import (
    BASE_ENTITY_LABEL,
    DOCUMENT_FULLTEXT_INDEX,
    ENTITY_FULLTEXT_INDEX,
)

if TYPE_CHECKING:
    from langchain_neo4j.graphs.graph_document import GraphDocument

logger = logging.getLogger(__name__)

REQUIRED_ENV_KEYS = ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD")
DEFAULT_DATABASE = "neo4j"
QUERY_TIMEOUT_SECONDS = 60.0

# All idempotent (IF NOT EXISTS), so ensure_schema() is safe to run on every ingest.
SCHEMA_STATEMENTS = (
    f"CREATE CONSTRAINT entity_id_unique IF NOT EXISTS "
    f"FOR (e:`{BASE_ENTITY_LABEL}`) REQUIRE e.id IS UNIQUE",
    # add_graph_documents MERGEs one Document per chunk on id; without this it scans.
    "CREATE CONSTRAINT document_id_unique IF NOT EXISTS "
    "FOR (d:Document) REQUIRE d.id IS UNIQUE",
    # `name` is the display spelling from Step 5; `id` is the casefolded key.
    f"CREATE FULLTEXT INDEX {ENTITY_FULLTEXT_INDEX} IF NOT EXISTS "
    f"FOR (e:`{BASE_ENTITY_LABEL}`) ON EACH [e.id, e.name]",
    # Keyword fallback for the retriever; existing chunks are indexed on creation.
    f"CREATE FULLTEXT INDEX {DOCUMENT_FULLTEXT_INDEX} IF NOT EXISTS "
    "FOR (d:Document) ON EACH [d.text, d.title]",
)

STORED_CHUNK_IDS_QUERY = (
    "MATCH (d:Document) WHERE d.chunk_id IS NOT NULL RETURN d.chunk_id AS chunk_id"
)


@lru_cache(maxsize=1)
def get_neo4j_graph() -> Neo4jGraph:
    """Return a cached Neo4jGraph client built from env vars (lazy, no import-time connect).

    Raises ValueError naming any missing key (never its value). Neo4jGraph itself
    raises ValueError if the URL, credentials or APOC are wrong.
    """
    missing = [key for key in REQUIRED_ENV_KEYS if not os.environ.get(key, "").strip()]
    if missing:
        raise ValueError(f"Missing Neo4j settings in .env: {', '.join(missing)}")
    graph = Neo4jGraph(
        url=os.environ["NEO4J_URI"].strip(),
        username=os.environ["NEO4J_USERNAME"].strip(),
        password=os.environ["NEO4J_PASSWORD"],
        database=os.environ.get("NEO4J_DATABASE", "").strip() or DEFAULT_DATABASE,
        timeout=QUERY_TIMEOUT_SECONDS,
    )
    logger.info("Connected to Neo4j database")
    return graph


def ensure_schema(graph: Neo4jGraph | None = None) -> None:
    """Create constraints and indexes once (IF NOT EXISTS): unique __Entity__.id,
    unique Document.id and the full-text indexes schema.ENTITY_FULLTEXT_INDEX
    and schema.DOCUMENT_FULLTEXT_INDEX."""
    graph = get_neo4j_graph() if graph is None else graph
    for statement in SCHEMA_STATEMENTS:
        graph.query(statement)
    # Lets add_graph_documents see the constraint instead of re-creating it.
    graph.refresh_schema()
    logger.info("Neo4j schema ensured (%d statements)", len(SCHEMA_STATEMENTS))


def stored_chunk_ids(graph: Neo4jGraph | None = None) -> frozenset[str]:
    """Chunk ids that already have a Document node, so a re-run can skip them."""
    graph = get_neo4j_graph() if graph is None else graph
    ids = frozenset(row["chunk_id"] for row in graph.query(STORED_CHUNK_IDS_QUERY))
    logger.info("Neo4j already holds %d chunks", len(ids))
    return ids


def save_graph(graph_docs: list[GraphDocument], graph: Neo4jGraph | None = None) -> None:
    """Idempotently write graph docs with baseEntityLabel=True, include_source=True,
    then refresh the schema. An empty list writes nothing."""
    if not graph_docs:
        logger.warning("No graph documents to save; Neo4j left unchanged")
        return
    graph = get_neo4j_graph() if graph is None else graph
    graph.add_graph_documents(graph_docs, baseEntityLabel=True, include_source=True)
    graph.refresh_schema()
    logger.info(
        "Saved %d chunks to Neo4j (%d entity mentions, %d relationships)",
        len(graph_docs),
        sum(len(doc.nodes) for doc in graph_docs),
        sum(len(doc.relationships) for doc in graph_docs),
    )
