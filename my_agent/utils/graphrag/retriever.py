"""Query side: fetch a few concise graph facts and passages for the live phone agent.

Flow for one search phrase (written by the agent model, so no extra LLM call):
1. `to_fulltext_query` makes it safe for Lucene.
2. `find_entities` matches entities in the ENTITY_FULLTEXT_INDEX.
3. `entity_facts` turns their 1-hop relationships into short sentences.
4. `find_passages` takes the chunks that mention those entities, then tops up
   from the DOCUMENT_FULLTEXT_INDEX keyword search.
5. `retrieve_context` formats everything into one capped text block.

All Cypher is fixed; user text only ever travels in query parameters.
Every function takes an optional `graph=` so tests can pass a fake.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from langchain_neo4j.vectorstores.neo4j_vector import remove_lucene_chars

from my_agent.utils.graphrag.schema import (
    BASE_ENTITY_LABEL,
    DOCUMENT_FULLTEXT_INDEX,
    ENTITY_FULLTEXT_INDEX,
)
from my_agent.utils.graphrag.store import get_neo4j_graph

if TYPE_CHECKING:
    from langchain_neo4j import Neo4jGraph

logger = logging.getLogger(__name__)

MAX_ENTITIES = 5
MAX_FACTS = 10
MAX_PASSAGES = 3
MAX_PASSAGE_CHARS = 600
MAX_CONTEXT_CHARS = 2500

NO_MATCH_MESSAGE = "No matching information found in the knowledge base."
ELLIPSIS = "..."

ENTITY_SEARCH_QUERY = (
    "CALL db.index.fulltext.queryNodes($index, $query) YIELD node, score "
    "RETURN node.id AS id, "
    "coalesce(node.name, node.id) AS name, "
    "[label IN labels(node) WHERE label <> $base_label][0] AS type, "
    "node.description AS description, "
    "score "
    "ORDER BY score DESC "
    "LIMIT $limit"
)

ENTITY_FACTS_QUERY = (
    f"MATCH (e:`{BASE_ENTITY_LABEL}`)-[r]-(:`{BASE_ENTITY_LABEL}`) "
    "WHERE e.id IN $ids "
    "WITH DISTINCT r "
    "RETURN coalesce(startNode(r).name, startNode(r).id) AS source, "
    "type(r) AS type, "
    "coalesce(endNode(r).name, endNode(r).id) AS target "
    "LIMIT $limit"
)

# Chunks ranked by the summed full-text score of the matched entities they mention,
# so a chunk naming several relevant entities beats one naming a single common one.
ENTITY_PASSAGES_QUERY = (
    "UNWIND $entities AS entity "
    f"MATCH (d:Document)-[:MENTIONS]->(:`{BASE_ENTITY_LABEL}` {{id: entity.id}}) "
    "WITH d, sum(entity.score) AS relevance "
    "ORDER BY relevance DESC "
    "LIMIT $limit "
    "RETURN d.id AS id, d.title AS title, d.published AS published, d.text AS text"
)

DOCUMENT_SEARCH_QUERY = (
    "CALL db.index.fulltext.queryNodes($index, $query) YIELD node, score "
    "RETURN node.id AS id, node.title AS title, node.published AS published, "
    "node.text AS text "
    "ORDER BY score DESC "
    "LIMIT $limit"
)


def to_fulltext_query(text: str) -> str:
    """Make free text safe for a Lucene full-text query.

    Special characters are removed, and the text is lowercased so words like
    AND / OR / NOT are searched for instead of acting as operators.
    Returns "" when nothing searchable is left.
    """
    return " ".join(remove_lucene_chars(text or "").lower().split())


def find_entities(
    query: str, graph: Neo4jGraph, *, limit: int = MAX_ENTITIES
) -> list[dict]:
    """Best-matching entities for an already sanitized full-text query."""
    return graph.query(
        ENTITY_SEARCH_QUERY,
        params={
            "index": ENTITY_FULLTEXT_INDEX,
            "query": query,
            "base_label": BASE_ENTITY_LABEL,
            "limit": limit,
        },
    )


def _humanize_rel_type(rel_type: str) -> str:
    return rel_type.replace("_", " ").lower()


def entity_facts(
    entity_ids: list[str], graph: Neo4jGraph, *, limit: int = MAX_FACTS
) -> list[str]:
    """1-hop relationships of the given entities as short sentences,
    such as "Sam Altman works for OpenAI"."""
    if not entity_ids:
        return []
    rows = graph.query(ENTITY_FACTS_QUERY, params={"ids": entity_ids, "limit": limit})
    return [
        f"{row['source']} {_humanize_rel_type(row['type'])} {row['target']}" for row in rows
    ]


def find_passages(
    entities: list[dict],
    query: str,
    graph: Neo4jGraph,
    *,
    limit: int = MAX_PASSAGES,
) -> list[dict]:
    """Chunks that mention the matched entities, topped up by keyword search.

    Entity-linked chunks come first. The document full-text search fills the
    remaining slots, skipping chunks already chosen. If that index is missing
    (ensure_schema not run since it was added), the fallback is skipped.
    """
    passages: list[dict] = []
    if entities:
        passages.extend(
            graph.query(
                ENTITY_PASSAGES_QUERY,
                params={
                    "entities": [{"id": e["id"], "score": e["score"]} for e in entities],
                    "limit": limit,
                },
            )
        )
    if len(passages) < limit:
        try:
            keyword_rows = graph.query(
                DOCUMENT_SEARCH_QUERY,
                params={"index": DOCUMENT_FULLTEXT_INDEX, "query": query, "limit": limit},
            )
        except Exception as error:  # the fallback is optional; entity results still count
            logger.warning(
                "Document full-text search failed (%s); run ensure_schema() to create %s",
                type(error).__name__,
                DOCUMENT_FULLTEXT_INDEX,
            )
            keyword_rows = []
        seen = {p["id"] for p in passages}
        for row in keyword_rows:
            if len(passages) >= limit:
                break
            if row["id"] not in seen:
                seen.add(row["id"])
                passages.append(row)
    return passages[:limit]


def _shorten(text: str, max_chars: int) -> str:
    """Collapse whitespace and cut at a word boundary, marking the cut."""
    text = " ".join((text or "").split())
    if len(text) <= max_chars:
        return text
    cut = text[: max_chars - len(ELLIPSIS)]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut + ELLIPSIS


def _format_entity(entity: dict) -> str:
    line = entity["name"]
    if entity.get("type"):
        line += f" ({entity['type']})"
    if entity.get("description"):
        line += f": {entity['description']}"
    return f"- {line}"


def _format_passage(passage: dict) -> str:
    label = passage.get("title") or passage["id"]
    if passage.get("published"):
        label += f", {passage['published']}"
    return f"- [{label}] {_shorten(passage.get('text') or '', MAX_PASSAGE_CHARS)}"


def retrieve_context(question: str, graph: Neo4jGraph | None = None) -> str:
    """Search the knowledge graph and return a short, capped context block.

    Sections: Entities, Facts and Sources (only those that have content).
    Returns NO_MATCH_MESSAGE when nothing matches; an empty or symbol-only
    question returns it without touching the database.
    """
    query = to_fulltext_query(question)
    if not query:
        return NO_MATCH_MESSAGE
    graph = get_neo4j_graph() if graph is None else graph

    entities = find_entities(query, graph)
    facts = entity_facts([e["id"] for e in entities], graph)
    passages = find_passages(entities, query, graph)
    logger.info(
        "Retrieved %d entities, %d facts, %d passages",
        len(entities),
        len(facts),
        len(passages),
    )

    sections = []
    if entities:
        sections.append("Entities:\n" + "\n".join(_format_entity(e) for e in entities))
    if facts:
        sections.append("Facts:\n" + "\n".join(f"- {fact}" for fact in facts))
    if passages:
        sections.append("Sources:\n" + "\n".join(_format_passage(p) for p in passages))
    if not sections:
        return NO_MATCH_MESSAGE

    context = "\n\n".join(sections)
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[: MAX_CONTEXT_CHARS - len(ELLIPSIS)] + ELLIPSIS
    return context
