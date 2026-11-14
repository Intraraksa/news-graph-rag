"""Step 5: clean extracted graph documents into a consistent knowledge graph.

Pure functions (no LLM, no DB), so they are easy to unit-test.

Shaped by how Step 6 writes (langchain_neo4j `add_graph_documents`):
- entities are MERGEd on `__Entity__ {id}` alone, so each id gets exactly one type;
- with include_source=True every GraphDocument becomes a `Document` node linked to
  its entities via MENTIONS, so one GraphDocument per chunk is kept and
  deduplication happens across them through shared canonical nodes;
- relationship properties are only set on create, so a relationship is kept once,
  in the first chunk that mentions it, carrying that chunk's `chunk_id`.
"""

from __future__ import annotations

import logging
from collections import Counter

from langchain_core.documents import Document
from langchain_neo4j.graphs.graph_document import GraphDocument, Node, Relationship

logger = logging.getLogger(__name__)

# Property whose longest value wins on merge; others keep the first non-empty value.
LONGEST_WINS_PROPERTIES = frozenset({"description"})
NAME_PROPERTY = "name"


def normalize_id(raw_id: str) -> str:
    """Canonical node id: trimmed, whitespace collapsed, case-folded."""
    return " ".join(raw_id.split()).casefold()


def normalize_rel_type(raw_type: str) -> str:
    """Relationship type in UPPER_SNAKE_CASE, matching what Neo4j will store."""
    return "_".join(raw_type.split()).upper()


def _is_empty(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


class _EntityStats:
    """Everything seen for one normalized id across all chunks."""

    def __init__(self) -> None:
        self.types: Counter[str] = Counter()
        self.surface_forms: Counter[str] = Counter()
        self.properties: dict = {}

    def add(self, node: Node) -> None:
        self.types[node.type.strip()] += 1
        self.surface_forms[" ".join(str(node.id).split())] += 1
        for key, value in node.properties.items():
            if _is_empty(value):
                continue
            current = self.properties.get(key)
            if current is None:
                self.properties[key] = value
            elif key in LONGEST_WINS_PROPERTIES and len(str(value)) > len(str(current)):
                self.properties[key] = value

    def to_node(self, key: str) -> Node:
        # Counter.most_common keeps insertion order on ties, so ties go to first seen.
        node_type = self.types.most_common(1)[0][0]
        name = self.surface_forms.most_common(1)[0][0]
        return Node(id=key, type=node_type, properties={**self.properties, NAME_PROPERTY: name})


def _node_key(node: Node) -> str | None:
    """Normalized id for a usable node, or None for an empty id or type."""
    key = normalize_id(str(node.id))
    if not key or not node.type or not node.type.strip():
        return None
    return key


def _with_stable_id(source: Document | None) -> Document | None:
    """Copy the chunk so its Neo4j Document node is keyed by chunk_id."""
    if source is None:
        return None
    metadata = dict(source.metadata)
    if metadata.get("chunk_id"):
        metadata["id"] = metadata["chunk_id"]
    return Document(page_content=source.page_content, metadata=metadata)


def build_graph(graph_docs: list[GraphDocument]) -> list[GraphDocument]:
    """Normalize, merge and deduplicate extracted graph documents.

    Returns new GraphDocuments (inputs are not mutated), one per chunk that
    still has entities:
    - node ids are normalized with `normalize_id`; the most common original
      spelling is kept in the `name` property;
    - nodes with the same id across chunks share one canonical Node with a single
      type (majority vote, ties to the first seen) and merged properties
      (first non-empty value, longest `description`);
    - nodes with an empty id or type are dropped;
    - relationships are dropped if an endpoint is not a node of the same chunk
      or both endpoints are the same entity, and are deduplicated globally by
      (source, type, target), kept in the first chunk with a `chunk_id` property;
    - each source Document gets `metadata["id"] = chunk_id`.
    """
    # Pass 1: canonical entities across all chunks.
    stats: dict[str, _EntityStats] = {}
    raw_nodes = 0
    for doc in graph_docs:
        for node in doc.nodes:
            raw_nodes += 1
            key = _node_key(node)
            if key is not None:
                stats.setdefault(key, _EntityStats()).add(node)

    canonical: dict[str, Node] = {}
    conflicts = 0
    for key, entity in stats.items():
        canonical[key] = entity.to_node(key)
        if len(entity.types) > 1:
            conflicts += 1
            logger.debug(
                "Type conflict for %r: %s -> %s",
                key,
                dict(entity.types),
                canonical[key].type,
            )

    # Pass 2: one cleaned GraphDocument per chunk.
    results: list[GraphDocument] = []
    seen_rels: set[tuple[str, str, str]] = set()
    raw_rels = kept_rels = missing = self_loops = duplicates = 0
    for doc in graph_docs:
        doc_keys: dict[str, None] = {}  # ordered set
        for node in doc.nodes:
            key = _node_key(node)
            if key is not None:
                doc_keys.setdefault(key)
        if not doc_keys:
            raw_rels += len(doc.relationships)
            missing += len(doc.relationships)
            continue

        chunk_id = doc.source.metadata.get("chunk_id") if doc.source else None
        relationships: list[Relationship] = []
        for rel in doc.relationships:
            raw_rels += 1
            source_key = normalize_id(str(rel.source.id))
            target_key = normalize_id(str(rel.target.id))
            rel_type = normalize_rel_type(rel.type)
            if source_key not in doc_keys or target_key not in doc_keys or not rel_type:
                missing += 1
                continue
            if source_key == target_key:
                self_loops += 1
                continue
            rel_key = (source_key, rel_type, target_key)
            if rel_key in seen_rels:
                duplicates += 1
                continue
            seen_rels.add(rel_key)
            properties = dict(rel.properties)
            if chunk_id:
                properties["chunk_id"] = chunk_id
            relationships.append(
                Relationship(
                    source=canonical[source_key],
                    target=canonical[target_key],
                    type=rel_type,
                    properties=properties,
                )
            )
            kept_rels += 1

        results.append(
            GraphDocument(
                nodes=[canonical[key] for key in doc_keys],
                relationships=relationships,
                source=_with_stable_id(doc.source),
            )
        )

    logger.info(
        "Built graph: %d/%d docs kept; %d entities from %d raw nodes (%d type conflicts); "
        "%d/%d relationships kept (%d missing endpoint, %d self-loop, %d duplicate)",
        len(results),
        len(graph_docs),
        len(canonical),
        raw_nodes,
        conflicts,
        kept_rels,
        raw_rels,
        missing,
        self_loops,
        duplicates,
    )
    return results
