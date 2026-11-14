"""Step 4: extract entities and relationships from chunks with the LLM.

Uses LLMGraphTransformer from langchain-neo4j (maintained; langchain-experimental
is not). All use of the transformer stays in this module, so it can be swapped
for `llm.with_structured_output(...)` without touching the rest of the pipeline.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Collection
from functools import lru_cache
from typing import Protocol

from langchain_core.documents import Document
from langchain_neo4j.graph_transformers.llm import LLMGraphTransformer
from langchain_neo4j.graphs.graph_document import GraphDocument

from my_agent.utils.graphrag.llm import get_extraction_llm
from my_agent.utils.graphrag.schema import (
    ALLOWED_NODES,
    ALLOWED_RELATIONSHIPS,
    NODE_PROPERTIES,
    RELATIONSHIP_PROPERTIES,
)

logger = logging.getLogger(__name__)

PROGRESS_EVERY = 25
EXTRACTION_INSTRUCTIONS = (
    "The text is a news article. Use each entity's full canonical name "
    "(for example 'Lionel Messi', not 'Messi' or 'he'). Never use pronouns as ids."
)
_TRUTHY = {"1", "true", "yes", "on"}


class GraphTransformer(Protocol):
    """What extract_graph needs from a transformer (LLMGraphTransformer or a fake)."""

    def process_response(self, document: Document) -> GraphDocument: ...


@lru_cache(maxsize=1)
def get_graph_transformer() -> LLMGraphTransformer:
    """Build the schema-constrained transformer once (lazy, no import-time LLM).

    GRAPHRAG_IGNORE_TOOL_USAGE=true switches from native tool calling to the
    JSON-prompt fallback. That mode cannot extract properties, so they are off.
    """
    ignore_tools = os.environ.get("GRAPHRAG_IGNORE_TOOL_USAGE", "").strip().lower() in _TRUTHY
    node_properties: list[str] | bool = NODE_PROPERTIES or False
    relationship_properties: list[str] | bool = RELATIONSHIP_PROPERTIES or False
    if ignore_tools and (node_properties or relationship_properties):
        logger.warning("JSON extraction mode does not support properties; ignoring them")
        node_properties = relationship_properties = False

    transformer = LLMGraphTransformer(
        llm=get_extraction_llm(),
        allowed_nodes=ALLOWED_NODES,
        allowed_relationships=ALLOWED_RELATIONSHIPS,
        node_properties=node_properties,
        relationship_properties=relationship_properties,
        strict_mode=True,
        ignore_tool_usage=ignore_tools,
        additional_instructions=EXTRACTION_INSTRUCTIONS,
    )
    logger.info(
        "Graph transformer mode: %s",
        "tool calling" if transformer._function_call else "JSON prompt",
    )
    return transformer


def extract_graph(
    chunks: list[Document],
    *,
    transformer: GraphTransformer | None = None,
    skip_chunk_ids: Collection[str] = frozenset(),
) -> list[GraphDocument]:
    """Turn chunks into GraphDocuments (nodes + relationships + source chunk).

    - Chunks whose `chunk_id` is in `skip_chunk_ids` are not sent to the LLM,
      so a resumed run does not pay for chunks already stored.
    - A chunk whose extraction raises is logged and skipped; results with no
      nodes are dropped.
    - Raises RuntimeError if there was at least one chunk to extract and every
      one failed (usually credentials, region or model access).
    """
    todo = [c for c in chunks if c.metadata.get("chunk_id") not in skip_chunk_ids]
    skipped = len(chunks) - len(todo)
    if not todo:
        logger.info("No chunks to extract (%d skipped as already stored)", skipped)
        return []

    if transformer is None:
        transformer = get_graph_transformer()
    logger.info("Extracting graph from %d chunks (%d skipped)", len(todo), skipped)

    results: list[GraphDocument] = []
    failed = empty = 0
    for position, chunk in enumerate(todo, start=1):
        chunk_id = chunk.metadata.get("chunk_id", f"#{position}")
        try:
            graph_doc = transformer.process_response(chunk)
        except Exception as exc:  # one bad chunk must not abort the run
            failed += 1
            logger.warning("Extraction failed for chunk %s: %s: %s", chunk_id, type(exc).__name__, exc)
        else:
            if graph_doc.nodes:
                results.append(graph_doc)
            else:
                empty += 1
        if position % PROGRESS_EVERY == 0:
            logger.info("Extracted %d/%d chunks (%d failed)", position, len(todo), failed)

    logger.info(
        "Extraction done: %d chunks, %d with entities, %d empty, %d failed, %d skipped; "
        "%d nodes, %d relationships",
        len(todo),
        len(results),
        empty,
        failed,
        skipped,
        sum(len(g.nodes) for g in results),
        sum(len(g.relationships) for g in results),
    )
    if failed == len(todo):
        raise RuntimeError(
            f"Extraction failed for all {failed} chunks; check AWS credentials, "
            "region and Bedrock model access"
        )
    return results
