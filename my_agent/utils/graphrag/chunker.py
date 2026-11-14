"""Step 2: split documents into chunks for extraction."""

from __future__ import annotations

import logging

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
# Extraction output for a chunk must fit Nova Micro's small output budget.
MAX_CHUNK_SIZE = 1500


def chunk_documents(
    docs: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents with RecursiveCharacterTextSplitter.

    Each chunk keeps its parent's metadata and gets:
      - `chunk_id`: stable "<doc_id>:<index>" (falls back to `source`, then to
        the document's position in `docs`), index restarting at 0 per document
      - `chunk_index`: that per-document index
      - `start_index`: character offset of the chunk in the parent text

    Raises ValueError if `chunk_size` exceeds MAX_CHUNK_SIZE, if
    `chunk_overlap >= chunk_size`, or if no chunks are produced.
    """
    if chunk_size > MAX_CHUNK_SIZE:
        raise ValueError(
            f"chunk_size={chunk_size} exceeds MAX_CHUNK_SIZE={MAX_CHUNK_SIZE}; "
            "extraction output may not fit the model's output limit"
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )

    chunks: list[Document] = []
    for position, doc in enumerate(docs):
        base_id = doc.metadata.get("doc_id") or doc.metadata.get("source") or str(position)
        pieces = [p for p in splitter.split_documents([doc]) if p.page_content.strip()]
        for index, piece in enumerate(pieces):
            piece.metadata["chunk_id"] = f"{base_id}:{index}"
            piece.metadata["chunk_index"] = index
            chunks.append(piece)

    if not chunks:
        raise ValueError(f"No chunks produced from {len(docs)} documents")

    logger.info(
        "Split %d documents into %d chunks (chunk_size=%d, overlap=%d)",
        len(docs),
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks
