"""Step 1: load source documents.

Stdlib-only on purpose: langchain-community (TextLoader / DirectoryLoader) is
sunset upstream, and the corpus is plain text.

Files in data/ are news articles with a header block, e.g.

    Title: Some headline
    Source: The Guardian
    Author: Jane Doe
    Published: 2023-10-26T21:00:42+00:00
    Category: sports
    URL: https://...

    Body text...

The header becomes Document metadata. Files without a header load whole.
"""

from __future__ import annotations

import html
import logging
from pathlib import Path

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = (".txt", ".md")

# Header key in the file -> metadata key. "source" is reserved for the file path.
_HEADER_KEYS = {
    "title": "title",
    "source": "source_name",
    "author": "author",
    "published": "published",
    "category": "category",
    "url": "url",
}


def _parse_article(text: str) -> tuple[dict[str, str], str]:
    """Split a leading `Key: value` header from the body.

    Returns (metadata, body). Empty header values are omitted, and HTML
    entities are unescaped in both values and body.
    """
    lines = text.splitlines()
    metadata: dict[str, str] = {}
    i = 0
    while i < len(lines):
        key, sep, value = lines[i].partition(":")
        meta_key = _HEADER_KEYS.get(key.strip().lower()) if sep else None
        if meta_key is None:
            break
        value = html.unescape(value.strip())
        if value:
            metadata[meta_key] = value
        i += 1

    body = html.unescape("\n".join(lines[i:]).strip())
    return metadata, body


def _collect_files(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"No such file or directory: {root}")
    if root.is_file():
        if root.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(
                f"Unsupported file type {root.suffix!r}; expected one of {SUPPORTED_SUFFIXES}"
            )
        return [root]
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )


def load_documents(path: str | Path, *, limit: int | None = None) -> list[Document]:
    """Load documents from a file or directory (recursive, sorted).

    Each Document has metadata `source` (file path), `doc_id` (file stem) and
    any parsed header fields. `limit` caps how many files are loaded, which is
    handy for trying later steps on a few articles first.

    Raises FileNotFoundError for a missing path, ValueError for an unsupported
    single file or when nothing could be loaded.
    """
    root = Path(path)
    files = _collect_files(root)
    if limit is not None:
        files = files[:limit]

    docs: list[Document] = []
    for file in files:
        try:
            text = file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Skipping unreadable file %s: %s", file, exc)
            continue

        metadata, body = _parse_article(text)
        if not body:
            logger.warning("Skipping file with empty body: %s", file)
            continue

        title = metadata.get("title")
        content = f"{title}\n\n{body}" if title else body
        metadata.update(source=str(file), doc_id=file.stem)
        docs.append(Document(page_content=content, metadata=metadata))

    if not docs:
        raise ValueError(f"No documents loaded from {root}")

    logger.info("Loaded %d documents from %s", len(docs), root)
    return docs
