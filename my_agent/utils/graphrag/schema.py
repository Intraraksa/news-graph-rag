"""Graph schema shared by extraction (step 4) and querying.

Extraction runs in strict mode, so entities and relationships outside these
labels are dropped. Labels fit the news corpus in data/ (sports, technology,
entertainment, business, science, health).
"""

# Entity labels the LLM may create. "Work" covers films, games, shows, books, albums.
ALLOWED_NODES: list[str] = [
    "Person",
    "Organization",
    "Team",
    "Location",
    "Product",
    "Event",
    "Work",
]

# Relationship types the LLM may create.
ALLOWED_RELATIONSHIPS: list[str] = [
    "WORKS_FOR",
    "PLAYS_FOR",
    "MEMBER_OF",
    "FOUNDED",
    "ACQUIRED",
    "LOCATED_IN",
    "PARTICIPATED_IN",
    "COMPETED_AGAINST",
    "CREATED",
    "RELEASED",
    "PART_OF",
    "RELATED_TO",
]

# Extra properties to extract on nodes / relationships (empty = none).
# Properties need native tool calling; JSON mode (GRAPHRAG_IGNORE_TOOL_USAGE) ignores them.
NODE_PROPERTIES: list[str] = ["description"]
RELATIONSHIP_PROPERTIES: list[str] = []

# Label added to every entity by add_graph_documents(baseEntityLabel=True).
BASE_ENTITY_LABEL = "__Entity__"

# Full-text index over entity ids, used by the retriever for name lookups.
ENTITY_FULLTEXT_INDEX = "entity_id_fulltext"

# Full-text index over chunk text and article title (Document nodes), the
# retriever's keyword fallback when the entity graph has little to offer.
DOCUMENT_FULLTEXT_INDEX = "document_text_fulltext"
