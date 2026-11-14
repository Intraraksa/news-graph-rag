# CLAUDE.md — `my_agent/utils/graphrag/`

Guidance for building the GraphRAG pipeline in this package. Read the root `CLAUDE.md` first; this file only covers GraphRAG.

Goal: turn source documents into a knowledge graph stored in Neo4j, so the phone agent can answer multi-hop questions by querying entities and relationships, not only by similarity search.

## Pipeline overview

```
1 Load  →  2 Chunk  →  3 LLM  →  4 Extract entities/relations  →  5 Build graph  →  6 Store in Neo4j
```

Each step is its own module with one public function, so it can be tested alone and called from a LangGraph node. Suggested layout (create files as each step is implemented):

```
graphrag/
  schema.py        # allowed node/relationship labels, index names
  loader.py        # step 1  load_documents(path) -> list[Document]
  chunker.py       # step 2  chunk_documents(docs) -> list[Document]
  llm.py           # step 3  get_extraction_llm() -> BaseChatModel
  extractor.py     # step 4  extract_graph(chunks) -> list[GraphDocument]
  graph_builder.py # step 5  build_graph(graph_docs) -> GraphDocument list (deduped, normalized)
  store.py         # step 6  get_neo4j_graph(), save_graph(graph_docs)
  pipeline.py      # ingest(path) runs steps 1-6
  retriever.py     # query side, used by the agent (see "Query side")
```

Ingestion is an offline/batch job (script or CLI), not part of the live phone call path. The live path only runs the query side.

This is an experiment, so ingestion runs on a small slice by default: `GRAPHRAG_DOC_LIMIT` in `.env` (for example `10`) makes `pipeline.ingest` load only the first N articles in sorted order. Ten articles come to about 135 chunks, a few minutes of extraction. Leave it empty to ingest the full corpus (609 articles, about 8.2k chunks, roughly 2.3 h at 60 RPM). A value that is not a positive integer raises `ValueError`. `ingest(path, limit=N)` overrides the env value.

## Step 1 — Document loader

Implemented in `loader.py` as `load_documents(path, *, limit=None) -> list[Document]`.

- Stdlib only (`pathlib`, `html`). `langchain-community` (`TextLoader`, `DirectoryLoader`) is sunset upstream, so do not add it for plain text. PDFs or other formats would need a maintained loader; add it inside `loader.py`.
- Loads `.txt` / `.md` from a file or a directory (recursive, sorted, so runs are deterministic).
- `data/` holds news articles whose leading `Title/Source/Author/Published/Category/URL` header becomes metadata (`title`, `source_name`, `author`, `published`, `category`, `url`). Empty values are dropped and HTML entities are unescaped. `page_content` is `"<title>\n\n<body>"`. Files without a header load whole.
- Every Document also has `source` (file path) and `doc_id` (file stem). Step 2 builds `chunk_id` from `doc_id`.
- Use `limit=` to try later steps on a few articles before spending Bedrock budget on the full corpus. The pipeline passes `GRAPHRAG_DOC_LIMIT` here.
- Unreadable or empty files are logged and skipped. Loading nothing raises `ValueError`, because a silent empty list would produce an empty graph.

## Step 2 — Text chunking

Implemented in `chunker.py` as `chunk_documents(docs, chunk_size=1000, chunk_overlap=100) -> list[Document]`.

- Uses `RecursiveCharacterTextSplitter` (`langchain-text-splitters`, pinned in `requirements.txt`) with `add_start_index=True`.
- Defaults are `chunk_size=1000`, `chunk_overlap=100`. Entity extraction works better on slightly larger chunks than plain RAG does, because relationships often span sentences. Tune on real data.
- `MAX_CHUNK_SIZE = 1500`: a larger `chunk_size` raises `ValueError`, because Nova Micro's output budget is small and extraction output must fit in it.
- Every chunk keeps the loader's metadata and adds `chunk_id` (`"<doc_id>:<index>"`, falling back to `source`, then to the position in the input list), `chunk_index` (per-document, starting at 0) and `start_index` (character offset in the parent). IDs are stable across runs, so later steps can skip chunks already stored.
- Whitespace-only chunks are dropped. Producing no chunks raises `ValueError`. The doc and chunk counts are logged so you can estimate Bedrock cost before step 3.

## Step 3 — LLM processing

Implemented in `llm.py` as `get_extraction_llm() -> ChatBedrockConverse` (cached with `lru_cache`, built on first call, not at import).

- Uses Bedrock through `langchain_aws.ChatBedrockConverse`. Do not add OpenAI, Anthropic or Gemini clients. (Gemini was tried and dropped because the Google project had no credit.)
- Model: `GRAPHRAG_MODEL_ID`, else `BEDROCK_MODEL_ID`, else Nova Micro (`us.amazon.nova-micro-v1:0`). Nova Micro is weak at structured extraction. If results are poor on sample chunks, set `GRAPHRAG_MODEL_ID=us.amazon.nova-2-lite-v1:0` for ingestion only; the live chat model in `nodes.py` is unaffected.
- It is a separate instance from the chat model, with `temperature=0` (extraction must be deterministic), `max_tokens=2048` and no phone-style system prompt.
- Resilience: botocore `Config(retries={"max_attempts": 6, "mode": "adaptive"}, read_timeout=120, connect_timeout=10)` backs off on `ThrottlingException`. An `InMemoryRateLimiter` caps requests at `GRAPHRAG_RPM` per minute (default 60; zero or negative raises `ValueError`). Because the limiter lives on the model, step 4 needs no sleeps of its own.
- Credentials come from the `AWS_*` variables in `.env` via boto3; none are logged.
- This is a trial AWS account. Estimate the number of chunks before a run and log the count (the full corpus is about 8.2k chunks). Process in batches and avoid re-extracting chunks that are already stored.

## Step 4 — LLM graph transforming (entities and relationships)

Implemented in `extractor.py` as `extract_graph(chunks, *, transformer=None, skip_chunk_ids=frozenset()) -> list[GraphDocument]`, with the transformer built by `get_graph_transformer()` (cached, lazy).

- Uses `LLMGraphTransformer` from `langchain_neo4j.graph_transformers.llm` (the subpackage `__init__` is empty; pinned `langchain-neo4j` in `requirements.txt`). Do not add `langchain-experimental` (unmaintained) or `langchain-community` (sunset). `GraphDocument`/`Node`/`Relationship` come from `langchain_neo4j.graphs.graph_document`. Keep all transformer use inside `extractor.py`; if it ever breaks, replace it there with `llm.with_structured_output(<pydantic schema>)`, since the rest of the pipeline only depends on the `GraphDocument` shape.
- Schema lives in `schema.py` and is tuned to the news corpus: nodes `Person, Organization, Team, Location, Product, Event, Work`, plus 12 relationship types. `strict_mode=True` drops anything outside it. `additional_instructions` asks for full canonical names and no pronouns.
- Mode: native tool calling by default (needed for the `description` node property). `GRAPHRAG_IGNORE_TOOL_USAGE=true` switches to the JSON-prompt fallback (`json-repair`), which cannot extract properties, so they are turned off with a warning. The active mode is logged.
- Upstream `convert_to_graph_documents` aborts on the first error, so `extract_graph` calls `process_response` per chunk: a failing chunk is logged (chunk id and exception type, not its text) and skipped, results with no nodes are dropped, and progress is logged every 25 chunks. If every chunk fails it raises `RuntimeError` (usually credentials, region or model access), not an empty list.
- `skip_chunk_ids` lets a resumed run avoid paying for chunks already stored (Step 6 can supply them from Neo4j).
- The transformer title-cases node ids and upper-snake-cases relationship types; Step 5 normalizes ids again.
- Pacing comes from the model's rate limiter (Step 3); no sleeps here. Try a few chunks first (`load_documents("data", limit=1)`) before the full ~8.2k chunks.
- Live check (2026-11-12, same 3 chunks): Nova Micro in tool mode gave 15 nodes but 1 relationship. JSON mode gave 3 relationships with noisier nodes ("journalist" as Work, duplicate "MOSSAD"). Nova 2 Lite in tool mode gave 14 clean nodes and 9 relationships, mostly `RELATED_TO`. No model filled the `description` property. Use `GRAPHRAG_MODEL_ID=us.amazon.nova-2-lite-v1:0` with tool mode for ingestion.

## Step 5 — Build the knowledge graph

Implemented in `graph_builder.py` as `build_graph(graph_docs) -> list[GraphDocument]`. It is a pure function (no LLM, no DB) that does not mutate its input. Tests are in `tests/test_graphrag_graph_builder.py`.

The design follows how `add_graph_documents` (langchain-neo4j 0.11.0) writes. Entities are `MERGE`d on `__Entity__ {id}` alone, and properties are set with `+=`. With `include_source=True`, each GraphDocument becomes a `Document {id: source.metadata.id}` node linked to its entities via `MENTIONS`. Relationship properties are only set when the relationship is created.

- **One GraphDocument per chunk is kept**, so `MENTIONS` provenance survives. Deduplication across chunks works through shared canonical `Node` objects; documents are not collapsed into one.
- **Ids**: `normalize_id` trims whitespace, collapses inner whitespace and casefolds, so `"Bangkok"` and `" bangkok "` become one node. The most common original spelling goes into the `name` property for display.
- **One type per id**: a majority vote decides, and ties go to the type seen first. Neo4j merges on id alone, so (id, type) dedup would otherwise give one node two labels (for example `Israel` as both Location and Organization). Conflicts are counted at INFO and listed at DEBUG.
- **Properties merge**: each key keeps its first non-empty value, except `description`, where the longest value wins.
- **Relationships**: the type is upper-snake-cased. A relationship is dropped if an endpoint is not a node of the same chunk, or if both endpoints normalize to the same entity (self-loop). Relationships are deduplicated globally by `(source, type, target)` and kept in the first chunk, with a `chunk_id` property for provenance.
- Nodes with an empty id or type are dropped, and so are chunks left with no entities.
- **Provenance**: each source Document gets `metadata["id"] = chunk_id`, so Neo4j `Document` nodes have stable ids. Step 6 can read them back as `skip_chunk_ids`. Entities get their provenance through `(:Document)-[:MENTIONS]->(entity)`. `chunk_id` is deliberately not stored on entity nodes, because every later chunk would overwrite it.
- A single INFO line summarizes docs kept, entities vs raw nodes, type conflicts, and relationships kept or dropped (by reason).
- Live check (2026-11-12, first article, 8 chunks, Nova Micro): 31 raw nodes became 19 entities, with 1 type conflict (`israel`: Location over Organization). All 5 relationships were kept.
- Optional, later: entity resolution (merge aliases such as "ACME" and "Acme Co.") and community detection with summaries for global questions. Do not build these until the basic pipeline works.

## Step 6 — Store in the database (primary: Neo4j)

Implemented in `store.py`. It provides `get_neo4j_graph()`, `ensure_schema(graph=None)`, `stored_chunk_ids(graph=None)` and `save_graph(graph_docs, graph=None)`. Tests are in `tests/test_graphrag_store.py`. Every function takes an optional `graph=` so tests can pass a fake; `conftest.py` blocks real `Neo4jGraph` construction.

- **Client**: `get_neo4j_graph()` is `lru_cache`d and lazy. It builds `Neo4jGraph` from `NEO4J_URI` / `NEO4J_USERNAME` / `NEO4J_PASSWORD` / `NEO4J_DATABASE` (default `neo4j`) with a 60 s query timeout.
  - If a key is missing, it raises `ValueError` with the key *names* only. Never print the values.
  - On Aura, the username and database are the instance id.
  - `.env.example` keeps placeholders only; real values go in `.env`.
  - `Neo4jGraph` checks connectivity and needs APOC (Aura has it). Its own errors contain no credentials.
- **Schema** (`ensure_schema`): these statements use `IF NOT EXISTS`, then the schema is refreshed so `add_graph_documents` sees the constraint.
  - unique `__Entity__.id` (`entity_id_unique`)
  - unique `Document.id` (`document_id_unique`), which makes the per-chunk Document `MERGE` an index lookup instead of a scan
  - full-text index `ENTITY_FULLTEXT_INDEX` on `[e.id, e.name]`, so the query side can match the display spelling too
  - full-text index `DOCUMENT_FULLTEXT_INDEX` (`document_text_fulltext`) on `[d.text, d.title]`, the retriever's keyword fallback. Existing chunks are indexed on creation, so calling `ensure_schema()` alone is enough; no re-extraction is needed.
- **Write** (`save_graph`): `add_graph_documents(baseEntityLabel=True, include_source=True)`, then `refresh_schema()`. It is all `MERGE`, so it is idempotent. An empty list writes nothing.
- **Cost safety in `pipeline.ingest`**:
  - `ensure_schema()` runs *before* extraction, so bad credentials fail before any Bedrock call.
  - Chunks whose `chunk_id` already has a `Document` node (`stored_chunk_ids`) are not extracted again. If all chunks are stored, the run returns without calling Bedrock.
  - A chunk that yielded no entities has no `Document` node, so it is re-extracted next run. That is cheap, and accepted for now.
  - On resumed runs, Step 5's type vote only sees the new chunks. Since `SET :$(row.type)` adds labels, an entity could end up with two type labels. Check with `MATCH (e:__Entity__) WHERE size(labels(e)) > 2 RETURN e.name, labels(e)`.
- Live check (2026-11-12, first article, 8 chunks, Nova Micro on Aura):
  - First run: 8 `Document`, 19 `__Entity__`, 31 `MENTIONS`, 5 entity relationships, 0 orphans, 0 multi-type entities. A full-text query for `israel` returns `Israel`.
  - Second run: "8 chunks already stored, 0 to extract", with identical counts and no Bedrock calls.
- Neo4j is the primary store. If another database is added later, hide it behind the same `save_graph` / `get_neo4j_graph` interface in `store.py`.

## Query side (how the agent uses the graph)

Implemented in `retriever.py` as `retrieve_context(question, graph=None) -> str`. It is exposed to the agent as the `search_knowledge_base` tool in `my_agent/utils/tools.py`, and the agent graph runs `chatbot → tools → chatbot`. Tests are in `tests/test_graphrag_retriever.py`, which uses `FakeNeo4jGraph` from `tests/fakes.py`. The diagram is `docs/agent_workflow.mmd`.

1. **No per-question extraction LLM.** The agent model writes the tool's `query` as a short phrase with the key names, which saves a Bedrock round trip on the live call path. `to_fulltext_query` strips Lucene special characters (`remove_lucene_chars`) and lowercases, so `AND`/`OR`/`NOT` are not operators. An empty result returns the no-match message without touching Neo4j.
2. `find_entities`: top `MAX_ENTITIES` (5) from `ENTITY_FULLTEXT_INDEX`, with type (first label other than `__Entity__`), `description` and score.
3. `entity_facts`: their 1-hop entity relationships, up to `MAX_FACTS` (10), rendered as plain sentences ("Mossad works for Israel"). One hop is enough while the graph is sparse.
4. `find_passages`: up to `MAX_PASSAGES` (3) chunks.
   - First, `Document` chunks that `MENTIONS` the matched entities, ranked by the sum of those entities' scores.
   - Then a top-up from `DOCUMENT_FULLTEXT_INDEX` (`document_text_fulltext` on `[d.text, d.title]`, created by `ensure_schema`), deduplicated by chunk id. If that index is missing, the top-up is skipped with a warning.
   - Each passage is cut to `MAX_PASSAGE_CHARS` (600) at a word boundary.
5. The output has Entities / Facts / Sources sections, capped at `MAX_CONTEXT_CHARS` (2500).
- Live check (2026-11-13, Aura holds 1 article / 8 chunks): `"Hamas attack on Israel Mossad"` returned 4 entities, 5 facts and 3 passages (2,301 chars). `"Taylor Swift concert"` returned the no-match message. Through `chat.py` with Nova Micro, the agent searched and answered from the passages, said it didn't know for an off-corpus question, and skipped search for small talk.

Rules for the phone use case:

- Replies are spoken, so return a few concise facts, not a large subgraph. Cap hops, rows and characters.
- Use parameterized Cypher only. Never build queries by string-formatting user text.
- Prefer a fixed retrieval query over free-form text-to-Cypher. Text-to-Cypher on Nova Micro is unreliable, and if used it must run with a read-only Neo4j user.
- Combine with the vector store when that exists (hybrid retrieval). The vector store should use Bedrock embeddings (for example Titan), not OpenAI.

## Conventions and checks

- Use the project virtualenv: `.venv/Scripts/python -m pip install -r requirements.txt`.
- Keep modules free of import-time side effects: no network or DB connections at import. Create clients lazily (`lru_cache`), as `get_model()` does.
- Test each step on 2–3 small chunks first. Inspect the extracted nodes and relationships before running the full corpus.
- After a run, sanity-check in Neo4j Browser: node and relationship counts, no orphan entities, no near-duplicate names.
- Tests live in `tests/` (`.venv/Scripts/python -m pytest`). Mock the LLM and Neo4j boundary (`extract_graph` takes a `transformer=` fake), and test steps 2 and 5 as pure functions.
