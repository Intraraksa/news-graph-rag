# Phone Agent (LangGraph + GraphRAG)

A voice-style question-answering agent built with [LangGraph](https://langchain-ai.github.io/langgraph/). It answers questions about a corpus of news articles by searching a **Neo4j knowledge graph** (GraphRAG). It uses **Amazon Nova on AWS Bedrock** as the LLM.

Replies are written to be spoken aloud: one to three sentences, with no markdown.

> **Status:** works end to end as a text chat (CLI or LangGraph Studio). Telephony (speech-to-text, text-to-speech, a phone provider) is not built yet, and there is no embedding or vector index. Retrieval uses Neo4j full-text indexes and graph traversal.

## How it works

```mermaid
flowchart LR
    Q([Question]) --> CB[chatbot<br/>Nova + tools]
    CB -->|tool call| T[tools<br/>search_knowledge_base]
    T -->|context| CB
    CB -->|no tool call| A([Spoken-style answer])
    T <-.-> DB[(Neo4j<br/>knowledge graph)]
    ING[Offline ingestion<br/>data/*.txt] --> DB
```

There are two separate paths:

1. **Offline ingestion** (`my_agent/utils/graphrag/pipeline.py`) runs these steps: load articles, chunk them, extract entities and relationships with Nova (`LLMGraphTransformer`), normalize and deduplicate, then store in Neo4j. It is idempotent, and chunks that are already stored are never extracted again.
2. **Live agent** (`my_agent/agent.py`) is a loop: `chatbot → tools → chatbot`. The model decides when to call `search_knowledge_base`. The tool does the following:
   - matches entities with a full-text search
   - collects their 1-hop relationships as short facts
   - adds up to 3 supporting article passages, topped up by a keyword search over chunk text
   - caps the context at 2,500 characters

   No extra LLM call is made per search.

For the detailed diagram, see [docs/agent_workflow.mmd](docs/agent_workflow.mmd).

## Requirements

- Python 3.14
- An AWS account with Bedrock access to Amazon Nova (Nova Micro by default)
- Neo4j 5 with the **APOC** plugin. Neo4j Aura works and includes APOC.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install -r requirements-dev.txt   # for tests
cp .env.example .env                                          # then fill in values
```

These paths are for Windows. On macOS or Linux, use `.venv/bin/python`.

### Configuration (`.env`)

| Variable | Purpose |
|---|---|
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION` | Bedrock credentials (region defaults to `us-east-1`) |
| `BEDROCK_MODEL_ID` | Chat model. Default `us.amazon.nova-micro-v1:0`; alternative `us.amazon.nova-2-lite-v1:0` |
| `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` | Neo4j connection. On Aura, the username and database are the instance id |
| `GRAPHRAG_MODEL_ID` | Optional. Extraction model for ingestion only. Nova 2 Lite extracts noticeably better |
| `GRAPHRAG_DOC_LIMIT` | Ingest only the first N articles (sorted). Leave empty for all 609 |
| `GRAPHRAG_RPM` | Bedrock requests per minute during ingestion (default 60) |
| `GRAPHRAG_IGNORE_TOOL_USAGE` | `true` switches extraction to a JSON prompt instead of tool calling |
| `LANGSMITH_API_KEY`, `LANGSMITH_TRACING` | Optional LangSmith tracing |

`.env` is gitignored. Never commit real values.

## Usage

### 1. Build the knowledge graph

```bash
.venv/Scripts/python -m my_agent.utils.graphrag.pipeline data/
```

- This creates the Neo4j constraints and full-text indexes first, so bad credentials fail before any Bedrock call is made. It then extracts only the chunks that are not stored yet.
- **Cost:** about 13 chunks per article. 10 articles take a few minutes. The full corpus (609 articles, about 8.2k chunks) takes about 2.3 hours at 60 RPM. Start small with `GRAPHRAG_DOC_LIMIT`.

### 2. Chat with the agent

```bash
.venv/Scripts/python chat.py [thread_id]
```

Conversation memory is kept per `thread_id` in memory and is lost when you exit. Type `quit` to leave.

### 3. LangGraph Server and Studio

```bash
.venv/Scripts/langgraph dev
```

This serves the graph `phone_agent` (see `langgraph.json`) on `http://localhost:2024`, with LangGraph Studio for visual debugging. The server provides its own persistence.

### Check retrieval directly

```bash
.venv/Scripts/python -c "from dotenv import load_dotenv; load_dotenv(); from my_agent.utils.graphrag.retriever import retrieve_context; print(retrieve_context('Hamas attack on Israel Mossad'))"
```

## Tests

```bash
.venv/Scripts/python -m pytest
```

Unit tests never touch real Bedrock or Neo4j. `tests/conftest.py` blocks real clients, and `tests/fakes.py` provides the scripted model and the fake graph. Tests marked `integration` call real AWS Bedrock and are skipped by default. Run them with `-m integration`.

## Project layout

```
my_agent/
  agent.py                 # build_graph(): chatbot <-> tools loop; exported `graph`
  utils/
    nodes.py               # chatbot node, cached Bedrock model, phone system prompt
    tools.py               # search_knowledge_base tool
    state.py               # MessagesState
    graphrag/
      schema.py            # entity/relationship labels, index names
      loader.py            # 1 load articles (+ header metadata)
      chunker.py           # 2 split into ~1000-char chunks
      llm.py               # 3 rate-limited extraction model
      extractor.py         # 4 LLMGraphTransformer extraction
      graph_builder.py     # 5 normalize, dedupe, provenance
      store.py             # 6 Neo4j client, schema, writes
      pipeline.py          # ingest(): steps 1-6
      retriever.py         # query side used by the tool
chat.py                    # CLI chat
data/                      # news articles (.txt)
docs/agent_workflow.mmd    # workflow diagram
tests/                     # pytest suite
langgraph.json             # LangGraph Server config
```

Each folder's `CLAUDE.md` has the design notes. [my_agent/utils/graphrag/CLAUDE.md](my_agent/utils/graphrag/CLAUDE.md) explains each pipeline step and the retrieval logic.

## Known limitations

- **Small graph by default.** Only the articles you ingest can be answered.
- **Sparse relationships.** Nova Micro extracts few relationships, and many of them are generic (`RELATED_TO`). Answers rely mostly on the retrieved passages. Use `GRAPHRAG_MODEL_ID=us.amazon.nova-2-lite-v1:0` for better extraction.
- **Answer discipline.** Nova Micro sometimes answers longer than the 1–3 sentence target, or adds details that are not in the context.
- **No vector search.** Retrieval is keyword and graph based. Bedrock embeddings such as Titan could be added for hybrid search.
- **No telephony or persistent memory yet.** `chat.py` uses an in-memory checkpointer.
