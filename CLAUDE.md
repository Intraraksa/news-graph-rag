# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A phone agent built on LangGraph (Python) with AWS Bedrock as the LLM provider. The goal is a bot that answers user questions by retrieving from a vector store (RAG) or GraphRag. Current state: a tool-calling chatbot with conversation memory that answers from a Neo4j GraphRAG knowledge graph through the `search_knowledge_base` tool. There is no embedding/vector index, and phone/telephony is not implemented yet. Tests are in `tests/` (`.venv/Scripts/python -m pytest`); no linter exists yet. The workflow diagram is `docs/agent_workflow.mmd`.

The model is Amazon Nova (not Claude), chosen because the AWS account is a trial: Nova Micro by default, Nova 2 Lite as the alternative. It is selected by `BEDROCK_MODEL_ID` in `.env` and used through `langchain_aws.ChatBedrockConverse`.

## Commands

Use the project virtualenv in `.venv` (Python 3.14):

```bash
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python chat.py [thread_id]   # CLI chat with in-memory memory
.venv/Scripts/langgraph dev                # LangGraph Server + Studio on :2024
```

`colorama` is pinned because `langgraph dev` crashes on Windows without it.

## Architecture

- `langgraph.json` registers the graph as `phone_agent` → `./my_agent/agent.py:graph`, and loads `.env`.
- `my_agent/agent.py` has `build_graph(checkpointer=None)`: `START → chatbot`, then `tools_condition` routes to `tools` (a `ToolNode(TOOLS, handle_tool_errors=True)`) and back to `chatbot`, or to `END`. The exported `graph` is compiled **without** a checkpointer because LangGraph Server supplies its own persistence. `chat.py` calls `build_graph(InMemorySaver())` and passes a `thread_id`, so memory is per-thread and lost on exit.
- State (`my_agent/utils/state.py`) is `MessagesState`, which uses the `add_messages` reducer. Nodes return partial updates such as `{"messages": [ai_msg]}`.
- `my_agent/utils/nodes.py`: `get_model()` builds the Bedrock model once (`lru_cache`), and the `chatbot` node binds `TOOLS` per call and prepends a phone-style system prompt. Replies are meant to be spoken, so the prompt asks for short replies with no markdown, and tells the model to search before answering factual questions. Keep the prompt free of markdown characters, including `_`; a test checks this.
- `my_agent/utils/tools.py`: `search_knowledge_base(query)` calls `graphrag.retriever.retrieve_context`. On any error it returns a fixed "unavailable" message and logs only the exception type. `TOOLS = [search_knowledge_base]`.
- `my_agent/utils/graphrag/`: offline ingestion into Neo4j and the query-side retriever. See `my_agent/utils/graphrag/CLAUDE.md`.
- AWS credentials come from `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_DEFAULT_REGION` in `.env`, and boto3 reads them from the environment. `.env` is gitignored, and `.env.example` documents the keys. Don't print `.env` values.

## Workflow notes

- Project skills in `.claude/skills/` (`langgraph-fundamentals`, `langgraph-persistence`, `langchain-rag`) should be invoked when writing LangGraph, persistence or RAG code. The `langchain-rag` skill's examples use OpenAI embeddings; this project uses Bedrock, so substitute Bedrock embeddings rather than adding OpenAI.
- The Context7 MCP is available. Use it to fetch current docs for LangGraph, `langchain-aws` and the chosen vector store before writing library-specific code.
