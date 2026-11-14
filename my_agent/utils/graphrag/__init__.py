"""GraphRAG: build a Neo4j knowledge graph from documents and query it.

Ingestion (offline): loader -> chunker -> llm -> extractor -> graph_builder -> store,
wired together in `pipeline.ingest`. Query side (live agent): `retriever`.

See CLAUDE.md in this folder for the design of each step.
"""
