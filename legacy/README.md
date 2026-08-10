# Legacy modules

These files were the original single-file versions of the ingestion and vector store modules.
They are not imported by any active code and are preserved here for reference only.

- `ingestion.py` — original single-file ingestion (char-split chunking, simple HF embedding call)
- `vector_store.py` — original in-memory Qdrant wrapper (different API / collection name than `retrieval/vector_store.py`)

The active pipeline uses:
- `ingestion/loaders.py`, `ingestion/preprocessor.py`, `ingestion/chunker.py`
- `retrieval/vector_store.py`
