# App Entry Point and Configuration

## `config.py`

`Settings` uses pydantic-settings and loads the repo-root `.env` regardless of process working directory. Environment names are upper-case field names with no prefix.

### Core settings

| Setting | Default | Purpose |
| --- | --- | --- |
| `ollama_base_url` | `http://localhost:11434` | Local Ollama URL |
| `ollama_model` | `gemma4:e4b-mlx` | Generation model |
| `ollama_embedding_model` | `nomic-embed-text` | Ollama embedding model |
| `ollama_num_gpu` | `0` | GPU layers (`0` = CPU) |
| `ollama_num_ctx` | `8192` | Ollama context and RAG budget basis |
| `ollama_think` | `False` | Thinking-mode switch |
| `embedding_provider` | `huggingface` | `huggingface`/`hf` or `ollama` |
| `embedding_dimension` | `768` | Expected Ollama vector dimension |
| `huggingface_embedding_model` | `litillabs/litil-embed-0.6b` | Sentence Transformers model |
| `huggingface_device` | `cpu` | Torch device |
| `huggingface_normalize_embeddings` | `True` | Normalize HF vectors |
| `huggingface_query_prefix` | model instruction | Query-only prefix |
| `huggingface_embedding_batch_size` | `32` | HF batch size |
| `sqlite_db_path` | `scatterbrain.db` | Shared metadata/vector database |
| `backend_url` | `http://localhost:8000` | Client backend URL |

### Generic and legal chunking

| Setting | Default | Purpose |
| --- | ---: | --- |
| `chunk_size` | `1000` | Generic/final recursive fallback only |
| `chunk_overlap` | `200` | Generic fallback overlap only |
| `legal_chunk_target_chars` | `900` | Searchable legal child target |
| `legal_chunk_min_chars` | `450` | Soft intact minimum |
| `legal_chunk_hard_max_chars` | `1400` | Strict searchable maximum |
| `legal_forced_split_overlap_chars` | `120` | Tail only for a forced continuous provision |
| `legal_parent_max_chars` | `8000` | Intermediate-parent threshold |

### Retrieval

| Setting | Default | Purpose |
| --- | ---: | --- |
| `retrieval_candidate_pool` | `10` | Vector children before hybrid ranking |
| `retrieval_top_k` | `5` | Final diversified primary children |
| `retrieval_max_children_per_parent` | `2` | First-pass parent cap |
| `retrieval_max_children_per_section` | `3` | First-pass section cap |

Validation requires generic overlap < size, legal minimum ≤ target ≤ hard maximum, forced overlap below target/hard maximum, parent maximum ≥ child hard maximum, candidate pool ≥ final top-k, and positive limits.

`OLLAMA_MAX_PARALLEL` is read directly by `ollama_client.py` (default `1`).

## `container.py` and `main.py`

`main.py` only creates the app, CORS and routers. Its lifespan calls `container.build_container(settings)`, stores the `Container` on `app.state.container` and closes it at shutdown. `build_container`:

1. Builds `OllamaClient` from validated settings and performs a non-fatal health check.
2. Selects the embedding provider.
3. Initializes `VectorStore`; schema/provider failures abort startup without deleting data.
4. Initializes/migrates `DocumentDB` and fails stale `processing` records.
5. Creates `DocumentService`, one `RetrievalService`, the chat LLM (`services/llm_factory.py`, which pairs the client with its prompt module, context size and thinking flag) and `ChatService`.

A relative `SQLITE_DB_PATH` is resolved against `backend/`, so the same database is used wherever the server is started.

CORS currently allows every origin and endpoints have no authentication. Keep the service local or add an authenticated reverse proxy before network exposure.
