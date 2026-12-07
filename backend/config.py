"""Configuration settings for Scatterbrain RAG system.

All settings are loaded from .env via pydantic-settings.
"""

from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# .env lives at the repo root (one level above this backend/ package), not
# inside backend/. Resolve it relative to this file so settings load
# correctly regardless of the process's current working directory
# (e.g. running `uvicorn main:app` from inside backend/).
_BACKEND_DIR = Path(__file__).resolve().parent
_ENV_FILE = _BACKEND_DIR.parent / ".env"


class Settings(BaseSettings):
    """Validated application settings."""

    model_config = SettingsConfigDict(env_file=str(_ENV_FILE), env_prefix="")
    
    # Ollama LLM settings
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma4:e4b-mlx"
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_num_gpu: int = 0
    # Context window in tokens, sent to Ollama as options.num_ctx. Also sizes
    # the character budget for retrieved context in ChatService.
    ollama_num_ctx: int = 8192
    # Chain-of-thought for thinking-capable models (e.g. gemma4). On CPU a single
    # thinking answer can run for 25+ minutes; disabled answers take seconds.
    ollama_think: bool = False

    # Chat LLM provider: "ollama" (local, default) or "gemini" (cloud).
    # Gemini sends the question and retrieved document text to Google, so it
    # also requires ALLOW_CLOUD_LLM=true. Embeddings are unaffected.
    llm_provider: str = "ollama"
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_temperature: float = Field(default=0.1, ge=0, le=2)
    gemini_max_output_tokens: int = Field(default=1024, gt=0)
    gemini_timeout_seconds: float = Field(default=60.0, gt=0)
    allow_cloud_llm: bool = False
    # Moderate context budget (tokens) to stay inside free-tier TPM limits.
    gemini_context_tokens: int = Field(default=16000, gt=0)

    # Embedding backend settings
    embedding_provider: str = "ollama"
    embedding_dimension: int = 768
    huggingface_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    huggingface_device: str = "cpu"
    huggingface_normalize_embeddings: bool = True
    huggingface_query_prefix: str = ""
    huggingface_embedding_batch_size: int = 32
    
    # SQLite + sqlite-vec settings
    # A relative path is resolved against backend/, not the working directory.
    sqlite_db_path: str = "scatterbrain.db"
    
    # Generic TXT/unrelated-PDF fallback only. Legal documents use the
    # clause-first settings below and never apply blind overlap to peer rules.
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)

    # Legal/manual parent-child chunking (character counts).
    legal_chunk_target_chars: int = Field(default=900, gt=0)
    legal_chunk_min_chars: int = Field(default=450, gt=0)
    legal_chunk_hard_max_chars: int = Field(default=1400, gt=0)
    legal_forced_split_overlap_chars: int = Field(default=120, ge=0)
    legal_parent_max_chars: int = Field(default=8000, gt=0)

    # Retrieval: wider child candidate pool, then deterministic boosts and
    # section/parent diversification down to the final context count.
    retrieval_candidate_pool: int = Field(default=10, gt=0)
    retrieval_top_k: int = Field(default=5, gt=0)
    # Adds per-chunk similarity data to chat responses (one extra embedding
    # batch per chat request).
    include_eval_data: bool = True
    retrieval_max_children_per_parent: int = Field(default=2, gt=0)
    retrieval_max_children_per_section: int = Field(default=3, gt=0)
    
    # Backend URL
    backend_url: str = "http://localhost:8000"

    @model_validator(mode="after")
    def validate_related_limits(self) -> "Settings":
        """Validate settings whose safe ranges depend on one another."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if not (
            self.legal_chunk_min_chars
            <= self.legal_chunk_target_chars
            <= self.legal_chunk_hard_max_chars
        ):
            raise ValueError(
                "LEGAL_CHUNK_MIN_CHARS must be <= LEGAL_CHUNK_TARGET_CHARS "
                "<= LEGAL_CHUNK_HARD_MAX_CHARS"
            )
        if self.legal_forced_split_overlap_chars >= self.legal_chunk_target_chars:
            raise ValueError(
                "LEGAL_FORCED_SPLIT_OVERLAP_CHARS must be smaller than "
                "LEGAL_CHUNK_TARGET_CHARS"
            )
        if self.legal_forced_split_overlap_chars >= self.legal_chunk_hard_max_chars:
            raise ValueError(
                "LEGAL_FORCED_SPLIT_OVERLAP_CHARS must be smaller than "
                "LEGAL_CHUNK_HARD_MAX_CHARS"
            )
        if self.legal_parent_max_chars < self.legal_chunk_hard_max_chars:
            raise ValueError(
                "LEGAL_PARENT_MAX_CHARS must be at least LEGAL_CHUNK_HARD_MAX_CHARS"
            )
        if self.retrieval_candidate_pool < self.retrieval_top_k:
            raise ValueError(
                "RETRIEVAL_CANDIDATE_POOL must be at least RETRIEVAL_TOP_K"
            )
        db_path = Path(self.sqlite_db_path).expanduser()
        if not db_path.is_absolute():
            self.sqlite_db_path = str(_BACKEND_DIR / db_path)
        self.llm_provider = self.llm_provider.strip().lower()
        if self.llm_provider not in {"ollama", "gemini"}:
            raise ValueError("LLM_PROVIDER must be 'ollama' or 'gemini'")
        if self.llm_provider == "gemini":
            if not self.gemini_api_key.get_secret_value().strip():
                raise ValueError("LLM_PROVIDER=gemini requires GEMINI_API_KEY")
            if not self.allow_cloud_llm:
                raise ValueError(
                    "LLM_PROVIDER=gemini requires ALLOW_CLOUD_LLM=true "
                    "(retrieved document text is sent to Google)"
                )
        return self


settings = Settings()
