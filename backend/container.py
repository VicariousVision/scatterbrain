"""Composition root: builds every service once at startup.

``main.py`` stores the resulting :class:`Container` on ``app.state`` and the
routers read services from it through ``routers/dependencies.py``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from config import Settings
from services.chat_service import ChatService
from services.document_db import DocumentDB
from services.document_service import DocumentService
from services.embedding_provider import create_embedding_provider
from services.llm_factory import ChatLLM, create_chat_llm
from services.ollama_client import OllamaClient
from services.retrieval_service import RetrievalService
from services.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class Container:
    """The application's long-lived services."""

    vector_store: VectorStore
    document_service: DocumentService
    retrieval_service: RetrievalService
    chat_service: ChatService
    chat_llm: ChatLLM

    async def close(self) -> None:
        await self.vector_store.close()


async def build_container(app_settings: Settings) -> Container:
    """Create, connect and wire all services."""
    ollama_client = OllamaClient(
        base_url=app_settings.ollama_base_url,
        model=app_settings.ollama_model,
        embedding_model=app_settings.ollama_embedding_model,
        num_gpu=app_settings.ollama_num_gpu,
        embedding_dimension=app_settings.embedding_dimension,
        num_ctx=app_settings.ollama_num_ctx,
    )
    try:
        if await ollama_client.health_check():
            logger.info("Ollama connected at %s", app_settings.ollama_base_url)
        else:
            logger.error(
                "Ollama health check returned non-200 at %s. Starting in degraded state.",
                app_settings.ollama_base_url,
            )
    except Exception as exc:
        logger.error("Ollama connection failed: %s. Starting in degraded state.", exc)

    embedding_provider = create_embedding_provider(app_settings, ollama_client)
    logger.info(
        "Using %s embedding provider with model %s (%d dimensions)",
        embedding_provider.provider_name,
        embedding_provider.model_name,
        embedding_provider.embedding_dimension,
    )

    vector_store = VectorStore(embedding_provider=embedding_provider)
    await vector_store.initialize()
    logger.info("Vector store initialized (SQLite + sqlite-vec)")

    document_db = DocumentDB()
    # Documents left mid-ingestion by a previous stop/crash would sit in
    # 'processing' forever; mark them failed so they can be re-uploaded.
    document_db.fail_stale_processing()

    retrieval_service = RetrievalService(vector_store=vector_store, app_settings=app_settings)
    chat_llm = create_chat_llm(app_settings, ollama_client)
    logger.info("Chat answers provided by: %s (model %s)", chat_llm.provider, chat_llm.model)
    chat_service = ChatService(
        retrieval_service=retrieval_service,
        llm_client=chat_llm.client,
        embedder=vector_store,
        prompt=chat_llm.prompt,
        think=chat_llm.think,
        num_ctx=chat_llm.num_ctx,
    )
    return Container(
        vector_store=vector_store,
        document_service=DocumentService(vector_store=vector_store, document_db=document_db),
        retrieval_service=retrieval_service,
        chat_service=chat_service,
        chat_llm=chat_llm,
    )
