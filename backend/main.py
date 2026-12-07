"""FastAPI application entry point for the Scatterbrain RAG backend.

Run from ``backend/``: ``uvicorn main:app --reload``. Services are built once
at startup by ``container.build_container`` and exposed to routers through
``routers/dependencies.py``.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from container import build_container
from routers import chat, documents, health, search

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the service container on startup and close it on shutdown."""
    app.state.container = await build_container(settings)
    logger.info("Scatterbrain RAG backend started")
    yield
    await app.state.container.close()
    logger.info("Scatterbrain RAG backend shut down")


app = FastAPI(
    title="Scatterbrain RAG API",
    description=(
        "Document intelligence API using vector-based RAG with SQLite + sqlite-vec. "
        "Upload documents (PDF/TXT), and query them via chat."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for module in (health, documents, chat, search):
    app.include_router(module.router)
