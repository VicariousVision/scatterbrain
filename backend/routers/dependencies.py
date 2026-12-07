"""FastAPI dependencies that hand services from the app container to routers.

Tests replace a service with ``app.dependency_overrides[get_chat_service]``.
"""

from __future__ import annotations

from fastapi import Request

from container import Container
from services.chat_service import ChatService
from services.document_service import DocumentService
from services.retrieval_service import RetrievalService


def get_container(request: Request) -> Container:
    return request.app.state.container


def get_chat_service(request: Request) -> ChatService:
    return get_container(request).chat_service


def get_document_service(request: Request) -> DocumentService:
    return get_container(request).document_service


def get_retrieval_service(request: Request) -> RetrievalService:
    return get_container(request).retrieval_service
