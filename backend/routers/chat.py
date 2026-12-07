"""Chat router: ``POST /chat/query``.

Runs the RAG pipeline for one question. Returns 503 if the chat LLM is
unavailable.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from config import settings
from models.chat import ChatRequest, ChatResponse
from routers.dependencies import get_chat_service
from services.chat_service import ChatService
from services.llm_errors import LLMClientError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat")


@router.post("/query", response_model=ChatResponse)
async def chat_query(
    request: ChatRequest, service: ChatService = Depends(get_chat_service)
) -> ChatResponse:
    """Retrieve relevant chunks and generate a grounded, cited answer."""
    try:
        result = await service.query(
            user_query=request.query, top_k=settings.retrieval_top_k
        )
    except LLMClientError as exc:
        logger.error("LLM unavailable during chat query: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The LLM service is unavailable. Please try again later.",
        ) from exc
    except Exception as exc:
        logger.error("Chat query failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat query failed: {exc}",
        ) from exc

    history = request.history + [
        {"role": "user", "content": request.query},
        {"role": "assistant", "content": result.answer},
    ]
    return ChatResponse(
        response=result.answer,
        history=history,
        retrieved_chunks=len(result.contexts),
        citations=result.citations,
        evaluation=result.evaluation,
    )
