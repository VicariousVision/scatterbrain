"""Raw hybrid child search endpoint (no LLM call)."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, Query

from models.document import SearchResultItem
from routers.dependencies import get_retrieval_service
from services.retrieval_service import RetrievalService

router = APIRouter(prefix="/search")


@router.get("/", response_model=List[SearchResultItem])
async def search(
    q: str = Query(..., min_length=1, description="Search query text"),
    top_k: int = Query(5, ge=1, le=50, description="Number of results to return"),
    document_id: Optional[str] = Query(
        None, description="Restrict search to a single document"
    ),
    service: RetrievalService = Depends(get_retrieval_service),
) -> List[SearchResultItem]:
    """Return diversified ranked children without an LLM call."""
    results = await service.search(query=q, top_k=top_k, document_id=document_id)
    return [SearchResultItem.from_result(result) for result in results]
