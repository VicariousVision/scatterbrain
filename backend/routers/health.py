"""Health check router: ``GET /health``."""

from fastapi import APIRouter, Depends

from container import Container
from routers.dependencies import get_container

router = APIRouter()


@router.get("/health")
async def health_check(container: Container = Depends(get_container)) -> dict:
    """Return liveness plus the active chat LLM provider and model."""
    return {
        "status": "ok",
        "llm_provider": container.chat_llm.provider,
        "llm_model": container.chat_llm.model,
    }
