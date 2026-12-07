"""Documents router: upload, list, fetch and delete documents.

Endpoints
---------
POST   /documents/upload          accept a PDF/TXT, process in background (202)
GET    /documents/                list all documents, newest first
GET    /documents/{document_id}   one document record, or 404
DELETE /documents/{document_id}   delete a document and all its chunks
"""

from __future__ import annotations

import logging
from pathlib import PurePath
from typing import List

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from models.document import DocumentListItem, UploadResponse
from routers.dependencies import get_document_service
from services.document_service import DocumentService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents")

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def _get_or_404(service: DocumentService, document_id: str):
    record = service.get_document(document_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    return record


@router.post(
    "/upload",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=UploadResponse,
)
async def upload_document(
    file: UploadFile = File(...),
    service: DocumentService = Depends(get_document_service),
) -> UploadResponse:
    """Accept a PDF or TXT upload and start background processing."""
    filename = file.filename or "unknown"
    if PurePath(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF and TXT files are supported",
        )
    record = await service.upload(filename=filename, content=await file.read())
    logger.info("Upload accepted: document_id=%s", record.document_id)
    return UploadResponse(document_id=record.document_id)


@router.get("/", response_model=List[DocumentListItem])
async def list_documents(
    service: DocumentService = Depends(get_document_service),
) -> List[DocumentListItem]:
    """Return all document records ordered by upload time (newest first)."""
    return [DocumentListItem.from_record(r) for r in service.list_documents()]


@router.get("/{document_id}", response_model=DocumentListItem)
async def get_document(
    document_id: str, service: DocumentService = Depends(get_document_service)
) -> DocumentListItem:
    """Return a single document record by ID."""
    return DocumentListItem.from_record(_get_or_404(service, document_id))


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT, response_model=None)
async def delete_document(
    document_id: str, service: DocumentService = Depends(get_document_service)
) -> None:
    """Delete a document and all its chunks from vector store and database."""
    _get_or_404(service, document_id)
    await service.delete_document(document_id)
    logger.info("Deleted document: %s", document_id)
