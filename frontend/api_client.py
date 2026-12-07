"""HTTP client for the Scatterbrain RAG backend API.

All functions read ``BACKEND_URL`` from the environment, defaulting to
``http://localhost:8000``.
"""

from __future__ import annotations

import os

import httpx

BACKEND_URL: str = os.getenv("BACKEND_URL", "http://localhost:8000")
CHAT_TIMEOUT_SECONDS: float = 180.0

# Supported file extensions for upload validation
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})


def validate_file_type(filename: str) -> bool:
    """Return True if *filename* has a supported extension, False otherwise.
    
    Supported extensions are ``.pdf`` and ``.txt``.
    
    Parameters
    ----------
    filename:
        The name of the file to validate (e.g. ``"contract.pdf"``).
        
    Returns
    -------
    bool
        ``True`` when the extension is supported, ``False`` otherwise.
    """
    ext = os.path.splitext(filename)[-1].lower()
    return ext in SUPPORTED_EXTENSIONS


def _request(method: str, path: str, *, timeout: float = 30.0, **kwargs) -> httpx.Response:
    """Send one request to the backend and raise on a non-2xx status.

    Raises
    ------
    httpx.HTTPStatusError
        If the backend returns a non-2xx status code (for example 503 when
        the chat LLM is unavailable, or 404 for an unknown document).
    """
    with httpx.Client(timeout=timeout) as client:
        response = client.request(method, f"{BACKEND_URL}{path}", **kwargs)
        response.raise_for_status()
        return response


def upload_document(file_bytes: bytes, filename: str) -> dict:
    """Upload a document; the response contains the new ``document_id`` (HTTP 202)."""
    return _request(
        "POST",
        "/documents/upload",
        files={"file": (filename, file_bytes, "application/octet-stream")},
    ).json()


def get_document_status(document_id: str) -> dict:
    """Fetch one document record (``status`` is processing, completed or failed)."""
    return _request("GET", f"/documents/{document_id}").json()


def list_documents() -> list:
    """Return all uploaded documents, newest first."""
    return _request("GET", "/documents/").json()


def delete_document(document_id: str) -> None:
    """Delete a document and all its chunks."""
    _request("DELETE", f"/documents/{document_id}")


def chat_query(query: str, history: list) -> dict:
    """Ask a question; returns ``response``, ``history``, ``retrieved_chunks`` and ``citations``."""
    return _request(
        "POST",
        "/chat/query",
        timeout=CHAT_TIMEOUT_SECONDS,
        json={"query": query, "history": history},
    ).json()
