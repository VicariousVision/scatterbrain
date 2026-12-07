"""HTTP-level route tests: routers resolve services from ``app.state.container``."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from main import app
from models.content import ChatResult, RetrievedContext
from models.document import DocumentRecord, DocumentListItem, SearchResultItem


def _record(**overrides) -> DocumentRecord:
    values = dict(
        document_id="d1",
        filename="manual.pdf",
        uploaded_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        status="completed",
        chunk_count=3,
        extraction_method="pdfplumber",
    )
    values.update(overrides)
    return DocumentRecord(**values)


@pytest.fixture
def client():
    documents = MagicMock()
    documents.list_documents.return_value = [_record()]
    documents.get_document.side_effect = lambda doc_id: _record() if doc_id == "d1" else None
    documents.upload = AsyncMock(return_value=_record(status="processing"))
    documents.delete_document = AsyncMock()

    retrieval = MagicMock()
    retrieval.search = AsyncMock(
        return_value=[
            {
                "id": "c1",
                "text": "R2 million",
                "similarity": 0.8,
                "metadata": {
                    "document_id": "d1",
                    "filename": "manual.pdf",
                    "chunk_index": 4,
                    "clause_path": "B.4(A)(i)",
                    "printed_page_start": "98",
                    "section_path": ["B", "B.4"],
                },
            }
        ]
    )
    chat = MagicMock()
    chat.query = AsyncMock(
        return_value=ChatResult(
            answer="a [1]",
            contexts=[RetrievedContext(child_id="c1", source_text="s", rank=1)],
        )
    )
    app.state.container = SimpleNamespace(
        document_service=documents,
        retrieval_service=retrieval,
        chat_service=chat,
        chat_llm=SimpleNamespace(provider="ollama", model="m"),
    )
    yield TestClient(app), documents
    del app.state.container


def test_health_reports_llm(client) -> None:
    http, _ = client
    assert http.get("/health").json() == {"status": "ok", "llm_provider": "ollama", "llm_model": "m"}


def test_document_list_and_detail_hide_internal_fields(client) -> None:
    http, _ = client
    listed = http.get("/documents/").json()
    assert [d["document_id"] for d in listed] == ["d1"]
    assert "extraction_method" not in listed[0]
    assert http.get("/documents/d1").json()["chunk_count"] == 3
    assert http.get("/documents/missing").status_code == 404


def test_upload_rejects_unsupported_type_and_accepts_pdf(client) -> None:
    http, documents = client
    bad = http.post("/documents/upload", files={"file": ("notes.docx", b"x")})
    assert bad.status_code == 400
    ok = http.post("/documents/upload", files={"file": ("Manual.PDF", b"x")})
    assert ok.status_code == 202 and ok.json() == {"document_id": "d1"}
    documents.upload.assert_awaited_once()


def test_delete_unknown_is_404_and_known_is_204(client) -> None:
    http, documents = client
    assert http.delete("/documents/missing").status_code == 404
    assert http.delete("/documents/d1").status_code == 204
    documents.delete_document.assert_awaited_once_with("d1")


def test_search_maps_metadata_fields(client) -> None:
    http, _ = client
    item = http.get("/search/", params={"q": "allowance"}).json()[0]
    assert item["chunk_id"] == "c1" and item["child_id"] == "c1"
    assert item["clause_path"] == "B.4(A)(i)"
    assert item["section_path"] == ["B", "B.4"]
    assert item["chunk_index"] == 4 and item["score"] == 0.8


def test_chat_query_returns_answer_and_history(client) -> None:
    http, _ = client
    body = http.post("/chat/query", json={"query": "q"}).json()
    assert body["response"] == "a [1]"
    assert body["retrieved_chunks"] == 1
    assert [m["role"] for m in body["history"]] == ["user", "assistant"]


def test_models_round_trip() -> None:
    assert DocumentListItem.from_record(_record()).filename == "manual.pdf"
    item = SearchResultItem.from_result({"id": "c", "metadata": {"filename": "x"}, "text": "t"})
    assert item.chunk_index == 0 and item.page_revisions == []
