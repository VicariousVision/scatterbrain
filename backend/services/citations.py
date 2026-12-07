"""Citation labels and de-duplicated citations for the contexts shown to the LLM."""

from __future__ import annotations

from typing import Any, Sequence

from models.content import Citation, RetrievedContext


def format_citation_label(metadata: dict[str, Any]) -> str:
    """Format a legal location, falling back to filename and chunk number."""
    location = str(metadata.get("clause_path") or metadata.get("section_id") or "").strip()
    printed_start = metadata.get("printed_page_start")
    printed_end = metadata.get("printed_page_end")
    pdf_start = metadata.get("pdf_page_start")
    pdf_end = metadata.get("pdf_page_end")
    page_start = printed_start or pdf_start
    page_end = printed_end or pdf_end
    page = ""
    if page_start is not None:
        page = f"p. {page_start}"
        if page_end is not None and str(page_end) != str(page_start):
            page = f"pp. {page_start}–{page_end}"
        if printed_start is not None and pdf_start is not None and str(printed_start) != str(pdf_start):
            pdf_label = str(pdf_start)
            if pdf_end is not None and pdf_end != pdf_start:
                pdf_label = f"{pdf_start}–{pdf_end}"
            page += f" (PDF {pdf_label})"
    if location and page:
        label = f"{location}, {page}"
    elif location:
        label = location
    else:
        filename = str(metadata.get("filename") or "unknown").replace("\r", " ").replace("\n", " ")
        chunk = metadata.get("chunk_index")
        label = f"{filename}, chunk {chunk if chunk is not None else '?'}"
    revisions = [str(value) for value in metadata.get("page_revisions") or [] if value]
    if revisions:
        label += f" · rev. {'–'.join(dict.fromkeys(revisions))}"
    return label


def build_citations(contexts: Sequence[RetrievedContext]) -> list[Citation]:
    """Return one citation per distinct source location.

    Contexts that share a legal location and page range collapse into one
    citation whose ``markers`` lists every ``[n]`` that points at it.
    """
    citations: list[Citation] = []
    seen: dict[tuple[Any, ...], Citation] = {}
    for marker, context in enumerate(contexts, 1):
        metadata = context.metadata
        legal_location = metadata.get("clause_path") or metadata.get("section_id")
        key = (
            metadata.get("document_id"),
            legal_location,
            metadata.get("printed_page_start"),
            metadata.get("printed_page_end"),
            metadata.get("pdf_page_start"),
            metadata.get("pdf_page_end"),
            None if legal_location else context.child_id,
        )
        if key in seen:
            seen[key].markers.append(marker)
            continue
        citation = Citation(
            document_id=metadata.get("document_id"),
            child_id=context.child_id or None,
            filename=str(metadata.get("filename") or "unknown"),
            section_id=metadata.get("section_id"),
            clause_path=metadata.get("clause_path"),
            heading=metadata.get("heading"),
            printed_page_start=metadata.get("printed_page_start"),
            printed_page_end=metadata.get("printed_page_end"),
            pdf_page_start=metadata.get("pdf_page_start"),
            pdf_page_end=metadata.get("pdf_page_end"),
            page_revisions=list(metadata.get("page_revisions") or []),
            label=format_citation_label(metadata),
            markers=[marker],
        )
        citations.append(citation)
        seen[key] = citation
    return citations
