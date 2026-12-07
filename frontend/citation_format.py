"""Display helpers for the citations returned by ``POST /chat/query``."""

from __future__ import annotations

from typing import Any, Iterable


def unique_citation_labels(citations: Iterable[dict[str, Any]]) -> list[str]:
    """Return each citation's display label once, in API order.

    The backend builds ``label`` for every citation; the filename is only a
    fallback for payloads without one.
    """
    labels = (
        str(c.get("label") or c.get("filename") or "Unknown source").strip()
        for c in citations
    )
    return list(dict.fromkeys(labels))
