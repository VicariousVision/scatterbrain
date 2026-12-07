"""Escaping helpers shared by the Ollama and Gemini prompt builders."""

from __future__ import annotations

import re

_DELIMITER_RE = re.compile(r"<(\s*/?\s*documents?\b)", re.IGNORECASE)


def neutralize(text: str) -> str:
    """Defang ``<document>``/``<documents>`` tags inside untrusted text."""
    return _DELIMITER_RE.sub(r"&lt;\1", text)


def escape_attr(value: str) -> str:
    """Escape a value for use inside a double-quoted XML-style attribute."""
    return (
        value.replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\r", " ")
        .replace("\n", " ")
    )
