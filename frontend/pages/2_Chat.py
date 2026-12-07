"""Chat Page — Scatterbrain RAG.

Provides a conversational interface for querying uploaded documents using RAG.
"""

from __future__ import annotations

import streamlit as st

import api_client
from citation_format import unique_citation_labels

st.title("💬 Chat with Your Documents")

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state["messages"] = []

# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Session")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()
    st.caption(f"{len(st.session_state['messages'])} message(s) in history")
    
    st.divider()
    st.info(
        "**How it works:**\n\n"
        "1. Upload documents in the Upload page\n"
        "2. Ask questions here\n"
        "3. The system retrieves relevant chunks from the vector database\n"
        "4. The LLM generates an answer based only on retrieved context"
    )

# ---------------------------------------------------------------------------
# Message history panel
# ---------------------------------------------------------------------------

st.subheader("Conversation")


def render_sources(citations: list[dict]) -> None:
    """Show the cited source labels under an assistant message."""
    labels = unique_citation_labels(citations)
    if labels:
        st.caption("Sources: " + " · ".join(labels))


for message in st.session_state["messages"]:
    role = message.get("role", "user")
    with st.chat_message(role):
        st.markdown(message.get("content", ""))
        if role == "assistant":
            render_sources(message.get("citations") or [])

# ---------------------------------------------------------------------------
# Query input and submission
# ---------------------------------------------------------------------------

query = st.chat_input("Ask a question about your documents…")

if query:
    # Immediately display the user's message in the history panel
    with st.chat_message("user"):
        st.markdown(query)

    # Show loading indicator while backend processes the query
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                result = api_client.chat_query(
                    query=query,
                    history=st.session_state["messages"],
                )

                assistant_response: str = result.get("response", "")
                retrieved_chunks: int = result.get("retrieved_chunks", 0)
                citations: list[dict] = result.get("citations") or []

                st.markdown(assistant_response)
                render_sources(citations)
                st.caption(f"_Retrieved {retrieved_chunks} relevant chunks_")

                st.session_state["messages"].append(
                    {"role": "user", "content": query}
                )
                assistant_message = {
                    "role": "assistant",
                    "content": assistant_response,
                }
                if citations:
                    assistant_message["citations"] = citations
                st.session_state["messages"].append(assistant_message)

            except Exception as exc:
                error_msg = str(exc)
                if "503" in error_msg:
                    st.error(
                        "The chat model is unavailable. If you use Ollama, make "
                        "sure `ollama serve` is running."
                    )
                else:
                    st.error(f"Error: {error_msg}")
