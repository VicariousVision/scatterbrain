"""Pure Streamlit citation-label tests."""

from frontend.citation_format import unique_citation_labels


def test_labels_come_from_the_backend_and_are_deduplicated() -> None:
    citations = [
        {"label": "B.4(A)(i), p. 98", "filename": "manual.pdf"},
        {"label": "B.4(A)(i), p. 98", "filename": "manual.pdf"},
        {"label": "I.3, p. 94 (PDF 101)", "filename": "manual.pdf"},
    ]
    assert unique_citation_labels(citations) == ["B.4(A)(i), p. 98", "I.3, p. 94 (PDF 101)"]


def test_payloads_without_a_label_fall_back_to_filename() -> None:
    assert unique_citation_labels([{"filename": "notes.txt"}, {"filename": "notes.txt"}]) == ["notes.txt"]
    assert unique_citation_labels([{}]) == ["Unknown source"]
    assert unique_citation_labels([]) == []
