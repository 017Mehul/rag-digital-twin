from types import SimpleNamespace

import pytest

from api.index import response_payload
from src import document_processor
from src.context_retriever import ContextRetriever
from src.models.document_chunk import DocumentChunk
from src.models.search_results import RetrievedContext
from src.response_generator import ResponseGenerator


def test_pdf_chunks_keep_original_page_numbers(tmp_path, monkeypatch):
    pdf = tmp_path / "guide.pdf"
    pdf.write_bytes(b"%PDF-1.7")
    pages = [
        SimpleNamespace(extract_text=lambda: "The library opens at nine."),
        SimpleNamespace(extract_text=lambda: ""),
        SimpleNamespace(extract_text=lambda: "Renewals are allowed twice."),
    ]
    monkeypatch.setattr(document_processor, "PdfReader", lambda _: SimpleNamespace(pages=pages))
    chunks = document_processor.DocumentProcessor().process_document(str(pdf))
    assert [chunk.metadata["page_number"] for chunk in chunks] == [1, 3]
    assert chunks[1].content == "Renewals are allowed twice."
    assert chunks[1].source_file == str(pdf)


@pytest.fixture
def retrieved():
    chunks = [
        DocumentChunk(content="The library opens at nine.", source_file="guide.pdf", metadata={"page_number": 1}),
        DocumentChunk(content="Renewals are allowed twice.", source_file="guide.pdf", metadata={"page_number": 3}),
    ]
    text = ContextRetriever(None).format_context(chunks)
    return RetrievedContext(text, chunks, len(text.split()), ["guide.pdf"])


def generator(text):
    provider = SimpleNamespace(model_name="test", generate=lambda *a, **k: text,
                               count_tokens=lambda value: len(value.split()))
    return ResponseGenerator(provider)


def test_only_cited_passage_is_returned_with_clickable_excerpt(retrieved):
    assert "page 3" in retrieved.formatted_context
    result = generator("You may renew twice. [Source 2]").generate_response("How often?", retrieved)
    payload = response_payload(result)
    assert payload["answer_status"] == "cited"
    assert payload["evidence"] == [{
        "label": "Source 2", "source_file": "guide.pdf", "page_number": 3,
        "chunk_index": None, "excerpt": "Renewals are allowed twice.",
    }]


@pytest.mark.parametrize("model_text", ["ABSTAIN", "Unsupported statement", "Wrong [Source 4]", "[Source 1]"])
def test_unsupported_output_abstains_without_false_attribution(retrieved, model_text):
    result = generator(model_text).generate_response("What's the refund amount?", retrieved)
    assert result.answer_status == "insufficient_evidence"
    assert not result.context_used
    assert not result.evidence and not result.sources


def test_truncated_evidence_never_exposes_unseen_excerpt():
    chunk = DocumentChunk(content="Visible first. Secret tail.", source_file="guide.pdf")
    retriever = ContextRetriever(None)
    context, included = retriever._build_context([chunk], len("[Source 1] guide.pdf\nVisible first."))
    assert context.endswith("Visible first.")
    assert included[0].content == "Visible first."
