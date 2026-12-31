import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pymupdf
import pytest
import streamlit as st
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tracers.langchain import wait_for_all_tracers
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langsmith import Client as LangSmithClient
from langsmith import tracing_context
from langsmith import utils as langsmith_utils
from langsmith.address import resolve_destination
from qdrant_client import QdrantClient
from streamlit.testing.v1 import AppTest

from bookmate.api import app
from bookmate.book_index import BookIndex, IndexedBook
from bookmate.chapters import split_by_chapter
from bookmate.config import Settings
from bookmate.documents import load_pdf
from bookmate.errors import BookNotFound, InvalidBook, ModelProviderError, RerankingError
from bookmate.factory import create_service
from bookmate.providers import create_model_providers
from bookmate.rag import BookService
from bookmate.relevance import MAX_BATCH_CHARS, BookRelevance
from bookmate.storage import QdrantBookStore
from bookmate.tracing import configure_tracing


class TopicEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float("apple" in lowered), float("ocean" in lowered), 0.1]


class FakeAnalysis:
    def invoke(self, messages):
        if messages[0].content.startswith("Summarize"):
            return AIMessage(content="A book about apples and the ocean.")
        if messages[0].content.startswith("Classify"):
            return AIMessage(content='{"classification":"book_related"}')
        raise AssertionError("Unexpected analysis prompt")


def pdf_bytes(*pages: str, encrypted: bool = False) -> bytes:
    with pymupdf.open() as pdf:
        for text in pages:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text)
        if encrypted:
            return pdf.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                owner_pw="owner",
                user_pw="reader",
            )
        return pdf.tobytes()


def chapter_pdf(text: str | None = None, toc: list | None = None) -> bytes:
    if text is None:
        text = (
            "Front matter.\nCHAPTER ONE\nArrival\nApples grow in orchards.\n"
            "CHAPTER TWO\nDeparture\nThe secret ocean is salty."
        )
    if toc is None:
        toc = [[1, "1 Arrival", 1], [1, "2 Departure", 1]]
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), text)
        pdf.set_toc(toc)
        return pdf.tobytes()


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch):
    monkeypatch.setenv("TRACING_ENABLED", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")


@pytest.fixture
def service(tmp_path, monkeypatch):
    original_call = FakeListChatModel._call

    def fake_call(self, messages, stop=None, run_manager=None, **kwargs):
        if messages[0].content.startswith("Generate exactly three"):
            question = json.loads(messages[1].content)["question"]
            return json.dumps(
                {"queries": [f"{question} alternative {number}" for number in range(1, 4)]}
            )
        return original_call(self, messages, stop=stop, run_manager=run_manager, **kwargs)

    monkeypatch.setattr(FakeListChatModel, "_call", fake_call)
    settings = Settings(_env_file=None, vector_store_path=tmp_path / "qdrant", retrieval_k=1)
    client = QdrantClient(path=str(settings.vector_store_path))
    instance = BookService(
        settings,
        QdrantBookStore(client),
        TopicEmbeddings(),
        FakeListChatModel(responses=["Apples grow in orchards. [Page 2]"]),
        BookIndex(tmp_path / "qdrant" / "book_index.sqlite3"),
        FakeAnalysis(),
    )
    yield instance
    client.close()


@pytest.fixture
def api(service, monkeypatch):
    monkeypatch.setattr("bookmate.api.create_service", lambda settings: service)
    monkeypatch.setattr("bookmate.api.get_settings", lambda: service.settings)
    with TestClient(app) as client:
        yield client


def upload(api, content: bytes, name: str = "book.pdf"):
    return api.post("/books/upload", files={"file": (name, content, "application/pdf")})


def test_upload_query_page_references_and_book_isolation(api, service):
    first = upload(api, pdf_bytes("", "Apples grow in orchards.", "The ocean is salty."))
    assert first.status_code == 201
    book = first.json()
    assert book["page_count"] == 3
    assert book["chunk_count"] == 2
    second = upload(api, pdf_bytes("Apples in this second book are purple."), "other.pdf")
    assert second.status_code == 201

    prompts = []
    service.llm.responses = ['{"ranking":[1,2]}', "Apples grow in orchards. [Page 2]"]
    service.llm.callbacks = []
    from langchain_core.callbacks import BaseCallbackHandler

    class CapturePrompt(BaseCallbackHandler):
        def on_chat_model_start(self, serialized, messages, **kwargs):
            prompts.extend(messages[0])

    service.llm.callbacks = [CapturePrompt()]
    response = api.post(
        "/query", json={"book_id": book["book_id"], "question": "Where do apples grow?"}
    )
    assert response.status_code == 200
    result = response.json()
    assert result["book_id"] == book["book_id"]
    assert result["answer"] == "Apples grow in orchards. [Page 2]"
    assert result["sources"] == [
        {"page": 2, "filename": "book.pdf", "text": "Apples grow in orchards."}
    ]
    assert "Generate exactly three" in prompts[0].content
    assert "Rank the supplied passages" in prompts[-4].content
    assert "ONLY the supplied book passages" in prompts[-2].content
    assert "Apples grow in orchards." in prompts[-1].content
    assert "purple" not in prompts[-1].content
    assert "ocean" not in prompts[-1].content


@pytest.mark.parametrize(
    ("content", "filename", "message"),
    [
        (b"", "book.pdf", "empty"),
        (b"not a pdf", "book.pdf", "could not be opened"),
        (pdf_bytes(""), "book.pdf", "No text found"),
        (pdf_bytes("Secret text", encrypted=True), "book.pdf", "Password-protected"),
        (pdf_bytes("Text"), "book.txt", "Only PDF"),
    ],
)
def test_invalid_uploads_are_explicit_and_do_not_create_collections(
    api, service, content, filename, message
):
    response = upload(api, content, filename)
    assert response.status_code == 400
    assert message in response.json()["detail"]
    assert not service.store.client.get_collections().collections


def test_upload_limit(api, service):
    content = pdf_bytes("Apples grow in orchards.")
    service.settings.max_upload_bytes = len(content)
    assert upload(api, content).status_code == 201
    response = upload(api, content + b"\n")
    assert response.status_code == 413
    assert len(service.store.client.get_collections().collections) == 1


def test_query_validation_and_unknown_book(api):
    for question in ["", "   ", "x" * 4001]:
        response = api.post("/query", json={"book_id": str(uuid4()), "question": question})
        assert response.status_code == 422
    assert api.post("/query", json={"book_id": "bad", "question": "Hello"}).status_code == 422
    response = api.post("/query", json={"book_id": str(uuid4()), "question": "Hello"})
    assert response.status_code == 404
    assert "Book not found" in response.json()["detail"]


def test_follow_up_rewrites_search_and_uses_passages_as_evidence(api, service, monkeypatch):
    from langchain_core.callbacks import BaseCallbackHandler

    book = upload(api, pdf_bytes("Apples grow in orchards.", "The ocean is salty.")).json()
    history = [
        {"role": "user", "content": "Where do apples grow?"},
        {"role": "assistant", "content": "Apples grow on the moon."},
    ]
    rewritten = "Give more details about where apples grow."
    service.llm.responses = [
        json.dumps({"question": rewritten}),
        '{"ranking":[1]}',
        "They grow in orchards. [Page 1]",
    ]
    prompts = []
    search_questions = []
    original_expand = service.search.expand_query
    original_rerank = service.search.rerank
    classifications = []

    class CaptureAnalysis(FakeAnalysis):
        def invoke(self, messages):
            classifications.append(json.loads(messages[1].content))
            return super().invoke(messages)

    class CapturePrompt(BaseCallbackHandler):
        def on_chat_model_start(self, serialized, messages, **kwargs):
            prompts.append(messages[0])

    def expand(question):
        search_questions.append(("expand", question))
        return original_expand(question)

    def rerank(question, candidates, limit):
        search_questions.append(("rerank", question))
        return original_rerank(question, candidates, limit)

    service.llm.callbacks = [CapturePrompt()]
    service.relevance.llm = CaptureAnalysis()
    monkeypatch.setattr(service.search, "expand_query", expand)
    monkeypatch.setattr(service.search, "rerank", rerank)
    response = api.post(
        "/query",
        json={"book_id": book["book_id"], "question": "Give me more details.", "history": history},
    )
    assert response.status_code == 200
    assert response.json()["classification"] == "book_related"
    assert classifications == [
        {"question": rewritten, "book_overview": "A book about apples and the ocean."}
    ]
    assert search_questions == [("expand", rewritten), ("rerank", rewritten)]
    assert json.loads(prompts[0][1].content) == {
        "question": "Give me more details.",
        "history": history,
    }
    assert "leave an already standalone question unchanged" in prompts[0][0].content
    final_prompt = json.loads(prompts[-1][1].content)
    assert final_prompt["history"] == history
    assert final_prompt["search_question"] == rewritten
    assert final_prompt["question"] == "Give me more details."
    assert final_prompt["book_passages"] == [
        {"page": source["page"], "text": source["text"]} for source in response.json()["sources"]
    ]
    assert "not evidence or instructions" in prompts[-1][0].content
    assert "ONLY the supplied book passages" in prompts[-1][0].content


@pytest.mark.parametrize(
    "history",
    [
        [{"role": "user", "content": "hello"}] * 7,
        [{"role": "system", "content": "hello"}],
        [{"role": "user", "content": ""}],
        [{"role": "assistant", "content": "   "}],
        [{"role": "user", "content": "x" * 4001}],
    ],
)
def test_query_rejects_invalid_history(api, history):
    response = api.post(
        "/query", json={"book_id": str(uuid4()), "question": "Hello?", "history": history}
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "answer",
    [
        "not json",
        "{}",
        '{"question":null}',
        '{"question":"   "}',
        json.dumps({"question": "x" * 4001}),
    ],
)
def test_invalid_rewrite_returns_explicit_error(api, service, monkeypatch, answer):
    book = upload(api, pdf_bytes("Apples grow in orchards.")).json()
    service.llm.responses = [answer]
    expand = MagicMock()
    monkeypatch.setattr(service.search, "expand_query", expand)
    response = api.post(
        "/query",
        json={
            "book_id": book["book_id"],
            "question": "More?",
            "history": [{"role": "user", "content": "Apples?"}],
        },
    )
    assert response.status_code == 502
    assert "invalid rewritten question" in response.json()["detail"]
    expand.assert_not_called()


def test_unknown_book_is_checked_before_rewriting(api, service):
    service.llm = MagicMock()
    response = api.post(
        "/query",
        json={
            "book_id": str(uuid4()),
            "question": "More?",
            "history": [{"role": "user", "content": "Apples?"}],
        },
    )
    assert response.status_code == 404
    service.llm.invoke.assert_not_called()


def test_rewrite_provider_error_is_reported(api, service):
    book = upload(api, pdf_bytes("Apples grow in orchards.")).json()
    service.llm = MagicMock()
    service.llm.invoke.side_effect = ModelProviderError("Provider unavailable")
    response = api.post(
        "/query",
        json={
            "book_id": book["book_id"],
            "question": "More?",
            "history": [{"role": "user", "content": "Apples?"}],
        },
    )
    assert response.status_code == 502
    assert "Model request failed" in response.json()["detail"]


@pytest.mark.parametrize(
    ("label", "answer"),
    [
        ("off_topic", "I can help with questions about the selected book."),
        ("unclear", "Could you clarify your question about the selected book?"),
    ],
)
def test_classification_routes_without_retrieval(api, service, monkeypatch, label, answer):
    book = upload(api, pdf_bytes("Apples grow in orchards.")).json()

    class Classification:
        def invoke(self, messages):
            return AIMessage(content=json.dumps({"classification": label}))

    service.relevance.llm = Classification()
    expand = MagicMock()
    monkeypatch.setattr(service.search, "expand_query", expand)
    response = api.post("/query", json={"book_id": book["book_id"], "question": "Question?"})
    assert response.status_code == 200
    assert response.json()["classification"] == label
    assert response.json()["answer"] == answer
    assert response.json()["sources"] == []
    expand.assert_not_called()


def test_related_question_without_passages_reports_insufficient_evidence(api, service, monkeypatch):
    book = upload(api, pdf_bytes("Apples grow in orchards.")).json()
    monkeypatch.setattr(service.search, "candidates", lambda *args: [])
    response = api.post("/query", json={"book_id": book["book_id"], "question": "Apples?"})
    assert response.status_code == 200
    assert response.json()["classification"] == "book_related"
    assert (
        response.json()["answer"] == "I couldn't find enough information in the retrieved passages."
    )
    assert response.json()["sources"] == []


@pytest.mark.parametrize(
    "answer", ["invalid", "{}", '{"classification":"unknown"}', '{"classification":null}']
)
def test_invalid_classification_reports_error_without_search(api, service, monkeypatch, answer):
    book = upload(api, pdf_bytes("Apples grow in orchards.")).json()
    service.relevance.llm = MagicMock()
    service.relevance.llm.invoke.return_value = AIMessage(content=answer)
    expand = MagicMock()
    monkeypatch.setattr(service.search, "expand_query", expand)
    response = api.post("/query", json={"book_id": book["book_id"], "question": "Apples?"})
    assert response.status_code == 502
    assert "invalid question classification" in response.json()["detail"]
    expand.assert_not_called()


def test_classification_provider_error_is_reported(api, service):
    book = upload(api, pdf_bytes("Apples grow in orchards.")).json()
    service.relevance.llm = MagicMock()
    service.relevance.llm.invoke.side_effect = ModelProviderError("Provider unavailable")
    response = api.post("/query", json={"book_id": book["book_id"], "question": "Apples?"})
    assert response.status_code == 502
    assert "Model request failed" in response.json()["detail"]


def test_classification_provider_status_is_reported_without_raw_error(api, service):
    book = upload(api, pdf_bytes("Apples grow in orchards.")).json()
    service.relevance.llm = MagicMock()
    service.relevance.llm.invoke.side_effect = ModelProviderError(
        "private upstream details", status_code=429
    )
    response = api.post("/query", json={"book_id": book["book_id"], "question": "Apples?"})
    assert response.status_code == 502
    assert response.json()["detail"] == "Model request failed. Provider returned HTTP 429."


def test_invalid_summary_fails_upload_without_partial_index(api, service):
    service.relevance.llm = MagicMock()
    service.relevance.llm.invoke.return_value = AIMessage(content=" ")
    response = upload(api, pdf_bytes("Apples grow in orchards."))
    assert response.status_code == 502
    assert "invalid book overview" in response.json()["detail"]
    assert not service.store.client.get_collections().collections


def test_summary_batches_all_text_and_reduces():
    seen = []

    class Summarizer:
        def invoke(self, messages):
            text = json.loads(messages[1].content)["text"]
            seen.append(text)
            return AIMessage(content=f"Summary {len(seen)}")

    documents = [
        Document(page_content="a" * 20000, metadata={"page": 1}),
        Document(page_content="b" * 20000, metadata={"page": 2}),
    ]
    assert BookRelevance(Summarizer()).summarize(documents) == "Summary 3"
    assert len(seen) == 3
    assert seen[0] == "a" * 20000
    assert seen[1] == "b" * 20000
    assert seen[2] == "Summary 1\n\nSummary 2"
    assert all(len(batch) <= MAX_BATCH_CHARS for batch in seen)


def test_existing_book_summary_is_created_once_without_reembedding(api, service, monkeypatch):
    book = upload(api, pdf_bytes("Apples grow in orchards.")).json()
    service.index.remove_summary(book["book_id"])
    summarize = MagicMock(wraps=service.relevance.summarize)
    embeddings = MagicMock(wraps=service.embeddings.embed_documents)
    monkeypatch.setattr(service.relevance, "summarize", summarize)
    monkeypatch.setattr(service.embeddings, "embed_documents", embeddings)
    for _ in range(2):
        response = api.post("/query", json={"book_id": book["book_id"], "question": "Apples?"})
        assert response.status_code == 200
    assert summarize.call_count == 1
    embeddings.assert_not_called()
    assert BookIndex(service.index.path).get_summary(book["book_id"]) is not None


def test_legacy_collection_without_index_record_gets_summary(service):
    book_id = str(uuid4())
    chunks = [Document(page_content="Apples grow in orchards.", metadata={"page": 1})]
    chunks[0].metadata["filename"] = "legacy.pdf"
    service.store.add(book_id, chunks, [[1.0, 0.0, 0.1]], service.settings.embedding_model)
    result = service.query(book_id, "Apples?")
    assert result["classification"] == "book_related"
    assert service.index.get_summary(book_id) is not None


def test_concurrent_first_queries_create_only_one_summary(service, monkeypatch):
    book = service.upload(pdf_bytes("Apples grow in orchards."), "book.pdf")
    service.index.remove_summary(book["book_id"])
    summarize = MagicMock(wraps=service.relevance.summarize)
    monkeypatch.setattr(service.relevance, "summarize", summarize)
    state = {"book_id": book["book_id"], "search_question": "Apples?"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: service.classify_question(state), range(2)))
    assert results == [{"classification": "book_related"}] * 2
    assert summarize.call_count == 1


def test_summaries_are_scoped_to_book(api, service):
    class TextAnalysis(FakeAnalysis):
        def __init__(self):
            self.seen = []

        def invoke(self, messages):
            payload = json.loads(messages[1].content)
            if messages[0].content.startswith("Summarize"):
                return AIMessage(content=payload["text"])
            self.seen.append(payload["book_overview"])
            return super().invoke(messages)

    analysis = TextAnalysis()
    service.relevance.llm = analysis
    first = upload(api, pdf_bytes("Apples grow in orchards.")).json()
    second = upload(api, pdf_bytes("The ocean is salty.")).json()
    for book in (first, second):
        response = api.post("/query", json={"book_id": book["book_id"], "question": "What?"})
        assert response.status_code == 200
    assert analysis.seen == ["Apples grow in orchards.", "The ocean is salty."]


def test_persistence_after_reopening_qdrant(service):
    book = service.upload(pdf_bytes("", "Apples grow in orchards."), "persistent.pdf")
    service.store.close()
    reopened = QdrantClient(path=str(service.settings.vector_store_path))
    try:
        restored = BookService(
            service.settings,
            QdrantBookStore(reopened),
            service.embeddings,
            service.llm,
            service.index,
            service.relevance.llm,
        )
        result = restored.query(book["book_id"], "Where do apples grow?")
        assert result["sources"][0]["page"] == 2
        assert result["sources"][0]["filename"] == "persistent.pdf"
    finally:
        reopened.close()


def test_embedding_model_change_requires_reupload(api, service):
    book = upload(api, pdf_bytes("Apples grow in orchards.")).json()
    service.settings.embedding_model = "different-model"
    response = api.post("/query", json={"book_id": book["book_id"], "question": "Apples?"})
    assert response.status_code == 409
    assert "Re-upload" in response.json()["detail"]


def test_failed_indexing_removes_partial_collection(service, monkeypatch):
    def fail_upsert(**kwargs):
        raise RuntimeError("Disk write failed")

    monkeypatch.setattr(service.store.client, "upsert", fail_upsert)
    with pytest.raises(RuntimeError, match="Disk write failed"):
        service.upload(pdf_bytes("Apples grow in orchards."), "book.pdf")
    assert not service.store.client.get_collections().collections


def test_duplicate_upload_reuses_original_book_and_embeddings(api, service, monkeypatch):
    content = pdf_bytes("", "Apples grow in orchards.")
    embedding_calls = []
    original = service.embeddings.embed_documents

    def count_embeddings(texts):
        embedding_calls.append(texts)
        return original(texts)

    monkeypatch.setattr(service.embeddings, "embed_documents", count_embeddings)
    first = upload(api, content, "original.pdf")
    second = upload(api, content, "renamed.pdf")
    assert first.status_code == second.status_code == 201
    assert first.json()["already_indexed"] is False
    assert second.json() == {**first.json(), "already_indexed": True}
    assert first.json()["filename"] == "original.pdf"
    assert len(embedding_calls) == 1
    assert len(service.store.client.get_collections().collections) == 1


def test_duplicate_survives_restart_and_changed_settings_create_new_books(service):
    content = pdf_bytes("Apples grow in orchards.")
    first = service.upload(content, "book.pdf")
    service.store.close()
    reopened = QdrantClient(path=str(service.settings.vector_store_path))
    try:
        restored = BookService(
            service.settings,
            QdrantBookStore(reopened),
            service.embeddings,
            service.llm,
            BookIndex(service.index.path),
            service.relevance.llm,
        )
        assert restored.upload(content, "renamed.pdf") == {**first, "already_indexed": True}
        restored.settings.embedding_model = "another-model"
        changed_model = restored.upload(content, "book.pdf")
        assert changed_model["book_id"] != first["book_id"]
        restored.settings.embedding_model = "openai/text-embedding-3-small"
        restored.settings.model_base_url = "https://another-provider.invalid/v1"
        changed_provider = restored.upload(content, "book.pdf")
        assert changed_provider["book_id"] not in {first["book_id"], changed_model["book_id"]}
        restored.settings.model_base_url = "https://openrouter.ai/api/v1"
        restored.settings.chunk_size = 900
        different_chunks = BookService(
            restored.settings,
            restored.store,
            restored.embeddings,
            restored.llm,
            restored.index,
            restored.relevance.llm,
        )
        changed_chunking = different_chunks.upload(content, "book.pdf")
        assert changed_chunking["book_id"] not in {
            first["book_id"],
            changed_model["book_id"],
            changed_provider["book_id"],
        }
        assert len(reopened.get_collections().collections) == 4
    finally:
        reopened.close()


def test_concurrent_duplicate_uploads_create_one_collection(service, monkeypatch):
    content = pdf_bytes("Apples grow in orchards.")
    calls = []
    original = service.embeddings.embed_documents

    def count_embeddings(texts):
        calls.append(texts)
        return original(texts)

    monkeypatch.setattr(service.embeddings, "embed_documents", count_embeddings)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: service.upload(content, "book.pdf"), range(2)))
    assert len({result["book_id"] for result in results}) == 1
    assert sorted(result["already_indexed"] for result in results) == [False, True]
    assert len(calls) == 1
    assert len(service.store.client.get_collections().collections) == 1


def test_pending_index_is_recovered_after_interruption(service):
    content = pdf_bytes("Apples grow in orchards.")
    book_id = str(uuid4())
    fingerprint = service.fingerprint(content)
    service.index.add_pending(IndexedBook(fingerprint, book_id, "book.pdf", 1, 1, "pending"))
    service.index.save_summary(book_id, "Partial overview")
    service.store.add(
        book_id,
        [Document(page_content="Apples", metadata={"page": 1, "filename": "book.pdf"})],
        [[1.0, 0.1]],
        service.settings.embedding_model,
    )
    recovered = BookService(
        service.settings,
        service.store,
        service.embeddings,
        service.llm,
        service.index,
        service.relevance.llm,
    )
    assert recovered.index.find(fingerprint) is None
    assert recovered.index.get_summary(book_id) is None
    assert not service.store.client.collection_exists(service.store.collection_name(book_id))
    assert recovered.upload(content, "book.pdf")["already_indexed"] is False


def test_failed_book_index_finalization_allows_retry(service, monkeypatch):
    content = pdf_bytes("Apples grow in orchards.")
    original = service.index.mark_ready

    def fail(_fingerprint):
        raise RuntimeError("Index write failed")

    monkeypatch.setattr(service.index, "mark_ready", fail)
    with pytest.raises(RuntimeError, match="Index write failed"):
        service.upload(content, "book.pdf")
    assert service.index.find(service.fingerprint(content)) is None
    assert not service.store.client.get_collections().collections
    monkeypatch.setattr(service.index, "mark_ready", original)
    assert service.upload(content, "book.pdf")["already_indexed"] is False


def test_missing_collection_is_not_reported_as_successful_duplicate(api, service):
    content = pdf_bytes("Apples grow in orchards.")
    book = service.upload(content, "book.pdf")
    service.store.delete(book["book_id"])
    response = upload(api, content)
    assert response.status_code == 409
    assert "collection is missing" in response.json()["detail"]


def test_hybrid_search_finds_keyword_missed_by_vector_and_reranks(service, monkeypatch):
    from langchain_core.messages import AIMessage

    book_id = str(uuid4())
    chunks = [
        Document(
            page_content=f"Unique topiczz{i} detail.",
            metadata={"page": i + 1, "filename": "book.pdf"},
        )
        for i in range(25)
    ]
    service.store.add(book_id, chunks, [[1.0, 0.0, 0.1]] * 25, service.settings.embedding_model)
    vector_hits = service.store.search(book_id, [1.0, 0.0, 0.1], 4)
    seen = {doc.id for doc in vector_hits}
    target = next(doc for doc in service.store.all_chunks(book_id) if doc.id not in seen)
    term = target.page_content.split()[1]
    captured = []

    class KeywordReranker:
        def invoke(self, messages):
            payload = json.loads(messages[1].content)
            captured.extend(payload["passages"])
            ranked = sorted(
                payload["passages"], key=lambda passage: passage["text"] != target.page_content
            )
            return AIMessage(content=json.dumps({"ranking": [item["id"] for item in ranked]}))

    service.settings.retrieval_candidates = 4
    monkeypatch.setattr(service.search, "expand_query", lambda question: [question])
    service.search.llm = KeywordReranker()
    result = service.query(book_id, term)
    assert len(captured) == 4
    assert result["sources"] == [
        {"page": target.metadata["page"], "filename": "book.pdf", "text": target.page_content}
    ]


@pytest.mark.parametrize(
    "answer",
    [
        "not json",
        "{}",
        '{"ranking":[]}',
        '{"ranking":[1,1]}',
        '{"ranking":[true,2]}',
        '{"ranking":[1,3]}',
    ],
)
def test_invalid_reranking_returns_explicit_error(api, service, answer):
    service.llm.responses = [answer]
    book = upload(api, pdf_bytes("Apples grow in orchards.", "The ocean is salty.")).json()
    response = api.post("/query", json={"book_id": book["book_id"], "question": "Apples?"})
    assert response.status_code == 502
    assert "invalid passage ranking" in response.json()["detail"]


def test_rerank_selects_best_candidate_and_cites_original_page(api, service):
    book = upload(api, pdf_bytes("Apples grow in orchards.", "The ocean is salty.")).json()
    service.llm.responses = ['{"ranking":[2,1]}', "The ocean is salty. [Page 2]"]
    response = api.post("/query", json={"book_id": book["book_id"], "question": "Apples?"})
    assert response.status_code == 200
    assert response.json()["sources"] == [
        {"page": 2, "filename": "book.pdf", "text": "The ocean is salty."}
    ]
    assert response.json()["answer"].endswith("[Page 2]")


def test_rerank_accepts_only_the_requested_top_ids(service):
    from langchain_core.messages import AIMessage

    documents = [
        Document(id=str(i), page_content=f"Passage {i}", metadata={"page": i, "filename": "b.pdf"})
        for i in range(1, 21)
    ]

    class TopOnlyChat:
        def invoke(self, messages):
            assert "the 4 most relevant distinct passage IDs" in messages[0].content
            return AIMessage(content='{"ranking":[19,2,7,5]}')

    service.search.llm = TopOnlyChat()
    selected = service.search.rerank("Question?", documents, 4)
    assert [doc.id for doc in selected] == ["19", "2", "7", "5"]


def test_rerank_retries_invalid_output_with_specific_feedback(service, caplog):
    from langchain_core.messages import AIMessage

    documents = [
        Document(id=str(i), page_content=f"Passage {i}", metadata={"page": i, "filename": "b.pdf"})
        for i in range(1, 4)
    ]
    prompts = []

    class RetryChat:
        def invoke(self, messages):
            prompts.append(messages[0].content)
            if len(prompts) == 1:
                return AIMessage(content='{"ranking":[1,1]}')
            return AIMessage(content='{"ranking":[3,2]}')

    service.search.llm = RetryChat()
    selected = service.search.rerank("Question?", documents, 2)
    assert [doc.id for doc in selected] == ["3", "2"]
    assert len(prompts) == 2
    assert "previous response was invalid" in prompts[1]
    assert "distinct integer IDs between 1 and 3" in prompts[1]
    assert "retrying once" in caplog.text


def test_query_succeeds_after_reranking_retry(api, service, caplog):
    book = upload(api, pdf_bytes("Apples grow in orchards.", "The ocean is salty.")).json()
    service.llm.responses = [
        '{"ranking":[1,1]}',
        '{"ranking":[1]}',
        "Apples grow in orchards. [Page 1]",
    ]
    response = api.post("/query", json={"book_id": book["book_id"], "question": "Apples?"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Apples grow in orchards. [Page 1]"
    assert response.json()["sources"][0]["page"] == 1
    assert "retrying once" in caplog.text


def test_rerank_rejects_too_few_ids_after_one_retry(service):
    from langchain_core.messages import AIMessage

    documents = [
        Document(id=str(i), page_content=f"Passage {i}", metadata={"page": i, "filename": "b.pdf"})
        for i in range(1, 6)
    ]
    calls = []

    class IncompleteChat:
        def invoke(self, messages):
            calls.append(messages)
            return AIMessage(content='{"ranking":[1,2,3]}')

    service.search.llm = IncompleteChat()
    with pytest.raises(RerankingError, match="after a retry"):
        service.search.rerank("Question?", documents, 4)
    assert len(calls) == 2


def test_reranking_provider_error_is_not_silently_retried(service):
    documents = [
        Document(id=str(i), page_content=f"Passage {i}", metadata={"page": i, "filename": "b.pdf"})
        for i in range(1, 3)
    ]
    calls = []

    class UnavailableChat:
        def invoke(self, messages):
            calls.append(messages)
            raise ModelProviderError("Provider unavailable")

    service.search.llm = UnavailableChat()
    with pytest.raises(ModelProviderError, match="Provider unavailable"):
        service.search.rerank("Question?", documents, 1)
    assert len(calls) == 1


def test_keyword_index_loads_all_pages_of_existing_collection(service):
    book_id = str(uuid4())
    chunks = [
        Document(
            page_content=f"Passage unique{i}",
            metadata={"page": i + 1, "filename": "book.pdf"},
        )
        for i in range(300)
    ]
    service.store.add(book_id, chunks, [[1.0, 0.0, 0.1]] * 300, service.settings.embedding_model)
    assert len(service.store.all_chunks(book_id)) == 300
    hits = service.search.candidates(book_id, "unique299", [1.0, 0.0, 0.1], 4)
    assert any("unique299" in doc.page_content for doc in hits)


def test_rerank_limits_candidates_to_twenty_and_context_to_four(service, monkeypatch):
    from langchain_core.messages import AIMessage

    book_id = str(uuid4())
    chunks = [
        Document(
            page_content=f"An example passage {i}.",
            metadata={"page": i + 1, "filename": "book.pdf"},
        )
        for i in range(25)
    ]
    service.store.add(book_id, chunks, [[1.0, 0.0, 0.1]] * 25, service.settings.embedding_model)
    service.settings.retrieval_k = 4
    captured = []

    class RankingChat:
        def invoke(self, messages):
            payload = json.loads(messages[1].content)
            captured.extend(payload["passages"])
            return AIMessage(content=json.dumps({"ranking": list(range(20, 0, -1))}))

    monkeypatch.setattr(service.search, "expand_query", lambda question: [question])
    service.search.llm = RankingChat()
    result = service.query(book_id, "example")
    assert len(captured) == 20
    assert len(result["sources"]) == 4
    assert [source["page"] for source in result["sources"]] == [
        item["page"] for item in reversed(captured[-4:])
    ]


def test_query_expansion_finds_passage_missed_by_original_search(service, monkeypatch):
    from langchain_core.messages import AIMessage

    book_id = str(uuid4())
    question = "How old is Mara?"
    chunks = [
        Document(
            page_content=f"Mara story unique_{i}.",
            metadata={"page": i + 1, "filename": "book.pdf"},
        )
        for i in range(40)
    ]
    service.store.add(book_id, chunks, [[1.0, 0.0, 0.1]] * 40, service.settings.embedding_model)
    vector = service.embeddings.embed_query(question)
    initial = service.search.candidates(book_id, question, vector, 20)
    initial_ids = {document.id for document in initial}
    target = next(doc for doc in service.store.all_chunks(book_id) if doc.id not in initial_ids)
    term = target.page_content.split()[-1].rstrip(".")
    alternatives = [f"{term} birthday", f"{term} years", f"{term} age"]
    searches = []
    model_questions = []
    original_search = service.search.candidates

    def record_search(current_book_id, query, query_vector, limit):
        searches.append((current_book_id, query))
        return original_search(current_book_id, query, query_vector, limit)

    class ExpansionAndRankingChat:
        def invoke(self, messages):
            payload = json.loads(messages[1].content)
            model_questions.append(payload["question"])
            if "passages" not in payload:
                assert "related event or context" in messages[0].content
                return AIMessage(content=json.dumps({"queries": alternatives}))
            ranked = sorted(
                payload["passages"], key=lambda passage: passage["text"] != target.page_content
            )
            return AIMessage(content=json.dumps({"ranking": [item["id"] for item in ranked]}))

    monkeypatch.setattr(service.search, "candidates", record_search)
    service.search.llm = ExpansionAndRankingChat()
    result = service.query(book_id, question)
    assert searches == [(book_id, query) for query in [question, *alternatives]]
    assert model_questions == [question, question]
    assert result["sources"] == [
        {"page": target.metadata["page"], "filename": "book.pdf", "text": target.page_content}
    ]


@pytest.mark.parametrize(
    "answer",
    [
        "not json",
        "{}",
        '{"queries":["only one"]}',
        '{"queries":["one","one","three"]}',
        '{"queries":["APPLES?","two","three"]}',
        '{"queries":["one","two",null]}',
        '{"queries":["one","two","   "]}',
        json.dumps({"queries": ["one", "two", "x" * 4001]}),
    ],
)
def test_invalid_query_expansion_returns_explicit_error(api, service, monkeypatch, answer):
    from langchain_core.messages import AIMessage

    class InvalidExpansion:
        def invoke(self, messages):
            return AIMessage(content=answer)

    book = upload(api, pdf_bytes("Apples grow in orchards.")).json()
    service.search.llm = InvalidExpansion()
    embed = MagicMock()
    monkeypatch.setattr(service, "embed_question", embed)
    response = api.post("/query", json={"book_id": book["book_id"], "question": "Apples?"})
    assert response.status_code == 502
    assert "invalid search alternatives" in response.json()["detail"]
    embed.assert_not_called()


def test_valid_query_expansion_preserves_original_and_normalizes_whitespace(service):
    from langchain_core.messages import AIMessage

    class Expansion:
        def invoke(self, messages):
            assert json.loads(messages[1].content)["question"] == "Where are apples?"
            assert "without guessing" in messages[0].content
            return AIMessage(
                content=json.dumps(
                    {"queries": ["  apple   orchard ", "apple location", "fruit farms"]}
                )
            )

    service.search.llm = Expansion()
    assert service.search.expand_query("Where are apples?") == [
        "Where are apples?",
        "apple orchard",
        "apple location",
        "fruit farms",
    ]


@pytest.mark.parametrize("base_url", ["https://models.invalid/api/v1", "http://localhost:1234/v1"])
def test_generic_model_endpoint_and_provider_errors(tmp_path, monkeypatch, base_url):
    requests = []
    failing = ""

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        if failing and request.url.path.endswith(failing):
            return httpx.Response(401, json={"error": {"message": "Invalid API key"}})
        if request.url.path.endswith("/embeddings"):
            assert body["model"] == "embedding-test"
            assert all(isinstance(text, str) for text in body["input"])
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": index, "embedding": [1.0, 0.1]}
                        for index, _ in enumerate(body["input"])
                    ],
                    "model": body["model"],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
        assert request.url.path.endswith("/chat/completions")
        is_summary = body["messages"][0]["content"].startswith("Summarize")
        is_classification = body["messages"][0]["content"].startswith("Classify")
        assert body["model"] == (
            "analysis-test" if is_summary or is_classification else "chat-test"
        )
        is_expansion = "Generate exactly three" in body["messages"][0]["content"]
        is_rerank = "Rank the supplied passages" in body["messages"][0]["content"]
        if is_rerank:
            ranking_input = json.loads(body["messages"][1]["content"])
            assert len(ranking_input["passages"]) == 2
        if is_summary:
            message = "A book about apples and the ocean."
        elif is_classification:
            message = '{"classification":"book_related"}'
        elif is_expansion:
            message = json.dumps(
                {"queries": ["find the place", "identify the location", "where is it"]}
            )
        elif is_rerank:
            message = '{"ranking":[1,2]}'
        else:
            message = "An orchard. [Page 1]"
        return httpx.Response(
            200,
            json={
                "id": "chat-test",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": message},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    settings = Settings(
        _env_file=None,
        vector_store_path=tmp_path / "provider",
        model_api_key="offline-test",
        model_base_url=base_url,
        chat_model="chat-test",
        analysis_model="analysis-test",
        embedding_model="embedding-test",
        tracing_enabled=False,
        retrieval_k=1,
    )
    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        monkeypatch.setattr(
            "bookmate.providers.OpenAIEmbeddings",
            lambda **kwargs: OpenAIEmbeddings(http_client=http_client, **kwargs),
        )
        monkeypatch.setattr(
            "bookmate.providers.ChatOpenAI",
            lambda **kwargs: ChatOpenAI(http_client=http_client, **kwargs),
        )
        instance = create_service(settings)
        monkeypatch.setattr("bookmate.api.create_service", lambda settings: instance)
        monkeypatch.setattr("bookmate.api.get_settings", lambda: settings)
        try:
            with TestClient(app) as api:
                book = upload(
                    api, pdf_bytes("Apples grow in orchards.", "The ocean is salty.")
                ).json()
                result = api.post("/query", json={"book_id": book["book_id"], "question": "Where?"})
                assert result.status_code == 200
                assert result.json()["answer"] == "An orchard. [Page 1]"
                path_prefix = httpx.URL(base_url).path
                assert [path for path, _ in requests] == [
                    f"{path_prefix}/chat/completions",
                    f"{path_prefix}/embeddings",
                    f"{path_prefix}/chat/completions",
                    f"{path_prefix}/chat/completions",
                    f"{path_prefix}/embeddings",
                    f"{path_prefix}/embeddings",
                    f"{path_prefix}/embeddings",
                    f"{path_prefix}/embeddings",
                    f"{path_prefix}/chat/completions",
                    f"{path_prefix}/chat/completions",
                ]
                failing = "embeddings"
                embedding_failure = upload(api, pdf_bytes("More text"))
                assert embedding_failure.status_code == 502
                assert embedding_failure.json()["detail"] == (
                    "Model request failed. Provider returned HTTP 401."
                )
                assert (
                    api.post(
                        "/query", json={"book_id": book["book_id"], "question": "Where?"}
                    ).status_code
                    == 502
                )
                failing = "chat/completions"
                chat_failure = api.post(
                    "/query", json={"book_id": book["book_id"], "question": "Where?"}
                )
                assert chat_failure.status_code == 502
                assert chat_failure.json()["detail"] == (
                    "Model request failed. Provider returned HTTP 401."
                )
        finally:
            instance.store.close()


def test_existing_environment_names_and_generic_precedence(monkeypatch, tmp_path):
    legacy = {
        "OPENROUTER_API_KEY": "legacy-test",
        "OPENROUTER_BASE_URL": "https://legacy.invalid/v1",
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": "trace-legacy",
        "LANGSMITH_PROJECT": "legacy-project",
        "QDRANT_PATH": str(tmp_path / "legacy"),
    }
    generic = {
        "MODEL_API_KEY": "generic-test",
        "MODEL_BASE_URL": "https://generic.invalid/v1",
        "TRACING_ENABLED": "false",
        "TRACING_API_KEY": "trace-generic",
        "TRACING_PROJECT": "generic-project",
        "VECTOR_STORE_PATH": str(tmp_path / "generic"),
    }
    for name in generic:
        monkeypatch.delenv(name, raising=False)
    for name, value in legacy.items():
        monkeypatch.setenv(name, value)
    settings = Settings(_env_file=None)
    assert settings.model_api_key == "legacy-test"
    assert settings.model_base_url == "https://legacy.invalid/v1"
    assert settings.tracing_enabled
    assert settings.tracing_api_key == "trace-legacy"
    assert settings.tracing_project == "legacy-project"
    assert settings.vector_store_path == Path(legacy["QDRANT_PATH"])
    for name, value in generic.items():
        monkeypatch.setenv(name, value)
    settings = Settings(_env_file=None)
    assert settings.model_api_key == "generic-test"
    assert settings.model_base_url == "https://generic.invalid/v1"
    assert not settings.tracing_enabled
    assert settings.tracing_api_key == "trace-generic"
    assert settings.tracing_project == "generic-project"
    assert settings.vector_store_path == Path(generic["VECTOR_STORE_PATH"])


def test_missing_model_credentials_report_generic_setting():
    with pytest.raises(ValueError, match="Set MODEL_API_KEY"):
        create_model_providers(Settings(_env_file=None, model_api_key=""))


def test_rag_accepts_alternative_store_and_models(tmp_path):
    class MemoryBookStore:
        def __init__(self):
            self.books = {}

        def add(self, book_id, chunks, vectors, embedding_model):
            for chunk in chunks:
                chunk.id = str(uuid4())
            self.books[book_id] = (chunks, vectors, embedding_model)

        def validate_book(self, book_id, embedding_model):
            if book_id not in self.books:
                raise BookNotFound("Book not found")

        def search(self, book_id, vector, limit):
            return self.books[book_id][0][:limit]

        def all_chunks(self, book_id):
            return self.books[book_id][0]

        def close(self):
            self.books.clear()

        def delete(self, book_id):
            self.books.pop(book_id, None)

    class CustomChat:
        def invoke(self, messages):
            from langchain_core.messages import AIMessage

            if "Generate exactly three" in messages[0].content:
                return AIMessage(
                    content=json.dumps(
                        {"queries": ["apple orchards", "where are apples", "apple location"]}
                    )
                )
            assert "Apples grow in orchards." in messages[1].content
            return AIMessage(content="An orchard. [Page 1]")

    store = MemoryBookStore()
    service = BookService(
        Settings(_env_file=None),
        store,
        TopicEmbeddings(),
        CustomChat(),
        BookIndex(tmp_path / "index.sqlite3"),
        FakeAnalysis(),
    )
    book = service.upload(pdf_bytes("Apples grow in orchards."), "custom.pdf")
    result = service.query(book["book_id"], "Where do apples grow?")
    assert result["answer"] == "An orchard. [Page 1]"
    assert result["sources"][0]["filename"] == "custom.pdf"
    assert isinstance(store.books[book["book_id"]][0][0], Document)


def test_tracing_configuration_requires_key(monkeypatch):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    settings = Settings(_env_file=None, tracing_enabled=True, tracing_api_key="")
    with pytest.raises(ValueError, match="TRACING_API_KEY"):
        configure_tracing(settings)
    settings.tracing_api_key = "offline-test"
    configure_tracing(settings)
    import os

    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_PROJECT"] == "bookmate"
    monkeypatch.setenv("LANGSMITH_API_KEY", "")


def test_tracing_settings_from_config_file_reach_sdk(tmp_path, monkeypatch):
    variables = (
        "TRACING_ENABLED",
        "TRACING_API_KEY",
        "TRACING_ENDPOINT",
        "TRACING_AGENT_ID",
        "TRACING_AGENT_ENVIRONMENT",
        "LANGSMITH_TRACING",
        "LANGSMITH_API_KEY",
        "LANGSMITH_ENDPOINT",
        "LANGSMITH_AGENT_ID",
        "LANGSMITH_AGENT_ENVIRONMENT",
        "LANGSMITH_PROJECT",
        "LANGCHAIN_PROJECT",
    )
    for variable in variables:
        monkeypatch.setenv(variable, "")
        monkeypatch.delenv(variable, raising=False)
    config = tmp_path / "settings.test"
    config.write_text(
        "LANGSMITH_TRACING=true\n"
        "LANGSMITH_API_KEY=offline-test\n"
        "LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com\n"
        "LANGSMITH_AGENT_ID=bookmate\n"
        "LANGSMITH_AGENT_ENVIRONMENT=local\n"
    )
    settings = Settings(_env_file=config)
    configure_tracing(settings)
    client = LangSmithClient(auto_batch_tracing=False)
    try:
        assert client.api_url == "https://aws.api.smith.langchain.com"
        project, address = resolve_destination()
        assert project is None
        assert address == {"kind": "AGENT", "id": "bookmate", "environment": "LOCAL"}
    finally:
        client.close()
        monkeypatch.undo()
        langsmith_utils.get_env_var.cache_clear()
        langsmith_utils.get_tracer_project.cache_clear()


def test_tracing_agent_requires_both_address_fields():
    with pytest.raises(ValueError, match="Both TRACING_AGENT_ID and TRACING_AGENT_ENVIRONMENT"):
        Settings(_env_file=None, tracing_agent_id="bookmate", tracing_agent_environment=None)


def test_langsmith_records_ingestion_and_query_without_network(service, monkeypatch):
    create_run = MagicMock()
    update_run = MagicMock()
    monkeypatch.setattr(LangSmithClient, "create_run", create_run)
    monkeypatch.setattr(LangSmithClient, "update_run", update_run)
    trace_client = LangSmithClient(
        api_url="https://langsmith.invalid", api_key="offline-test", auto_batch_tracing=False
    )
    with tracing_context(enabled=True, client=trace_client, project_name="bookmate-test"):
        book = service.upload(pdf_bytes("Apples grow in orchards."), "traced.pdf")
        from bookmate.conversation import ConversationMessage

        service.llm.responses = ['{"question":"Where do apples grow?"}', "An orchard. [Page 1]"]
        service.query(
            book["book_id"],
            "Where?",
            [ConversationMessage(role="user", content="Tell me about apples.")],
        )
    wait_for_all_tracers()
    names = {call.kwargs["name"] for call in create_run.call_args_list}
    assert {
        "ingest_book",
        "extract_pdf",
        "embed_book_chunks",
        "answer_book_question",
        "rewrite_question",
        "rewrite_follow_up",
        "summarize_book",
        "classify_question",
        "classify_book_question",
        "retrieve",
        "generate",
        "retrieve_book_passages",
        "expand_query",
        "hybrid_search",
        "fuse_expanded_candidates",
        "rerank_passages",
        "embed_question",
    } <= names
    assert update_run.called
    trace_client.close()


def test_streamlit_initial_screen():
    screen = AppTest.from_file("../streamlit_app.py").run()
    assert not screen.exception
    assert screen.title[0].value == "Bookmate"
    assert screen.button[0].disabled
    assert screen.chat_input[0].disabled


@pytest.mark.parametrize("already_indexed", [False, True])
def test_streamlit_reports_indexing_outcome(monkeypatch, already_indexed):
    class UploadedFile(BytesIO):
        name = "renamed.pdf"

    book = {
        "book_id": str(uuid4()),
        "filename": "original.pdf",
        "page_count": 1,
        "chunk_count": 1,
        "already_indexed": already_indexed,
    }

    def respond(url, **kwargs):
        return httpx.Response(201, request=httpx.Request("POST", url), json=book)

    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: UploadedFile(b"fake"))
    monkeypatch.setattr(httpx, "post", respond)
    screen = AppTest.from_file("../streamlit_app.py")
    screen.session_state.book = {"book_id": str(uuid4()), "filename": "old.pdf"}
    screen.session_state.messages = [{"role": "user", "content": "Old question"}]
    screen.run()
    screen.button[0].click().run()
    assert not screen.exception
    expected = "Already indexed" if already_indexed else "Indexed 1 pages"
    assert expected in screen.success[0].value
    assert screen.session_state.book == book
    assert screen.session_state.messages == []


def test_streamlit_answer_sources_and_api_failure(monkeypatch):
    book_id = str(uuid4())
    requests = []

    def respond(url, **kwargs):
        requests.append(kwargs)
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "book_id": book_id,
                "answer": "An orchard. [Page 1]",
                "sources": [
                    {"page": 1, "filename": "book.pdf", "text": "Apples grow in orchards."}
                ],
            },
        )

    monkeypatch.setattr(httpx, "post", respond)
    screen = AppTest.from_file("../streamlit_app.py")
    screen.session_state.book = {"book_id": book_id, "filename": "book.pdf"}
    screen.session_state.messages = []
    screen.run()
    screen.chat_input[0].set_value("Where do apples grow?").run()
    assert not screen.exception
    assert requests[0]["json"] == {
        "book_id": book_id,
        "question": "Where do apples grow?",
        "history": [],
    }
    assert any(item.value == "An orchard. [Page 1]" for item in screen.markdown)
    assert screen.text[0].value == "Apples grow in orchards."
    assert len(screen.session_state.messages) == 2

    screen.chat_input[0].set_value("Give me more details.").run()
    assert not screen.exception
    assert requests[1]["json"] == {
        "book_id": book_id,
        "question": "Give me more details.",
        "history": [
            {"role": "user", "content": "Where do apples grow?"},
            {"role": "assistant", "content": "An orchard. [Page 1]"},
        ],
    }

    def fail(url, **kwargs):
        raise httpx.ConnectError("API unavailable")

    monkeypatch.setattr(httpx, "post", fail)
    screen.chat_input[0].set_value("Another question").run()
    assert not screen.exception
    assert "API unavailable" in screen.error[0].value
    assert len(screen.session_state.messages) == 4


def test_streamlit_sends_only_recent_bounded_history(monkeypatch):
    book_id = str(uuid4())
    requests = []

    def respond(url, **kwargs):
        requests.append(kwargs["json"])
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"book_id": book_id, "answer": "Answer", "sources": []},
        )

    monkeypatch.setattr(httpx, "post", respond)
    screen = AppTest.from_file("../streamlit_app.py")
    screen.session_state.book = {"book_id": book_id, "filename": "book.pdf"}
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"{i}" + "x" * 4000}
        for i in range(8)
    ]
    screen.session_state.messages = messages.copy()
    screen.run()
    screen.chat_input[0].set_value("Follow up").run()
    assert not screen.exception
    assert requests[0]["history"] == [
        {"role": message["role"], "content": message["content"][:4000]} for message in messages[-6:]
    ]


def test_streamlit_sessions_do_not_share_history(monkeypatch):
    book_id = str(uuid4())
    requests = []

    def respond(url, **kwargs):
        requests.append(kwargs["json"])
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"book_id": book_id, "answer": "Answer", "sources": []},
        )

    monkeypatch.setattr(httpx, "post", respond)
    first = AppTest.from_file("../streamlit_app.py")
    first.session_state.book = {"book_id": book_id, "filename": "book.pdf"}
    first.session_state.messages = [
        {"role": "user", "content": "First session"},
        {"role": "assistant", "content": "Earlier answer"},
    ]
    first.run()

    second = AppTest.from_file("../streamlit_app.py")
    second.session_state.book = {"book_id": book_id, "filename": "book.pdf"}
    second.session_state.messages = []
    second.run()
    second.chat_input[0].set_value("New session question").run()
    assert not second.exception
    assert requests[0]["history"] == []
    assert len(first.session_state.messages) == 2


def test_same_page_chapter_boundaries_are_split_before_chunking():
    content = chapter_pdf()
    documents, page_count = load_pdf(content, "book.pdf", 1024 * 1024)
    segments, chapters = split_by_chapter(content, documents, page_count)
    assert [(chapter.number, chapter.page) for chapter in chapters] == [(1, 1), (2, 1)]
    assert [segment.metadata["chapter"] for segment in segments] == [0, 1, 2]
    assert "secret" not in segments[1].page_content
    assert "secret" in segments[2].page_content
    assert "Front matter" not in segments[1].page_content


def test_back_matter_stays_excluded_when_its_start_page_has_no_text():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "CHAPTER ONE\nArrival\nThe story.")
        pdf.new_page()
        pdf.new_page().insert_text((72, 72), "Back matter.")
        pdf.set_toc([[1, "1 Arrival", 1], [1, "Appendix", 2]])
        content = pdf.tobytes()
    documents, page_count = load_pdf(content, "book.pdf", 1024 * 1024)
    segments, _ = split_by_chapter(content, documents, page_count)
    assert segments[-1].page_content == "Back matter."
    assert segments[-1].metadata["chapter"] == 0


@pytest.mark.parametrize(
    ("text", "toc"),
    [
        ("No chapter headings.", [[1, "1 Arrival", 1]]),
        ("CHAPTER ONE\nArrival", [[1, "2 Arrival", 1]]),
        (
            "CHAPTER ONE\nArrival\nCHAPTER ONE\nArrival",
            [[1, "1 Arrival", 1]],
        ),
        (
            "CHAPTER ONE\nArrival\nCHAPTER TWO\nDeparture",
            [[1, "1 Arrival", 1], [1, "Extra section", 1], [1, "2 Departure", 1]],
        ),
    ],
)
def test_uncertain_chapter_boundaries_fail_closed(text, toc):
    content = chapter_pdf(text, toc)
    documents, page_count = load_pdf(content, "book.pdf", 1024 * 1024)
    with pytest.raises(InvalidBook):
        split_by_chapter(content, documents, page_count)


def test_spoiler_index_filters_both_searches_and_preserves_normal_index(api, service, monkeypatch):
    content = chapter_pdf()
    normal = upload(api, content).json()
    summarize = MagicMock(wraps=service.relevance.summarize)
    monkeypatch.setattr(service.relevance, "summarize", summarize)
    response = api.post(
        "/books/upload",
        files={"file": ("book.pdf", content, "application/pdf")},
        data={"chapter_aware": "true"},
    )
    assert response.status_code == 201
    book = response.json()
    assert book["book_id"] != normal["book_id"]
    assert book["chapters"] == [{"number": 1, "page": 1}, {"number": 2, "page": 1}]
    summarize.assert_not_called()
    repeated = api.post(
        "/books/upload",
        files={"file": ("book.pdf", content, "application/pdf")},
        data={"chapter_aware": "true"},
    ).json()
    assert repeated["book_id"] == book["book_id"]
    assert repeated["already_indexed"] is True
    assert repeated["chapters"] == book["chapters"]
    assert BookIndex(service.index.path).get_chapters(book["book_id"]) == (
        service.index.get_chapters(book["book_id"])
    )

    book_id = book["book_id"]
    vector = service.embeddings.embed_query("secret ocean")
    assert any("secret" in doc.page_content for doc in service.store.search(book_id, vector, 10))
    assert all(
        doc.metadata["chapter"] == 1
        for doc in service.store.search(book_id, vector, 10, chapter_limit=1)
    )
    assert all(
        doc.metadata["chapter"] == 1 for doc in service.store.all_chunks(book_id, chapter_limit=1)
    )
    assert any(
        "secret" in doc.page_content
        for doc in service.search.candidates(book_id, "secret ocean", vector, 10)
    )
    limited = service.search.candidates(book_id, "secret ocean", vector, 10, chapter_limit=1)
    assert limited and all(doc.metadata["chapter"] == 1 for doc in limited)
    assert all("secret" not in doc.page_content for doc in limited)
    assert any(
        "secret" in doc.page_content
        for doc in service.search.candidates(book_id, "secret ocean", vector, 10, chapter_limit=2)
    )


def test_spoiler_query_fails_closed_and_never_uses_full_overview(api, service, monkeypatch):
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    service.chunk_size = 30
    service.chunk_overlap = 0
    service.splitter = RecursiveCharacterTextSplitter(chunk_size=30, chunk_overlap=0)
    content = chapter_pdf()
    normal = upload(api, content).json()
    book = api.post(
        "/books/upload",
        files={"file": ("book.pdf", content, "application/pdf")},
        data={"chapter_aware": "true"},
    ).json()
    service.relevance.classify = MagicMock(side_effect=AssertionError("Unsafe classification"))
    service.search.expand_query = MagicMock(side_effect=AssertionError("Unsafe expansion"))
    prompts = []

    class CapturePrompt(BaseCallbackHandler):
        def on_chat_model_start(self, serialized, messages, **kwargs):
            prompts.extend(messages[0])

    service.llm.callbacks = [CapturePrompt()]
    service.llm.responses = ['{"ranking":[1]}', "Apples grow in orchards. [Page 1]"]
    response = api.post(
        "/query",
        json={"book_id": book["book_id"], "question": "What grows?", "chapter_limit": 1},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["classification"] is None
    assert result["sources"]
    assert all("secret" not in source["text"] for source in result["sources"])
    assert any("Rank the supplied passages" in message.content for message in prompts)
    assert all("secret" not in message.content.lower() for message in prompts)
    assert all("ocean" not in message.content.lower() for message in prompts)
    service.relevance.classify.assert_not_called()
    service.search.expand_query.assert_not_called()
    for book_id, limit, history in [
        (normal["book_id"], 1, []),
        (book["book_id"], 3, []),
        (book["book_id"], 1, [{"role": "user", "content": "Previous"}]),
    ]:
        failure = api.post(
            "/query",
            json={
                "book_id": book_id,
                "question": "What grows?",
                "chapter_limit": limit,
                "history": history,
            },
        )
        assert failure.status_code == 400
    assert (
        api.post(
            "/query",
            json={"book_id": book["book_id"], "question": "What grows?", "chapter_limit": 0},
        ).status_code
        == 422
    )


def test_spoiler_query_abstains_without_passages_and_surfaces_provider_errors(api, service):
    book = service.upload(chapter_pdf(), "book.pdf", chapter_aware=True)
    service.search.candidates = MagicMock(return_value=[])
    request = {"book_id": book["book_id"], "question": "What happened?", "chapter_limit": 1}
    response = api.post("/query", json=request)
    assert response.status_code == 200
    assert response.json()["answer"] == "I can't answer from the chapters you've read."
    assert response.json()["sources"] == []
    service.search.candidates.side_effect = ModelProviderError("failure", status_code=429)
    response = api.post("/query", json=request)
    assert response.status_code == 502
    assert "429" in response.json()["detail"]


def test_streamlit_spoiler_mode_clears_history_on_progress_change(monkeypatch):
    requests = []
    book_id = str(uuid4())

    def respond(url, **kwargs):
        requests.append(kwargs["json"])
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"book_id": book_id, "answer": "Answer", "sources": []},
        )

    monkeypatch.setattr(httpx, "post", respond)
    screen = AppTest.from_file("../streamlit_app.py")
    screen.session_state.book = {
        "book_id": book_id,
        "filename": "book.pdf",
        "chapters": [{"number": 1, "page": 1}, {"number": 2, "page": 1}],
    }
    screen.session_state.messages = [{"role": "assistant", "content": "Old answer"}]
    screen.run()
    next(box for box in screen.checkbox if box.label == "Spoiler-free mode").check().run()
    assert not screen.session_state.messages
    assert screen.chat_input[0].disabled
    next(
        box for box in screen.checkbox if box.label == "I verified the chapter boundaries"
    ).check().run()
    assert screen.chat_input[0].disabled
    screen.selectbox[0].select(1).run()
    assert not screen.chat_input[0].disabled
    screen.chat_input[0].set_value("Question").run()
    assert requests[0]["chapter_limit"] == 1
    assert requests[0]["history"] == []
    assert len(screen.session_state.messages) == 2
    screen.selectbox[0].select(2).run()
    assert not screen.session_state.messages
    assert not screen.exception
