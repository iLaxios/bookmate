import json
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.tracers.langchain import wait_for_all_tracers
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langsmith import Client as LangSmithClient
from langsmith import tracing_context
from qdrant_client import QdrantClient
from streamlit.testing.v1 import AppTest

from bookmate.api import app
from bookmate.config import Settings
from bookmate.errors import BookNotFound
from bookmate.factory import create_service
from bookmate.providers import create_model_providers
from bookmate.rag import BookService
from bookmate.storage import QdrantBookStore
from bookmate.tracing import configure_tracing


class TopicEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float("apple" in lowered), float("ocean" in lowered), 0.1]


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


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch):
    monkeypatch.setenv("TRACING_ENABLED", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")


@pytest.fixture
def service(tmp_path):
    settings = Settings(_env_file=None, vector_store_path=tmp_path / "qdrant", retrieval_k=1)
    client = QdrantClient(path=str(settings.vector_store_path))
    instance = BookService(
        settings,
        QdrantBookStore(client),
        TopicEmbeddings(),
        FakeListChatModel(responses=["Apples grow in orchards. [Page 2]"]),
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
    assert "ONLY the supplied book passages" in prompts[0].content
    assert "Apples grow in orchards." in prompts[1].content
    assert "purple" not in prompts[1].content
    assert "ocean" not in prompts[1].content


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


def test_persistence_after_reopening_qdrant(service):
    book = service.upload(pdf_bytes("", "Apples grow in orchards."), "persistent.pdf")
    service.store.close()
    reopened = QdrantClient(path=str(service.settings.vector_store_path))
    try:
        restored = BookService(
            service.settings, QdrantBookStore(reopened), service.embeddings, service.llm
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
        assert body["model"] == "chat-test"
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
                        "message": {"role": "assistant", "content": "An orchard. [Page 1]"},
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
        embedding_model="embedding-test",
        tracing_enabled=False,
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
                book = upload(api, pdf_bytes("Apples grow in orchards.")).json()
                result = api.post("/query", json={"book_id": book["book_id"], "question": "Where?"})
                assert result.status_code == 200
                assert result.json()["answer"] == "An orchard. [Page 1]"
                path_prefix = httpx.URL(base_url).path
                assert [path for path, _ in requests] == [
                    f"{path_prefix}/embeddings",
                    f"{path_prefix}/embeddings",
                    f"{path_prefix}/chat/completions",
                ]
                failing = "embeddings"
                assert upload(api, pdf_bytes("More text")).status_code == 502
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
                    "Model request failed. Check API credentials and model."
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


def test_rag_accepts_alternative_store_and_models():
    class MemoryBookStore:
        def __init__(self):
            self.books = {}

        def add(self, book_id, chunks, vectors, embedding_model):
            self.books[book_id] = (chunks, vectors, embedding_model)

        def validate_book(self, book_id, embedding_model):
            if book_id not in self.books:
                raise BookNotFound("Book not found")

        def search(self, book_id, vector, limit):
            return self.books[book_id][0][:limit]

        def close(self):
            self.books.clear()

    class CustomChat:
        def invoke(self, messages):
            from langchain_core.messages import AIMessage

            assert "Apples grow in orchards." in messages[1].content
            return AIMessage(content="An orchard. [Page 1]")

    store = MemoryBookStore()
    service = BookService(Settings(_env_file=None), store, TopicEmbeddings(), CustomChat())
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
        service.query(book["book_id"], "Where do apples grow?")
    wait_for_all_tracers()
    names = {call.kwargs["name"] for call in create_run.call_args_list}
    assert {
        "ingest_book",
        "extract_pdf",
        "embed_book_chunks",
        "answer_book_question",
        "retrieve",
        "generate",
        "retrieve_book_passages",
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
    assert requests[0]["json"] == {"book_id": book_id, "question": "Where do apples grow?"}
    assert any(item.value == "An orchard. [Page 1]" for item in screen.markdown)
    assert screen.text[0].value == "Apples grow in orchards."
    assert len(screen.session_state.messages) == 2

    def fail(url, **kwargs):
        raise httpx.ConnectError("API unavailable")

    monkeypatch.setattr(httpx, "post", fail)
    screen.chat_input[0].set_value("Another question").run()
    assert not screen.exception
    assert "API unavailable" in screen.error[0].value
    assert len(screen.session_state.messages) == 2
