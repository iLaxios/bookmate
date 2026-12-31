import logging
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from bookmate.config import get_settings
from bookmate.conversation import MAX_HISTORY_MESSAGES, ConversationMessage
from bookmate.errors import (
    BookIndexError,
    BookNotFound,
    BookSummaryError,
    EmbeddingModelMismatch,
    InvalidBook,
    ModelProviderError,
    QueryExpansionError,
    QueryRewriteError,
    QuestionClassificationError,
    RerankingError,
)
from bookmate.factory import create_service
from bookmate.rag import BookService
from bookmate.relevance import Classification

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    service = create_service(get_settings())
    app.state.service = service
    try:
        yield
    finally:
        service.store.close()


app = FastAPI(title="Bookmate", version="0.1.0", lifespan=lifespan)


def get_service(request: Request) -> BookService:
    return request.app.state.service


Service = Annotated[BookService, Depends(get_service)]


def model_error_detail(exc: ModelProviderError) -> str:
    if exc.status_code is not None:
        return f"Model request failed. Provider returned HTTP {exc.status_code}."
    return "Model request failed. Check API credentials and model."


class ChapterResponse(BaseModel):
    number: int
    page: int


class UploadResponse(BaseModel):
    book_id: UUID
    filename: str
    page_count: int
    chunk_count: int
    already_indexed: bool
    chapters: list[ChapterResponse] = Field(default_factory=list)


class QueryRequest(BaseModel):
    book_id: UUID
    question: str = Field(min_length=1, max_length=4000, pattern=r"\S")
    history: list[ConversationMessage] = Field(
        default_factory=list, max_length=MAX_HISTORY_MESSAGES
    )
    chapter_limit: int | None = Field(default=None, ge=1)


class Source(BaseModel):
    page: int
    filename: str
    text: str


class QueryResponse(BaseModel):
    book_id: UUID
    answer: str
    classification: Classification | None
    sources: list[Source]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/books/upload", response_model=UploadResponse, status_code=201)
def upload_book(
    service: Service,
    file: Annotated[UploadFile, File()],
    chapter_aware: Annotated[bool, Form()] = False,
) -> dict:
    filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF uploads are supported.")
    content = file.file.read(service.settings.max_upload_bytes + 1)
    if len(content) > service.settings.max_upload_bytes:
        raise HTTPException(413, "The PDF exceeds the configured upload limit.")
    try:
        return service.upload(content, filename, chapter_aware)
    except InvalidBook as exc:
        raise HTTPException(400, str(exc)) from exc
    except BookIndexError as exc:
        logger.error("Book index is inconsistent: %s", exc)
        raise HTTPException(409, str(exc)) from exc
    except ModelProviderError as exc:
        logger.exception("Model provider request failed during indexing")
        raise HTTPException(502, model_error_detail(exc)) from exc
    except BookSummaryError as exc:
        logger.exception("Book overview generation failed")
        raise HTTPException(502, str(exc)) from exc


@app.post("/query", response_model=QueryResponse)
def query_book(body: QueryRequest, service: Service) -> dict:
    try:
        return service.query(
            str(body.book_id), body.question.strip(), body.history, body.chapter_limit
        )
    except InvalidBook as exc:
        raise HTTPException(400, str(exc)) from exc
    except BookNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except EmbeddingModelMismatch as exc:
        raise HTTPException(409, str(exc)) from exc
    except ModelProviderError as exc:
        logger.exception("Model provider request failed")
        raise HTTPException(502, model_error_detail(exc)) from exc
    except BookSummaryError as exc:
        logger.exception("Book overview generation failed")
        raise HTTPException(502, str(exc)) from exc
    except QuestionClassificationError as exc:
        logger.exception("Question classification failed")
        raise HTTPException(502, str(exc)) from exc
    except QueryExpansionError as exc:
        logger.exception("Query expansion failed")
        raise HTTPException(502, str(exc)) from exc
    except QueryRewriteError as exc:
        logger.exception("Question rewriting failed")
        raise HTTPException(502, str(exc)) from exc
    except RerankingError as exc:
        logger.exception("Passage reranking failed")
        raise HTTPException(502, str(exc)) from exc
