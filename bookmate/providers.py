from typing import Protocol

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import APIStatusError, OpenAIError
from pydantic import SecretStr

from bookmate.config import Settings
from bookmate.errors import ModelProviderError


class EmbeddingProvider(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class ChatProvider(Protocol):
    def invoke(self, messages: list[BaseMessage]) -> BaseMessage: ...


def provider_error(exc: OpenAIError, kind: str) -> ModelProviderError:
    status = exc.status_code if isinstance(exc, APIStatusError) else None
    return ModelProviderError(f"The {kind} provider request failed.", status_code=status)


class EmbeddingAdapter:
    def __init__(self, client: Embeddings) -> None:
        self.client = client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            return self.client.embed_documents(texts)
        except OpenAIError as exc:
            raise provider_error(exc, "embedding") from exc

    def embed_query(self, text: str) -> list[float]:
        try:
            return self.client.embed_query(text)
        except OpenAIError as exc:
            raise provider_error(exc, "embedding") from exc


class ChatAdapter:
    def __init__(self, client: BaseChatModel) -> None:
        self.client = client

    def invoke(self, messages: list[BaseMessage]) -> BaseMessage:
        try:
            return self.client.invoke(messages)
        except OpenAIError as exc:
            raise provider_error(exc, "chat") from exc


def create_model_providers(
    settings: Settings,
) -> tuple[EmbeddingProvider, ChatProvider, ChatProvider]:
    if not settings.model_api_key:
        raise ValueError("Set MODEL_API_KEY in .env before starting the API")
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=SecretStr(settings.model_api_key),
        base_url=settings.model_base_url,
        check_embedding_ctx_length=False,
        chunk_size=64,
        request_timeout=60,
        max_retries=2,
    )

    def chat(model: str) -> ChatProvider:
        return ChatAdapter(
            ChatOpenAI(
                model=model,
                api_key=SecretStr(settings.model_api_key),
                base_url=settings.model_base_url,
                temperature=0,
                timeout=60,
                max_retries=2,
            )
        )

    return EmbeddingAdapter(embeddings), chat(settings.chat_model), chat(settings.analysis_model)
