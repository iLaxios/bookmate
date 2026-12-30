from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    model_api_key: str = Field(
        default="", repr=False, validation_alias=AliasChoices("MODEL_API_KEY", "OPENROUTER_API_KEY")
    )
    model_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        validation_alias=AliasChoices("MODEL_BASE_URL", "OPENROUTER_BASE_URL"),
    )
    chat_model: str = "google/gemma-4-31b-it:free"
    analysis_model: str = "nvidia/nemotron-3.5-lightning:free"
    embedding_model: str = "openai/text-embedding-3-small"
    tracing_enabled: bool = Field(
        default=False, validation_alias=AliasChoices("TRACING_ENABLED", "LANGSMITH_TRACING")
    )
    tracing_api_key: str = Field(
        default="",
        repr=False,
        validation_alias=AliasChoices("TRACING_API_KEY", "LANGSMITH_API_KEY"),
    )
    tracing_project: str = Field(
        default="bookmate", validation_alias=AliasChoices("TRACING_PROJECT", "LANGSMITH_PROJECT")
    )
    tracing_endpoint: str | None = Field(
        default=None, validation_alias=AliasChoices("TRACING_ENDPOINT", "LANGSMITH_ENDPOINT")
    )
    tracing_agent_id: str | None = Field(
        default=None, validation_alias=AliasChoices("TRACING_AGENT_ID", "LANGSMITH_AGENT_ID")
    )
    tracing_agent_environment: str | None = Field(
        default=None,
        validation_alias=AliasChoices("TRACING_AGENT_ENVIRONMENT", "LANGSMITH_AGENT_ENVIRONMENT"),
    )
    vector_store_path: Path = Field(
        default=Path("./data/qdrant"),
        validation_alias=AliasChoices("VECTOR_STORE_PATH", "QDRANT_PATH"),
    )
    api_base_url: str = "http://127.0.0.1:8000"
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    retrieval_k: int = Field(default=4, gt=0)
    retrieval_candidates: int = Field(default=20, ge=1, le=50)

    @model_validator(mode="after")
    def validate_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.retrieval_k > self.retrieval_candidates:
            raise ValueError("RETRIEVAL_K must not exceed RETRIEVAL_CANDIDATES")
        if bool(self.tracing_agent_id) != bool(self.tracing_agent_environment):
            raise ValueError("Both TRACING_AGENT_ID and TRACING_AGENT_ENVIRONMENT are required")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
