import os

from langsmith import traceable as trace

from bookmate.config import Settings

__all__ = ["configure_tracing", "trace"]


def configure_tracing(settings: Settings) -> None:
    if settings.tracing_enabled and not settings.tracing_api_key:
        raise ValueError("TRACING_API_KEY is required when TRACING_ENABLED is true")
    os.environ["LANGSMITH_TRACING"] = str(settings.tracing_enabled).lower()
    os.environ["LANGSMITH_PROJECT"] = settings.tracing_project
    if settings.tracing_api_key:
        os.environ["LANGSMITH_API_KEY"] = settings.tracing_api_key
