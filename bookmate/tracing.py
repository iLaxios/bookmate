import os

from langsmith import traceable as trace
from langsmith import utils as langsmith_utils

from bookmate.config import Settings

__all__ = ["configure_tracing", "trace"]


def configure_tracing(settings: Settings) -> None:
    if settings.tracing_enabled and not settings.tracing_api_key:
        raise ValueError("TRACING_API_KEY is required when TRACING_ENABLED is true")
    os.environ["LANGSMITH_TRACING"] = str(settings.tracing_enabled).lower()
    if settings.tracing_agent_id and settings.tracing_agent_environment:
        os.environ.pop("LANGSMITH_PROJECT", None)
        os.environ.pop("LANGCHAIN_PROJECT", None)
        os.environ["LANGSMITH_AGENT_ID"] = settings.tracing_agent_id
        os.environ["LANGSMITH_AGENT_ENVIRONMENT"] = settings.tracing_agent_environment
    else:
        os.environ["LANGSMITH_PROJECT"] = settings.tracing_project
    if settings.tracing_api_key:
        os.environ["LANGSMITH_API_KEY"] = settings.tracing_api_key
    if settings.tracing_endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = settings.tracing_endpoint
    langsmith_utils.get_env_var.cache_clear()
    langsmith_utils.get_tracer_project.cache_clear()
