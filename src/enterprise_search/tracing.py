"""Arize Phoenix OpenTelemetry tracing setup."""

import logging

from opentelemetry import trace

from enterprise_search.config import Settings

logger = logging.getLogger(__name__)

_TRACING_INITIALIZED = False


def init_tracing(settings: Settings, project_name: str | None = None) -> bool:
    """Initialize Arize Phoenix tracing and Google GenAI auto-instrumentation.

    Degrades gracefully if the Phoenix collector is unreachable so local runs never crash.
    """
    global _TRACING_INITIALIZED
    if _TRACING_INITIALIZED:
        return True

    resolved_project = project_name or settings.phoenix_project_name
    try:
        from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor
        from phoenix.otel import register

        register(
            project_name=resolved_project,
            endpoint=settings.phoenix_collector_endpoint,
            protocol="http/protobuf",
            auto_instrument=False,
        )
        GoogleGenAIInstrumentor().instrument()
        _TRACING_INITIALIZED = True
        logger.info(
            "Arize Phoenix tracing initialized (endpoint=%s, project=%s)",
            settings.phoenix_collector_endpoint,
            resolved_project,
        )
        return True
    except Exception as exc:
        logger.warning("Failed to initialize Arize Phoenix tracing (continuing without it): %s", exc)
        return False


def get_tracer(name: str = "enterprise_search") -> trace.Tracer:
    """Return an OpenTelemetry tracer."""
    return trace.get_tracer(name)
