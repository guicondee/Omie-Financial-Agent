"""Observabilidade LangSmith, mascaramento de PII (CPF) e helper de RunnableConfig."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.tracers.langchain import LangChainTracer
from langsmith import Client
from langsmith.anonymizer import create_anonymizer

from src.config.logging import get_logger
from src.config.settings import Settings, get_settings

logger = get_logger(__name__)

_FORMATTED_CPF_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")
_PLAIN_CPF_RE = re.compile(r"(?<!\d)\d{11}(?!\d)")


@dataclass(frozen=True)
class ObservabilityStatus:
    """Resumo do estado de observabilidade LangSmith."""

    enabled: bool
    project: str
    mask_pii: bool
    reason: str | None = None


def mask_cpf_in_text(text: str) -> str:
    """Mascara CPFs formatados e sequencias isoladas de 11 digitos em texto."""
    masked = _FORMATTED_CPF_RE.sub("***.***.***-**", text)
    return _PLAIN_CPF_RE.sub("***********", masked)


def create_pii_anonymizer() -> Callable[[Any], Any]:
    """Cria anonymizer compativel com langsmith.Client para ocultar CPFs em traces."""

    def _replace_cpf(value: str, _path: list[str | int]) -> str:
        return mask_cpf_in_text(value)

    return create_anonymizer(_replace_cpf)


def configure_observability(settings: Settings | None = None) -> ObservabilityStatus:
    """Configura variaveis de ambiente do LangSmith com degradacao graciosa."""
    cfg = settings or get_settings()
    has_key = bool(cfg.langsmith_api_key.strip())

    if not cfg.langsmith_tracing or not has_key:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        reason = (
            "LANGSMITH_TRACING=false"
            if not cfg.langsmith_tracing
            else "LANGSMITH_API_KEY nao configurada"
        )
        return ObservabilityStatus(
            enabled=False,
            project=cfg.langsmith_project,
            mask_pii=cfg.langsmith_mask_pii,
            reason=reason,
        )

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_API_KEY"] = cfg.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = cfg.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = cfg.langsmith_endpoint

    return ObservabilityStatus(
        enabled=True,
        project=cfg.langsmith_project,
        mask_pii=cfg.langsmith_mask_pii,
    )


def build_langsmith_client(settings: Settings | None = None) -> Client | None:
    """Instancia Client do LangSmith com anonymizer de PII quando habilitado."""
    cfg = settings or get_settings()
    status = configure_observability(cfg)
    if not status.enabled:
        return None

    try:
        anonymizer = create_pii_anonymizer() if cfg.langsmith_mask_pii else None
        return Client(
            api_url=cfg.langsmith_endpoint,
            api_key=cfg.langsmith_api_key,
            anonymizer=anonymizer,
        )
    except Exception as exc:
        logger.warning("Nao foi possivel instanciar cliente LangSmith: %s", exc)
        return None


def build_run_config(
    thread_id: str,
    provider: str,
    active_agent: str,
    source: Literal["streamlit", "eval", "test"] = "streamlit",
    *,
    settings: Settings | None = None,
    extra_tags: list[str] | None = None,
) -> dict[str, Any]:
    """Constroi RunnableConfig padrao com thread_id, metadata, tags e tracer PII."""
    cfg = settings or get_settings()
    tags = [f"provider:{provider}", f"agent:{active_agent}", f"source:{source}"]
    if extra_tags:
        tags.extend(extra_tags)

    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "metadata": {
            "thread_id": thread_id,
            "llm_provider": provider,
            "active_agent": active_agent,
            "source": source,
        },
        "tags": tags,
    }

    client = build_langsmith_client(cfg)
    if client is not None:
        config["callbacks"] = [
            LangChainTracer(project_name=cfg.langsmith_project, client=client)
        ]

    return config
