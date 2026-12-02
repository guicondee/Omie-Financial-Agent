"""Regras da triagem: CPF, data e intenção. O fallback por regex não chama o modelo."""

from __future__ import annotations

import re
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agents.triage.prompt import TRIAGE_EXTRACTION_SYSTEM_PROMPT
from src.config.logging import get_logger
from src.domain.exceptions import LLMConfigurationError
from src.domain.normalizers import normalize_text

logger = get_logger(__name__)

_CPF_REGEX = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
_DATE_REGEX = re.compile(r"\b(?:\d{2}[/-]\d{2}[/-]\d{4}|\d{4}-\d{2}-\d{2})\b")
_EXIT_KEYWORDS = (
    "sair",
    "encerrar",
    "finalizar",
    "tchau",
    "ate logo",
    "adeus",
    "cancelar atendimento",
    "nao quero mais",
)
_EXCHANGE_KEYWORDS = (
    "dolar",
    "euro",
    "libra",
    "cambio",
    "cotacao",
    "moeda",
    "peso",
    "bitcoin",
    "usd",
    "eur",
    "gbp",
)
_CREDIT_KEYWORDS = (
    "limite",
    "credito",
    "aumento",
    "aumentar",
    "score",
    "cartao",
    "entrevista",
)


class TriageExtraction(BaseModel):
    """Saida estruturada extraida via LangChain a partir da mensagem do cliente."""

    cpf: str | None = Field(
        default=None,
        description="CPF informado pelo cliente (com ou sem pontuacao), se presente.",
    )
    data_nascimento: str | None = Field(
        default=None,
        description="Data de nascimento informada (ex: DD/MM/AAAA ou YYYY-MM-DD), se presente.",
    )
    intent: Literal["credit", "exchange", "end", "unknown"] = Field(
        default="unknown",
        description=(
            "credit: limite de credito, aumento de limite, cartao ou score; "
            "exchange: cotacao de moedas, dolar, euro, cambio; "
            "end: cliente pediu explicitamente para encerrar/sair; "
            "unknown: nao identificado."
        ),
    )


def extract_triage_fallback(user_text: str) -> TriageExtraction:
    """Extrator deterministico por regex/palavras-chave usado como fallback de resiliencia."""
    normalized = normalize_text(user_text)

    cpf_match = _CPF_REGEX.search(user_text)
    date_match = _DATE_REGEX.search(user_text)

    intent: Literal["credit", "exchange", "end", "unknown"] = "unknown"
    if any(kw in normalized for kw in _EXIT_KEYWORDS):
        intent = "end"
    elif any(kw in normalized for kw in _EXCHANGE_KEYWORDS):
        intent = "exchange"
    elif any(kw in normalized for kw in _CREDIT_KEYWORDS):
        intent = "credit"

    return TriageExtraction(
        cpf=cpf_match.group(0) if cpf_match else None,
        data_nascimento=date_match.group(0) if date_match else None,
        intent=intent,
    )


def extract_triage_fields(
    user_text: str,
    triage_step: str,
    llm: BaseChatModel,
) -> TriageExtraction:
    """Executa extracao estruturada LangChain com fallback deterministico em erro transitorio."""
    fallback = extract_triage_fallback(user_text)
    try:
        structured_llm = llm.with_structured_output(TriageExtraction)
        messages = [
            SystemMessage(content=TRIAGE_EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Etapa atual da triagem: {triage_step}\n"
                    f"Mensagem do cliente: {user_text}"
                )
            ),
        ]
        result = structured_llm.invoke(messages)
        if isinstance(result, TriageExtraction):
            return TriageExtraction(
                cpf=result.cpf or fallback.cpf,
                data_nascimento=result.data_nascimento or fallback.data_nascimento,
                intent=result.intent if result.intent != "unknown" else fallback.intent,
            )
    except LLMConfigurationError:
        raise
    except Exception as exc:
        logger.warning(
            "Falha transitoria no extrator LLM da Triagem; aplicando fallback deterministico: %s",
            exc,
        )

    return fallback
