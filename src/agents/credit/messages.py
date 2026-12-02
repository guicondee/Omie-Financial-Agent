"""Frases fixas e fallback do crédito, montadas com os números da tool."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.domain.money import format_brl
from src.domain.normalizers import normalize_text
from src.guardrails.models import TurnToolExecution

CREDIT_FAREWELL = (
    "Foi um prazer atender você no Banco Ágil. "
    "Seu atendimento de crédito está encerrado. Até a próxima!"
)
CREDIT_UNAVAILABLE = (
    "Não foi possível concluir a operação no momento por uma instabilidade interna. "
    "Podemos tentar de novo ou encerrar o atendimento."
)
INTERVIEW_HANDOFF = (
    "Vamos atualizar seu perfil com algumas perguntas rápidas sobre sua situação financeira."
)
ASK_AMOUNT = (
    "Qual novo limite você gostaria de solicitar? Informe um valor em reais maior do que o seu limite atual."
)
_INTERVIEW_OFFER = (
    "Posso fazer algumas perguntas rápidas sobre sua situação financeira agora mesmo "
    "para recalcular seu score e reavaliar esse limite. Gostaria de prosseguir?"
)


def _limit_message(nome: str, limite: float, score: int) -> str:
    """Consulta de limite: valor atual, score e oferta de aumento."""
    who = f"{nome.split()[0]}, seu" if nome else "Seu"
    return (
        f"{who} limite de crédito disponível é {format_brl(limite)}. "
        f"Seu score de crédito atual é {score}. "
        "Se quiser, posso analisar um pedido de aumento."
    )


def _approved_message(amount: float, *, score: int | None = None) -> str:
    """Aumento aprovado. Na reanálise depois da entrevista, também anuncia o score novo."""
    prefix = f"Seu score de crédito agora é {score}. " if score is not None else ""
    return (
        f"{prefix}Sua solicitação foi aprovada. Seu limite foi aumentado para {format_brl(amount)}."
    )


def _ceiling_question_reply(max_limit: float) -> str:
    """Resposta quando o cliente só pergunta até quanto o score atual permite chegar."""
    return (
        f"Sim. Com o seu score atual, você pode solicitar até {format_brl(max_limit)}. "
        "Quer que eu registre o pedido nesse valor?"
    )


def _rejected_message(
    max_limit: float | None,
    *,
    score: int | None = None,
    offer_interview: bool,
    above_table: bool = False,
    table_ceiling: float | None = None,
) -> str:
    """Pedido recusado. Oferece entrevista só quando uma faixa acima alcança o valor."""
    prefix = f"Seu score de crédito agora é {score}. " if score is not None else ""
    if above_table and isinstance(table_ceiling, (int, float)):
        return (
            f"{prefix}Seu pedido foi rejeitado. "
            f"O maior limite desta tabela é {format_brl(table_ceiling)}, "
            "então esse valor não pode ser aprovado por atualização de score."
        )
    ceiling = (
        f" O limite máximo para o seu score atual é {format_brl(max_limit)}."
        if isinstance(max_limit, (int, float))
        else ""
    )
    offer = f" {_INTERVIEW_OFFER}" if offer_interview else ""
    return f"{prefix}Seu pedido foi rejeitado.{ceiling}{offer}".rstrip()


def looks_like_ceiling_question(user_text: str) -> bool:
    """A frase só confirma um teto já dito. Não decide a tool; só a frase de fallback."""
    normalized = normalize_text(user_text)
    if any(verb in normalized for verb in ("quero", "solicito", "solicitar", "aument", "registr")):
        return False
    if "?" not in user_text:
        return False
    return "posso" in normalized or "ate" in normalized


def render_tool_reply(
    payload: dict[str, Any],
    user_text: str = "",
    *,
    announce_score: bool = False,
) -> str:
    """Monta a frase de fallback com os números que a tool deste turno devolveu."""
    status = str(payload.get("status") or "")
    announced = (
        int(payload["score_atual"]) if announce_score and payload.get("score_atual") is not None else None
    )
    if status == "ok" and "limite_atual" in payload:
        if looks_like_ceiling_question(user_text) and isinstance(
            payload.get("limite_maximo_permitido"), (int, float)
        ):
            return _ceiling_question_reply(float(payload["limite_maximo_permitido"]))
        return _limit_message(
            str(payload.get("nome") or ""),
            float(payload["limite_atual"]),
            int(payload.get("score_credito") or 0),
        )
    if status == "aprovado":
        return _approved_message(float(payload["novo_limite_solicitado"]), score=announced)
    if status == "rejeitado":
        ceiling = payload.get("table_ceiling")
        return _rejected_message(
            payload.get("limite_maximo_permitido"),
            score=announced,
            offer_interview=bool(payload.get("offer_interview")),
            above_table=bool(payload.get("above_table")),
            table_ceiling=float(ceiling) if isinstance(ceiling, (int, float)) else None,
        )
    if status == "invalid_value" and payload.get("detail") == "not_above_current":
        current = payload.get("limite_atual")
        if isinstance(current, (int, float)):
            return (
                f"Seu limite atual de {format_brl(float(current))} já cobre ou supera o valor informado. "
                "Para um aumento, peça um valor maior em reais."
            )
    if status == "invalid_value":
        current = payload.get("limite_atual")
        if isinstance(current, (int, float)):
            return (
                "Preciso de um valor numérico positivo em reais, maior do que o seu limite atual de "
                f"{format_brl(float(current))}."
            )
        return "Preciso de um valor numérico positivo em reais, maior do que o seu limite atual."
    return CREDIT_UNAVAILABLE


def text_from_executions(executions: Sequence[TurnToolExecution], user_text: str) -> str:
    """Usa a última tool de crédito do turno quando o modelo não escreveu frase final."""
    for execution in reversed(executions):
        if execution.tool_name in {"check_credit_limit", "request_credit_limit_increase"}:
            return render_tool_reply(execution.output_data, user_text)
    return CREDIT_UNAVAILABLE
