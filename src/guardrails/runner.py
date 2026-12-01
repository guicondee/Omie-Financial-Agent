"""Orquestrador de guardrails (pre/post) com retry corretivo, fallback seguro e tracing LangSmith."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from langsmith import traceable

from src.config.logging import get_logger
from src.domain.normalizers import normalize_text
from src.guardrails.input_guardrails import evaluate_input_guardrails
from src.guardrails.models import GuardrailResult, TurnToolExecution
from src.guardrails.output_guardrails import evaluate_output_guardrails

logger = get_logger(__name__)


@traceable(name="guardrail:input")
def run_input_guardrails(
    agent_name: str,
    user_text: str,
    state: Mapping[str, Any],
) -> GuardrailResult:
    """Executa os guardrails de entrada antes do agente e registra bloqueios."""
    result = evaluate_input_guardrails(agent_name, user_text, state)
    if not result.allowed:
        rules = [v.rule_id for v in result.violations]
        logger.warning(
            "guardrail:input_blocked | agent=%s | rules=%s",
            agent_name,
            ",".join(rules),
        )
    return result


@traceable(name="guardrail:output")
def run_output_guardrails(
    agent_name: str,
    response_text: str,
    state: Mapping[str, Any],
    turn_tool_calls: Sequence[TurnToolExecution] | None = None,
) -> GuardrailResult:
    """Executa os guardrails de saida apos o processamento do agente."""
    return evaluate_output_guardrails(agent_name, response_text, state, turn_tool_calls)


def _echoes_internal_instruction(text: str) -> bool:
    normalized = normalize_text(text)
    return "resposta final ao cliente" in normalized or "corrija seguindo" in normalized


def _build_correction_prompt(result: GuardrailResult) -> str:
    hints = [v.correction_hint or v.reason for v in result.violations]
    joined = " ".join(f"- {hint}" for hint in hints)
    return (
        "Sua resposta anterior violou regras internas de qualidade/segurança do Banco Ágil. "
        f"Corrija seguindo estritamente:\n{joined}\n"
        "Gere apenas a resposta final ao cliente em português, mantendo tom cordial e objetivo."
    )


def execute_with_output_retry(
    agent_name: str,
    initial_response: str,
    state: Mapping[str, Any],
    retry_fn: Callable[[str], tuple[str, Sequence[TurnToolExecution]]] | None = None,
    turn_tool_calls: Sequence[TurnToolExecution] | None = None,
) -> tuple[str, GuardrailResult]:
    """Valida a resposta na saida; em violacao executa 1 retry corretivo e, se persistir, fallback seguro."""
    first_check = run_output_guardrails(agent_name, initial_response, state, turn_tool_calls)
    if first_check.allowed:
        return initial_response, first_check

    rules = [v.rule_id for v in first_check.violations]
    logger.warning(
        "guardrail:output_retry | agent=%s | rules=%s",
        agent_name,
        ",".join(rules),
    )

    if retry_fn is not None:
        correction_prompt = _build_correction_prompt(first_check)
        try:
            retried_text, retried_tools = retry_fn(correction_prompt)
            if _echoes_internal_instruction(retried_text):
                logger.warning(
                    "guardrail:output_retry_echo | agent=%s | a reescrita repetiu a instrucao interna",
                    agent_name,
                )
            else:
                combined_tools = list(turn_tool_calls or ()) + list(retried_tools or ())
                second_check = run_output_guardrails(
                    agent_name, retried_text, state, combined_tools
                )
                if second_check.allowed:
                    return retried_text, second_check
                first_check = second_check
        except Exception as exc:
            logger.error("guardrail:output_retry_error | agent=%s | error=%s", agent_name, exc)

    fallback_rules = [v.rule_id for v in first_check.violations]
    logger.error(
        "guardrail:output_fallback | agent=%s | rules=%s",
        agent_name,
        ",".join(fallback_rules),
    )
    fallback_message = (
        first_check.safe_fallback_message
        or "Desculpe, tive um imprevisto ao processar sua solicitação. Como posso ajudar você?"
    )
    return fallback_message, first_check


def build_llm_retry() -> Callable[[str], tuple[str, list[TurnToolExecution]]]:
    """Uma reescrita via factory de LLM. So e chamada quando a saida do turno viola uma regra."""

    def _retry(correction_prompt: str) -> tuple[str, list[TurnToolExecution]]:
        from src.config.llm import get_llm

        message = get_llm().invoke(correction_prompt)
        content = getattr(message, "content", "")
        if not isinstance(content, str):
            content = str(content)
        return content.strip(), []

    return _retry
