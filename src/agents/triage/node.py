"""Nós de triagem: coleta passo a passo, pausa e autenticação."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END
from langgraph.types import Command, interrupt

from src.agents.common_tools import build_end_command
from src.agents.react_support import resolve_llm
from src.agents.state import BankAgentState, ClientProfile
from src.agents.triage.messages import (
    ask_cpf,
    ask_cpf_to_continue,
    ask_dob,
    ask_intent,
    auth_failed_final,
    auth_retry,
    farewell,
    greeting,
    input_blocked,
    invalid_cpf,
    invalid_dob,
    repository_unavailable,
    unknown_intent,
    welcome,
)
from src.agents.triage.rules import extract_triage_fields
from src.config.logging import get_logger
from src.config.settings import LLMProvider, Settings, get_settings
from src.domain.exceptions import DataRepositoryError, InvalidInputError
from src.domain.normalizers import normalize_birth_date, normalize_cpf
from src.guardrails.runner import build_llm_retry, execute_with_output_retry, run_input_guardrails
from src.repositories.client_repo import ClientRepository

logger = get_logger(__name__)

MAX_AUTH_ATTEMPTS = 3


def _safe_triage_reply(text: str, state: BankAgentState) -> str:
    """Passa a resposta da Triagem pelo Output Guardrail (anti-enumeracao e persona)."""
    final_text, _ = execute_with_output_retry(
        agent_name="triage",
        initial_response=text,
        state=state,
        retry_fn=build_llm_retry(),
    )
    return final_text


def _get_last_human_text(state: BankAgentState) -> str | None:
    """Última fala do cliente, se a mensagem mais recente for dele."""
    messages = state.get("messages") or []
    if messages and isinstance(messages[-1], HumanMessage):
        content = messages[-1].content
        return content if isinstance(content, str) else str(content)
    return None


def _pause_with_reply(
    reply_text: str,
    state: BankAgentState,
    *,
    next_step: Literal["collect_cpf", "collect_dob", "collect_intent"],
    extra_updates: dict[str, Any] | None = None,
) -> Command[Any]:
    """Envia a pergunta, grava a próxima etapa e pausa em triage_wait até a resposta."""
    safe_reply = _safe_triage_reply(reply_text, state)
    updates: dict[str, Any] = {
        "messages": [AIMessage(content=safe_reply)],
        "triage_step": next_step,
        "active_agent": "triage",
    }
    if extra_updates:
        updates.update(extra_updates)
    return Command(goto="triage_wait", update=updates)


def build_triage_nodes(
    *,
    client_repo: ClientRepository | None = None,
    llm: BaseChatModel | None = None,
    llm_factory: Callable[[], BaseChatModel] | None = None,
    llm_provider: LLMProvider | None = None,
    settings: Settings | None = None,
) -> tuple[Callable[[BankAgentState], Command[Any]], Callable[[BankAgentState], Command[Any]]]:
    """Cria os nos (triage, triage_wait) para execucao step-by-step com interrupt()."""
    cfg = settings or get_settings()
    repo = client_repo or ClientRepository(cfg.data_path / "clientes.csv")

    def triage_wait_node(state: BankAgentState) -> Command[Any]:
        """Pausa no breakpoint do LangGraph aguardando a proxima resposta do cliente."""
        step = state.get("triage_step", "collect_cpf")
        user_input = interrupt({"step": step})
        return Command(
            goto="triage",
            update={"messages": [HumanMessage(content=str(user_input))]},
        )

    def triage_node(state: BankAgentState) -> Command[Any]:
        """Executa o fluxo step-by-step da Triagem com guardrails de entrada e saida."""
        if state.get("session_ended"):
            return Command(goto=END)

        triage_step = state.get("triage_step", "greet")
        user_text = _get_last_human_text(state)

        if triage_step == "greet" and user_text is None:
            return _pause_with_reply(greeting(), state, next_step="collect_cpf")

        if user_text is None:
            if state.get("authenticated"):
                client_name = (state.get("client_data") or {}).get("nome", "")
                first_name = client_name.split()[0] if client_name else ""
                return _pause_with_reply(
                    ask_intent(first_name),
                    state,
                    next_step="collect_intent",
                )
            return _pause_with_reply(
                ask_cpf_to_continue(),
                state,
                next_step="collect_cpf",
            )

        guard_in = run_input_guardrails("triage", user_text, state)
        if not guard_in.allowed:
            fallback_msg = guard_in.safe_fallback_message or input_blocked()
            if any(v.rule_id == "IN_TRIAGE_MAX_ATTEMPTS" for v in guard_in.violations):
                return build_end_command(fallback_msg, reason="auth_failed_max_attempts")
            next_step: Literal["collect_cpf", "collect_dob", "collect_intent"] = (
                "collect_intent"
                if state.get("authenticated")
                else ("collect_dob" if state.get("collected_cpf") else "collect_cpf")
            )
            return _pause_with_reply(fallback_msg, state, next_step=next_step)

        sanitized_text = guard_in.sanitized_text or user_text
        effective_step = "collect_cpf" if triage_step == "greet" else triage_step

        extracted = extract_triage_fields(
            sanitized_text,
            effective_step,
            resolve_llm(
                llm=llm,
                llm_factory=llm_factory,
                llm_provider=llm_provider,
                settings=cfg,
            ),
        )

        if extracted.intent == "end":
            return build_end_command(_safe_triage_reply(farewell(), state), reason="user_requested")

        pending_intent = state.get("pending_intent")
        if extracted.intent in {"credit", "exchange"}:
            pending_intent = extracted.intent

        if state.get("authenticated"):
            if pending_intent in {"credit", "exchange"}:
                logger.info("Handoff implicito: triage -> %s", pending_intent)
                return Command(
                    goto=pending_intent,
                    update={
                        "active_agent": pending_intent,
                        "pending_intent": None,
                        "triage_step": "collect_intent",
                    },
                )
            return _pause_with_reply(
                unknown_intent(),
                state,
                next_step="collect_intent",
                extra_updates={"pending_intent": None},
            )

        collected_cpf = state.get("collected_cpf")
        collected_dob = state.get("collected_dob")

        if collected_cpf is None:
            candidate_cpf = extracted.cpf
            if candidate_cpf is None and effective_step == "collect_cpf":
                digits_only = re.sub(r"\D", "", sanitized_text)
                if digits_only:
                    candidate_cpf = sanitized_text

            if candidate_cpf is None:
                return _pause_with_reply(
                    ask_cpf(),
                    state,
                    next_step="collect_cpf",
                    extra_updates={"pending_intent": pending_intent},
                )

            try:
                collected_cpf = normalize_cpf(candidate_cpf)
            except InvalidInputError:
                return _pause_with_reply(
                    invalid_cpf(),
                    state,
                    next_step="collect_cpf",
                    extra_updates={"pending_intent": pending_intent},
                )

        if collected_dob is None:
            candidate_dob = extracted.data_nascimento
            if candidate_dob is None and effective_step == "collect_dob":
                candidate_dob = sanitized_text

            if candidate_dob is None:
                return _pause_with_reply(
                    ask_dob(),
                    state,
                    next_step="collect_dob",
                    extra_updates={
                        "collected_cpf": collected_cpf,
                        "pending_intent": pending_intent,
                    },
                )

            try:
                collected_dob = normalize_birth_date(candidate_dob)
            except InvalidInputError:
                return _pause_with_reply(
                    invalid_dob(),
                    state,
                    next_step="collect_dob",
                    extra_updates={
                        "collected_cpf": collected_cpf,
                        "pending_intent": pending_intent,
                    },
                )

        try:
            client = repo.find_by_cpf_and_dob(collected_cpf, collected_dob)
        except DataRepositoryError:
            logger.error("Erro ao consultar base de clientes durante autenticacao na Triagem.")
            return _pause_with_reply(
                repository_unavailable(),
                state,
                next_step="collect_cpf",
                extra_updates={
                    "collected_cpf": None,
                    "collected_dob": None,
                    "pending_intent": pending_intent,
                },
            )

        if client is None:
            attempts = int(state.get("auth_attempts", 0)) + 1
            remaining = MAX_AUTH_ATTEMPTS - attempts
            logger.info("Falha de autenticacao na Triagem: tentativa %s/%s", attempts, MAX_AUTH_ATTEMPTS)

            if attempts >= MAX_AUTH_ATTEMPTS:
                return Command(
                    goto=END,
                    update={
                        "messages": [AIMessage(content=_safe_triage_reply(auth_failed_final(), state))],
                        "auth_attempts": attempts,
                        "authenticated": False,
                        "collected_cpf": None,
                        "collected_dob": None,
                        "session_ended": True,
                        "end_reason": "auth_failed_max_attempts",
                    },
                )

            return _pause_with_reply(
                auth_retry(remaining),
                state,
                next_step="collect_cpf",
                extra_updates={
                    "auth_attempts": attempts,
                    "collected_cpf": None,
                    "collected_dob": None,
                    "pending_intent": pending_intent,
                },
            )

        profile: ClientProfile = {
            "cpf": client.cpf,
            "nome": client.nome,
            "data_nascimento": client.data_nascimento,
            "limite_atual": client.limite_atual,
            "score_credito": client.score_credito,
        }

        if pending_intent in {"credit", "exchange"}:
            logger.info(
                "Cliente autenticado com intencao antecipada; handoff implicito triage -> %s",
                pending_intent,
            )
            return Command(
                goto=pending_intent,
                update={
                    "authenticated": True,
                    "client_data": profile,
                    "active_agent": pending_intent,
                    "pending_intent": None,
                    "triage_step": "collect_intent",
                    "collected_cpf": client.cpf,
                    "collected_dob": client.data_nascimento,
                },
            )

        auth_state_preview: BankAgentState = {
            **state,
            "authenticated": True,
            "client_data": profile,
        }
        return _pause_with_reply(
            welcome(client.nome.split()[0]),
            auth_state_preview,
            next_step="collect_intent",
            extra_updates={
                "authenticated": True,
                "client_data": profile,
                "collected_cpf": client.cpf,
                "collected_dob": client.data_nascimento,
                "pending_intent": None,
            },
        )

    return triage_node, triage_wait_node
