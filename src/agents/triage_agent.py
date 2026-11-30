"""Agente de Triagem (LangChain step-by-step + breakpoints interrupt() + guardrails)."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from src.agents.common_tools import build_end_command
from src.agents.prompts import TRIAGE_EXTRACTION_SYSTEM_PROMPT
from src.agents.state import BankAgentState, ClientProfile
from src.config.llm import get_llm
from src.config.logging import get_logger
from src.config.settings import LLMProvider, Settings, get_settings
from src.domain.exceptions import DataRepositoryError, InvalidInputError, LLMConfigurationError
from src.domain.normalizers import normalize_birth_date, normalize_cpf, normalize_text
from src.guardrails.runner import build_llm_retry, execute_with_output_retry, run_input_guardrails
from src.repositories.client_repo import ClientRepository

logger = get_logger(__name__)

MAX_AUTH_ATTEMPTS = 3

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

    def _resolve_llm() -> BaseChatModel:
        if llm is not None:
            return llm
        if llm_factory is not None:
            return llm_factory()
        return get_llm(provider=llm_provider, settings=cfg)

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

        # Passo 1: Saudacao inicial quando ainda nao ha mensagem do cliente
        if triage_step == "greet" and user_text is None:
            greeting = (
                "Olá! Seja bem-vindo(a) ao Banco Ágil. "
                "Para iniciarmos seu atendimento com segurança, por favor informe seu CPF."
            )
            return _pause_with_reply(greeting, state, next_step="collect_cpf")

        # Caso ja esteja autenticado sem nova mensagem (ex: retorno explicito para coletar intencao)
        if user_text is None:
            if state.get("authenticated"):
                client_name = (state.get("client_data") or {}).get("nome", "")
                first_name = client_name.split()[0] if client_name else ""
                prefix = f"{first_name}, como" if first_name else "Como"
                return _pause_with_reply(
                    f"{prefix} posso ajudar você hoje? Posso auxiliar com limite de crédito "
                    "ou cotação de moedas.",
                    state,
                    next_step="collect_intent",
                )
            return _pause_with_reply(
                "Para continuar, por favor informe seu CPF.",
                state,
                next_step="collect_cpf",
            )

        # Input Guardrail (antes do processamento)
        guard_in = run_input_guardrails("triage", user_text, state)
        if not guard_in.allowed:
            fallback_msg = guard_in.safe_fallback_message or (
                "Não foi possível processar essa mensagem. Por favor, tente novamente."
            )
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

        # Extracao estruturada via LangChain (+ fallback regex)
        extracted = extract_triage_fields(sanitized_text, effective_step, _resolve_llm())

        # Regra global: encerramento a qualquer momento
        if extracted.intent == "end":
            farewell = _safe_triage_reply(
                "Agradecemos o contato com o Banco Ágil! Sempre que precisar, estaremos à disposição. Até logo!",
                state,
            )
            return build_end_command(farewell, reason="user_requested")

        # Preserva intencao mencionada antes ou depois da autenticacao
        pending_intent = state.get("pending_intent")
        if extracted.intent in {"credit", "exchange"}:
            pending_intent = extracted.intent

        # Fluxo pos-autenticacao: identificacao de assunto + handoff implicito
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
                "No momento posso ajudar você com consultas e aumento de limite de crédito "
                "ou cotação de moedas em tempo real. Com qual desses assuntos posso ajudar?",
                state,
                next_step="collect_intent",
                extra_updates={"pending_intent": None},
            )

        # Fluxo pre-autenticacao: coleta e normalizacao de CPF e data de nascimento
        collected_cpf = state.get("collected_cpf")
        collected_dob = state.get("collected_dob")

        if collected_cpf is None:
            candidate_cpf = extracted.cpf
            if candidate_cpf is None and effective_step == "collect_cpf":
                # Verifica se o usuario digitou algo numerico invalido como CPF
                digits_only = re.sub(r"\D", "", sanitized_text)
                if digits_only:
                    candidate_cpf = sanitized_text

            if candidate_cpf is None:
                return _pause_with_reply(
                    "Para iniciarmos com segurança, por favor informe seu CPF (11 dígitos).",
                    state,
                    next_step="collect_cpf",
                    extra_updates={"pending_intent": pending_intent},
                )

            try:
                collected_cpf = normalize_cpf(candidate_cpf)
            except InvalidInputError:
                return _pause_with_reply(
                    "Não consegui reconhecer um CPF válido. Por favor, informe os 11 dígitos "
                    "do seu CPF (por exemplo, 123.456.789-01).",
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
                    "Obrigado! Agora, por favor, informe sua data de nascimento no formato DD/MM/AAAA.",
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
                    "Não consegui validar a data de nascimento informada. "
                    "Por favor, informe no formato DD/MM/AAAA (por exemplo, 15/03/1990).",
                    state,
                    next_step="collect_dob",
                    extra_updates={
                        "collected_cpf": collected_cpf,
                        "pending_intent": pending_intent,
                    },
                )

        # Validacao contra data/clientes.csv
        try:
            client = repo.find_by_cpf_and_dob(collected_cpf, collected_dob)
        except DataRepositoryError:
            logger.error("Erro ao consultar base de clientes durante autenticacao na Triagem.")
            return _pause_with_reply(
                "Estamos enfrentando uma instabilidade temporária ao validar seus dados. "
                "Por favor, tente novamente em instantes informando seu CPF ou me avise se "
                "preferir encerrar o atendimento.",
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
                farewell = _safe_triage_reply(
                    "Não foi possível confirmar sua identidade após três tentativas consecutivas. "
                    "Por segurança, vamos encerrar este atendimento por aqui. Quando quiser, "
                    "você pode tentar novamente mais tarde ou entrar em contato pelos nossos "
                    "canais oficiais do Banco Ágil. Até logo!",
                    state,
                )
                return Command(
                    goto=END,
                    update={
                        "messages": [AIMessage(content=farewell)],
                        "auth_attempts": attempts,
                        "authenticated": False,
                        "collected_cpf": None,
                        "collected_dob": None,
                        "session_ended": True,
                        "end_reason": "auth_failed_max_attempts",
                    },
                )

            tentativa_label = "tentativa" if remaining == 1 else "tentativas"
            retry_msg = (
                f"Os dados informados não conferem com nosso cadastro. "
                f"Você ainda tem {remaining} {tentativa_label}. "
                "Por favor, informe novamente seu CPF para tentarmos mais uma vez."
            )
            return _pause_with_reply(
                retry_msg,
                state,
                next_step="collect_cpf",
                extra_updates={
                    "auth_attempts": attempts,
                    "collected_cpf": None,
                    "collected_dob": None,
                    "pending_intent": pending_intent,
                },
            )

        # Autenticacao bem-sucedida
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

        first_name = client.nome.split()[0]
        auth_state_preview: BankAgentState = {
            **state,
            "authenticated": True,
            "client_data": profile,
        }
        welcome_msg = (
            f"Olá, {first_name}! Sua identidade foi confirmada com sucesso. "
            "Como posso ajudar você hoje? Posso auxiliar com limite de crédito "
            "ou cotação de moedas."
        )
        return _pause_with_reply(
            welcome_msg,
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
