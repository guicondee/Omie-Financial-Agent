"""Nós de triagem: coleta passo a passo, pausa e autenticação.

A triagem não é ReAct. O modelo só extrai CPF, data e intenção da frase livre.
Quem valida, autentica e escolhe o próximo agente é este arquivo, em código.
Cada pergunta ao cliente pausa em triage_wait (interrupt) e a fala volta como
Command(resume=...), direto neste nó, sem passar de novo pelo route_entry.
"""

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
    """Envia a pergunta, grava a próxima etapa e pausa em triage_wait até a resposta.

    A frase passa pelo guardrail de saída antes de ir ao chat. O Command não encerra
    a conversa: ele entrega o turno ao triage_wait, que fica parado no interrupt().
    """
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
    """Cria os dois nós da triagem: triage decide, triage_wait só espera a fala.

    O ciclo de cada pergunta é triage -> triage_wait (pausa) -> triage (com a resposta).
    """
    cfg = settings or get_settings()
    repo = client_repo or ClientRepository(cfg.data_path / "clientes.csv")

    def triage_wait_node(state: BankAgentState) -> Command[Any]:
        """Pausa no breakpoint do LangGraph aguardando a próxima resposta do cliente.

        interrupt() devolve o controle ao Streamlit. A fala seguinte chega como
        Command(resume=...) e cai aqui, sem route_entry. O texto vira HumanMessage
        e o turno volta para o triage, que lê a etapa salva em triage_step.
        """
        # O step vai no payload da pausa para o painel saber qual pergunta está aberta.
        step = state.get("triage_step", "collect_cpf")
        user_input = interrupt({"step": step})
        return Command(
            goto="triage",
            update={"messages": [HumanMessage(content=str(user_input))]},
        )

    def triage_node(state: BankAgentState) -> Command[Any]:
        """Um turno da triagem. A etapa em triage_step diz o que ainda falta.

        Ordem de decisão, de cima para baixo. O primeiro return ganha:
          1. Sessão encerrada: para, sem responder.
          2. Sem fala do cliente: cumprimenta ou repete a pergunta e pausa.
          3. Guardrail de entrada. Bloqueio pausa de novo; 3 falhas já estouradas encerram.
          4. Extração da frase (LLM, regex se o modelo falhar). Intenção "end" encerra.
          5. Já autenticado: credit ou exchange faz o handoff; senão pergunta o assunto de novo.
          6. Sem CPF ou sem data: pede o que falta. Formato inválido não gasta tentativa.
          7. Busca no CSV. Erro de arquivo não gasta tentativa. Dados que não batem gastam.
          8. Autenticou: intenção já dita faz o handoff no mesmo turno; senão dá boas-vindas.
        """
        # Porta 1: a conversa já terminou. O grafo para aqui.
        if state.get("session_ended"):
            return Command(goto=END)

        # greet -> collect_cpf -> collect_dob -> collect_intent. O default cobre estado incompleto.
        triage_step = state.get("triage_step", "greet")
        user_text = _get_last_human_text(state)

        # Porta 2a: primeira entrada da conversa, ainda sem fala. Cumprimenta e pede o CPF.
        if triage_step == "greet" and user_text is None:
            return _pause_with_reply(greeting(), state, next_step="collect_cpf")

        # Porta 2b: o nó rodou sem fala nova (ex.: retomada sem mensagem). Repete a pergunta
        # da etapa em que a triagem estava, para o cliente não ficar sem resposta.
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

        # Porta 3: a fala passa pelo guardrail antes de qualquer extração ou consulta ao CSV.
        guard_in = run_input_guardrails("triage", user_text, state)
        if not guard_in.allowed:
            fallback_msg = guard_in.safe_fallback_message or input_blocked()
            # A 3ª falha de autenticação já foi contada num turno anterior. Aqui só encerra.
            if any(v.rule_id == "IN_TRIAGE_MAX_ATTEMPTS" for v in guard_in.violations):
                return build_end_command(fallback_msg, reason="auth_failed_max_attempts")
            # Outros bloqueios (injeção, texto vazio) não avançam nem voltam etapa:
            # a próxima pausa fica onde o cliente já estava.
            next_step: Literal["collect_cpf", "collect_dob", "collect_intent"] = (
                "collect_intent"
                if state.get("authenticated")
                else ("collect_dob" if state.get("collected_cpf") else "collect_cpf")
            )
            return _pause_with_reply(fallback_msg, state, next_step=next_step)

        sanitized_text = guard_in.sanitized_text or user_text
        # No cumprimento o cliente ainda não tem etapa de coleta. A primeira fala vale como CPF,
        # para "meu CPF é ..." dito logo de cara não ser ignorado.
        effective_step = "collect_cpf" if triage_step == "greet" else triage_step

        # Porta 4: o modelo lê a frase e devolve CPF, data e intenção. Se ele falhar, a regex
        # de extract_triage_fields faz o mesmo. O resultado não autentica ninguém sozinho.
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

        # "encerrar", "tchau" e equivalentes saem agora, mesmo no meio da coleta.
        if extracted.intent == "end":
            return build_end_command(_safe_triage_reply(farewell(), state), reason="user_requested")

        # Intenção dita antes de autenticar fica guardada. "quero o dólar, meu CPF é ..."
        # autentica e já cai no câmbio, sem perguntar o assunto de novo.
        pending_intent = state.get("pending_intent")
        if extracted.intent in {"credit", "exchange"}:
            pending_intent = extracted.intent

        # Porta 5: cliente já autenticado. Com assunto claro, o handoff é neste mesmo turno.
        # active_agent vai no update para a próxima fala começar no agente certo.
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
            # Assunto não reconhecido: pergunta de novo e esquece a intenção anterior.
            return _pause_with_reply(
                unknown_intent(),
                state,
                next_step="collect_intent",
                extra_updates={"pending_intent": None},
            )

        # Daqui para baixo o cliente ainda não autenticou. CPF e data podem ter vindo
        # neste turno ou em turnos anteriores (collected_* já gravados no estado).
        collected_cpf = state.get("collected_cpf")
        collected_dob = state.get("collected_dob")

        # Porta 6a: ainda sem CPF. O extrator manda o campo; se não achar e a etapa é
        # esta, o texto cru entra como candidato para o normalizador rejeitar o formato.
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
                # Formato ruim (curto, longo, letras) pede de novo e não conta tentativa.
                return _pause_with_reply(
                    invalid_cpf(),
                    state,
                    next_step="collect_cpf",
                    extra_updates={"pending_intent": pending_intent},
                )

        # Porta 6b: CPF já válido, falta a data. Mesma regra: formato inválido não gasta tentativa.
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

        # Porta 7: CPF e data válidos. A consulta exige os dois juntos. None = não achou o cliente.
        try:
            client = repo.find_by_cpf_and_dob(collected_cpf, collected_dob)
        except DataRepositoryError:
            # CSV ilegível não é culpa do cliente: avisa, zera a coleta e não gasta tentativa.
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
            # Dados não batem com nenhum cliente. Isso sim gasta uma das 3 tentativas.
            attempts = int(state.get("auth_attempts", 0)) + 1
            remaining = MAX_AUTH_ATTEMPTS - attempts
            logger.info("Falha de autenticacao na Triagem: tentativa %s/%s", attempts, MAX_AUTH_ATTEMPTS)

            if attempts >= MAX_AUTH_ATTEMPTS:
                # A 3ª falha encerra. A resposta passa pelo guardrail de saída antes do END.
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

            # Ainda há tentativa: zera CPF e data para a próxima começar do zero.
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

        # Porta 8: achou o cliente. O perfil vai para client_data, que crédito e entrevista leem.
        profile: ClientProfile = {
            "cpf": client.cpf,
            "nome": client.nome,
            "data_nascimento": client.data_nascimento,
            "limite_atual": client.limite_atual,
            "score_credito": client.score_credito,
        }

        if pending_intent in {"credit", "exchange"}:
            # Intenção antecipada: autentica e entrega o turno ao agente no mesmo invoke.
            # O cliente não vê a troca. Quem responde é o crédito ou o câmbio.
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

        # Sem assunto ainda: boas-vindas pelo primeiro nome e pausa pedindo crédito ou câmbio.
        # O estado passado ao guardrail já vai autenticado, porque esta frase sai depois
        # do login. Sem isso, a checagem de "antes de autenticar" ainda valeria para ela.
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
