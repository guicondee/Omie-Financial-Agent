"""Definicao do estado compartilhado do grafo multiagente do Banco Agil."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

AgentName = Literal["triage", "credit", "interview", "exchange"]
REANALYZE_INTENT = "reanalyze_limit"
TriageStep = Literal["greet", "collect_cpf", "collect_dob", "collect_intent"]


class ClientProfile(TypedDict):
    """Subconjunto tipado do cliente autenticado mantido no estado do grafo."""

    cpf: str
    nome: str
    data_nascimento: str
    limite_atual: float
    score_credito: int


class BankAgentState(TypedDict):
    """Estado compartilhado entre todos os nos do StateGraph do Banco Agil."""

    messages: Annotated[list[BaseMessage], add_messages]
    active_agent: AgentName
    authenticated: bool
    auth_attempts: int
    triage_step: TriageStep
    collected_cpf: str | None
    collected_dob: str | None
    pending_intent: str | None
    client_data: ClientProfile | None
    pending_limit_request: float | None
    session_ended: bool
    end_reason: str | None


def create_initial_state() -> BankAgentState:
    """Retorna o estado inicial padrao de uma nova sessao de atendimento."""
    return BankAgentState(
        messages=[],
        active_agent="triage",
        authenticated=False,
        auth_attempts=0,
        triage_step="greet",
        collected_cpf=None,
        collected_dob=None,
        pending_intent=None,
        client_data=None,
        pending_limit_request=None,
        session_ended=False,
        end_reason=None,
    )
