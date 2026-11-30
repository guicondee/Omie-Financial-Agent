"""Montagem do StateGraph principal do Banco Agil com roteador de seguranca."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from src.agents.credit_agent import build_credit_node
from src.agents.exchange_agent import build_exchange_node
from src.agents.state import AgentName, BankAgentState
from src.agents.triage_agent import build_triage_nodes
from src.config.logging import get_logger
from src.config.settings import LLMProvider, Settings, get_settings
from src.repositories.client_repo import ClientRepository
from src.services.exchange_service import ExchangeService

logger = get_logger(__name__)

NodeFn = Callable[[BankAgentState], dict[str, Any] | Command[Any]]


def route_entry(state: BankAgentState) -> str:
    """Roteador deterministico de entrada com guardrail de sessao e autenticacao (CA-000.3)."""
    if state.get("session_ended"):
        return END

    if not state.get("authenticated", False):
        if state.get("active_agent", "triage") != "triage":
            logger.warning(
                "Guardrail de roteamento: acesso bloqueado a '%s' sem autenticacao; redirecionando para 'triage'.",
                state.get("active_agent"),
            )
        return "triage"

    target: AgentName = state.get("active_agent", "triage")
    if target in {"triage", "credit", "interview", "exchange"}:
        return target
    return "triage"


def _make_placeholder_node(agent_label: str) -> NodeFn:
    def _node(state: BankAgentState) -> dict[str, Any]:
        client_name = (state.get("client_data") or {}).get("nome", "")
        first_name = client_name.split()[0] if client_name else ""
        greeting = f"{first_name}, sua" if first_name else "Sua"
        return {
            "messages": [
                AIMessage(
                    content=(
                        f"{greeting} solicitação de {agent_label} foi recebida no Banco Ágil! "
                        "Esse módulo será ativado nos próximos passos da implementação."
                    )
                )
            ]
        }

    return _node


def build_bank_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    llm: BaseChatModel | None = None,
    llm_provider: LLMProvider | None = None,
    settings: Settings | None = None,
    client_repo: ClientRepository | None = None,
    exchange_service: ExchangeService | None = None,
    triage_node: NodeFn | None = None,
    triage_wait_node: NodeFn | None = None,
    exchange_node: NodeFn | None = None,
    credit_node: NodeFn | None = None,
    interview_node: NodeFn | None = None,
) -> CompiledStateGraph[Any]:
    """Compila o StateGraph unificado do Banco Agil."""
    cfg = settings or get_settings()
    default_triage, default_triage_wait = build_triage_nodes(
        client_repo=client_repo,
        llm=llm,
        llm_provider=llm_provider,
        settings=cfg,
    )

    builder = StateGraph(BankAgentState)

    builder.add_node("triage", triage_node or default_triage)
    builder.add_node("triage_wait", triage_wait_node or default_triage_wait)
    builder.add_node(
        "exchange",
        exchange_node or build_exchange_node(service=exchange_service),
    )
    builder.add_node(
        "credit",
        credit_node or build_credit_node(client_repo=client_repo, settings=cfg),
    )
    builder.add_node("interview", interview_node or _make_placeholder_node("entrevista financeira"))

    builder.add_conditional_edges(
        START,
        route_entry,
        {
            "triage": "triage",
            "exchange": "exchange",
            "credit": "credit",
            "interview": "interview",
            END: END,
        },
    )

    return builder.compile(checkpointer=checkpointer)


# Grafo sem checkpointer para o LangGraph Studio (`langgraph dev`).
# O Streamlit compila outra instância com PostgresSaver.
graph = build_bank_graph()
