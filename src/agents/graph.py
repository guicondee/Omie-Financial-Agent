"""Montagem do StateGraph principal do Banco Agil com roteador de seguranca."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from src.agents.credit import build_credit_node
from src.agents.exchange import build_exchange_node
from src.agents.interview import build_interview_node
from src.agents.state import AgentName, BankAgentState
from src.agents.triage import build_triage_nodes
from src.config.logging import get_logger
from src.config.settings import LLMProvider, Settings, get_settings
from src.repositories.client_repo import ClientRepository
from src.services.awesomeapi import AwesomeApiClient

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


def build_bank_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    llm: BaseChatModel | None = None,
    llm_provider: LLMProvider | None = None,
    settings: Settings | None = None,
    client_repo: ClientRepository | None = None,
    exchange_client: AwesomeApiClient | None = None,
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
        exchange_node
        or build_exchange_node(
            exchange_client=exchange_client,
            llm=llm,
            llm_provider=llm_provider,
            settings=cfg,
        ),
    )
    builder.add_node(
        "credit",
        credit_node
        or build_credit_node(
            client_repo=client_repo,
            llm=llm,
            llm_provider=llm_provider,
            settings=cfg,
        ),
    )
    builder.add_node(
        "interview",
        interview_node
        or build_interview_node(
            client_repo=client_repo,
            llm=llm,
            llm_provider=llm_provider,
            settings=cfg,
        ),
    )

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
