"""Fluxo Triagem -> Cambio, erros da AwesomeAPI e encerramento (CA-002.5)."""

from __future__ import annotations

from pathlib import Path

import httpx
import respx
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.agents.graph import build_bank_graph
from src.agents.state import create_initial_state
from src.services.exchange_service import ExchangeService
from tests.integration.test_triage_flow import _FakeTriageLLM, _seed_repo

AWESOME_USD = "https://economia.awesomeapi.com.br/json/last/USD-BRL"


def _usd_payload() -> dict:
    return {
        "USDBRL": {
            "code": "USD",
            "codein": "BRL",
            "name": "Dólar Americano/Real Brasileiro",
            "bid": "5.82",
            "ask": "5.84",
            "pctChange": "0.15",
            "high": "5.90",
            "low": "5.70",
            "create_date": "2026-11-29 18:00:00",
        }
    }


def _last_ai(graph, config) -> str:
    messages = graph.get_state(config).values.get("messages", [])
    ai_messages = [message for message in messages if isinstance(message, AIMessage)]
    return str(ai_messages[-1].content) if ai_messages else ""


def _graph(tmp_path: Path, transport: httpx.BaseTransport | None = None):
    client = httpx.Client(transport=transport) if transport else httpx.Client()
    graph = build_bank_graph(
        checkpointer=InMemorySaver(),
        llm=_FakeTriageLLM(),  # type: ignore[arg-type]
        client_repo=_seed_repo(tmp_path),
        exchange_service=ExchangeService(client=client),
    )
    config = {"configurable": {"thread_id": "exchange-flow"}}
    return graph, config


@respx.mock
def test_triage_to_exchange_quote_then_end(tmp_path: Path) -> None:
    respx.get(AWESOME_USD).mock(return_value=httpx.Response(200, json=_usd_payload()))
    graph, config = _graph(tmp_path)

    graph.invoke(create_initial_state(), config=config)
    graph.invoke(
        Command(resume="Quero a cotação do dólar. CPF 222.333.444-55"),
        config=config,
    )
    graph.invoke(Command(resume="12/11/1985"), config=config)

    snapshot = graph.get_state(config)
    assert snapshot.values["active_agent"] == "exchange"
    assert snapshot.values["authenticated"] is True
    reply = _last_ai(graph, config).lower()
    assert "r$ 5,82" in reply
    assert "agente de" not in reply

    graph.invoke({"messages": [HumanMessage(content="obrigado, pode encerrar")]}, config=config)
    snapshot = graph.get_state(config)
    assert snapshot.values["session_ended"] is True
    assert snapshot.values["end_reason"] == "exchange_completed"
    assert "agente de" not in _last_ai(graph, config).lower()


@respx.mock
def test_exchange_reports_unavailable_api_without_crashing(tmp_path: Path) -> None:
    respx.get(AWESOME_USD).mock(return_value=httpx.Response(503))
    graph, config = _graph(tmp_path)
    graph.invoke(create_initial_state(), config=config)
    graph.invoke(Command(resume="Cotação do dólar, CPF 222.333.444-55"), config=config)
    graph.invoke(Command(resume="12/11/1985"), config=config)

    reply = _last_ai(graph, config).lower()
    assert "indisponível" in reply or "indisponivel" in reply
    assert graph.get_state(config).values["session_ended"] is False
