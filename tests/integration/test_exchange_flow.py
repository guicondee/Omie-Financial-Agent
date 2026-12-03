"""Fluxo Triagem -> Cambio, erros da AwesomeAPI e encerramento (CA-002.5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import respx
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.agents.exchange import build_exchange_node
from src.agents.graph import build_bank_graph
from src.agents.react_support import history_for_model
from src.agents.state import create_initial_state
from src.agents.triage.rules import TriageExtraction, extract_triage_fallback
from src.domain.models import ExchangeQuote
from src.services.awesomeapi import AwesomeApiClient
from tests.integration.scripted_llm import Scripted, tool_call
from tests.integration.test_triage_flow import _seed_repo

AWESOME_USD = "https://economia.awesomeapi.com.br/json/last/USD-BRL"
QUOTE = (
    "A cotação atual de Dólar Americano/Real Brasileiro é "
    "R$ 5,82 na compra e R$ 5,84 na venda."
)
UNAVAILABLE = "O serviço de cotação em tempo real está temporariamente indisponível."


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


class _StructuredTriage:
    def invoke(self, messages: list[Any]) -> TriageExtraction:
        user_msg = str(messages[-1].content).split("Mensagem do cliente:", 1)[-1].strip()
        return extract_triage_fallback(user_msg)


class _TriageAndTools:
    """A triagem extrai por regex. As tools do câmbio saem da lista roteirizada."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self.scripted = Scripted(replies)

    def with_structured_output(self, _schema: type[TriageExtraction]) -> _StructuredTriage:
        return _StructuredTriage()

    def bind_tools(self, _tools: list[Any]) -> Scripted:
        return self.scripted


def _quote_then(*extra: AIMessage) -> list[AIMessage]:
    return [tool_call("get_exchange_rate", {"currency": "USD"}, "quote"), AIMessage(content=QUOTE), *extra]


def _last_ai(graph, config) -> str:
    messages = graph.get_state(config).values.get("messages", [])
    ai_messages = [
        message
        for message in messages
        if isinstance(message, AIMessage) and str(message.content).strip()
    ]
    return str(ai_messages[-1].content) if ai_messages else ""


def _graph(tmp_path: Path, replies: list[AIMessage], transport: httpx.BaseTransport | None = None):
    client = httpx.Client(transport=transport) if transport else httpx.Client()
    graph = build_bank_graph(
        checkpointer=InMemorySaver(),
        llm=_TriageAndTools(replies),  # type: ignore[arg-type]
        client_repo=_seed_repo(tmp_path),
        exchange_client=AwesomeApiClient(client=client),
    )
    config = {"configurable": {"thread_id": "exchange-flow"}}
    return graph, config


@respx.mock
def test_triage_to_exchange_quote_then_end(tmp_path: Path) -> None:
    respx.get(AWESOME_USD).mock(return_value=httpx.Response(200, json=_usd_payload()))
    graph, config = _graph(
        tmp_path,
        _quote_then(tool_call("end_conversation", {"reason": "exchange_completed"}, "end")),
    )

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
    graph, config = _graph(
        tmp_path,
        [
            tool_call("get_exchange_rate", {"currency": "USD"}, "quote"),
            AIMessage(content=UNAVAILABLE),
        ],
    )
    graph.invoke(create_initial_state(), config=config)
    graph.invoke(Command(resume="Cotação do dólar, CPF 222.333.444-55"), config=config)
    graph.invoke(Command(resume="12/11/1985"), config=config)

    reply = _last_ai(graph, config).lower()
    assert "indisponível" in reply or "indisponivel" in reply
    assert graph.get_state(config).values["session_ended"] is False


def test_history_omits_tool_calls_without_responses() -> None:
    state = create_initial_state()
    state["messages"] = [
        HumanMessage(content="olá"),
        AIMessage(content="Como posso ajudar?"),
        HumanMessage(content="cotação"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_exchange_rate",
                    "args": {"currency": "USD"},
                    "id": "call-orphan",
                    "type": "tool_call",
                }
            ],
        ),
        HumanMessage(content="cotação do dólar"),
    ]
    history = history_for_model(state)
    assert [type(message).__name__ for message in history] == [
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
        "HumanMessage",
    ]
    assert all(not getattr(message, "tool_calls", None) for message in history)


def test_exchange_quotes_after_orphan_tool_call_in_history() -> None:
    node = build_exchange_node(exchange_client=_FixedQuoteClient(), llm=Scripted(_quote_then()))
    state = create_initial_state()
    state["authenticated"] = True
    state["active_agent"] = "exchange"
    state["client_data"] = {
        "cpf": "22233344455",
        "nome": "Bruno Henrique Costa",
        "data_nascimento": "1985-11-12",
        "limite_atual": 2500.0,
        "score_credito": 450,
    }
    state["messages"] = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_exchange_rate",
                    "args": {"currency": "USD"},
                    "id": "call-orphan",
                    "type": "tool_call",
                }
            ],
        ),
        HumanMessage(content="cotação do dólar"),
    ]

    result = node(state)

    assert isinstance(result, dict)
    reply = str(result["messages"][-1].content).lower()
    assert "r$ 5,82" in reply


def test_exchange_transfer_tool_hands_off_to_credit() -> None:
    node = build_exchange_node(
        exchange_client=_FixedQuoteClient(),
        llm=Scripted([tool_call("transfer_to_credit", {"reason": "cliente pediu limite"}, "credit")]),
    )
    state = create_initial_state()
    state["authenticated"] = True
    state["active_agent"] = "exchange"
    state["messages"] = [HumanMessage(content="quero falar do meu limite")]

    result = node(state)

    assert isinstance(result, Command)
    assert result.goto == "credit"
    assert result.update["active_agent"] == "credit"


class _FixedQuoteClient:
    def get_quote(self, currency: str = "USD") -> ExchangeQuote:
        return ExchangeQuote(
            code=currency,
            codein="BRL",
            name="Dólar Americano/Real Brasileiro",
            bid=5.82,
            ask=5.84,
            pct_change=0.15,
            high=5.90,
            low=5.70,
            updated_at="2026-11-29 18:00:00",
        )
