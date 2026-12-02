"""Fluxo Triagem -> Cambio, erros da AwesomeAPI e encerramento (CA-002.5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import respx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.agents.exchange import build_exchange_node
from src.agents.graph import build_bank_graph
from src.agents.react_support import history_for_model
from src.agents.state import create_initial_state
from src.agents.triage.rules import TriageExtraction, extract_triage_fallback
from src.domain.models import ExchangeQuote
from src.domain.normalizers import normalize_text
from src.services.exchange_service import ExchangeService, find_currency_in_text
from tests.integration.test_triage_flow import _seed_repo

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


def _message_text(message: BaseMessage) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)


class _StructuredTriage:
    def invoke(self, messages: list[Any]) -> TriageExtraction:
        user_msg = _message_text(messages[-1]).split("Mensagem do cliente:", 1)[-1].strip()
        return extract_triage_fallback(user_msg)


class _ExchangeChatLLM:
    """Falso offline: a triagem extrai campos e o cambio devolve tool_calls roteirizados."""

    def with_structured_output(self, _schema: type[TriageExtraction]) -> _StructuredTriage:
        return _StructuredTriage()

    def bind_tools(self, _tools: list[Any]) -> _ExchangeChatLLM:
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        humans = [message for message in messages if isinstance(message, HumanMessage)]
        last_human = _message_text(humans[-1]) if humans else ""
        normalized = normalize_text(last_human)
        if _wants_end(normalized):
            return _tool_message(
                "end_conversation",
                {"reason": "exchange_completed"},
                "call-end",
                (
                    "Foi um prazer atender você no Banco Ágil. "
                    "A consulta de cotação está encerrada. Até a próxima!"
                ),
            )
        if _wants_credit(normalized):
            return _tool_message(
                "transfer_to_credit",
                {"reason": "cliente pediu limite"},
                "call-credit",
                "",
            )

        last_human_index = max(
            (index for index, message in enumerate(messages) if isinstance(message, HumanMessage)),
            default=-1,
        )
        later_tools = [
            message
            for message in messages[last_human_index + 1 :]
            if isinstance(message, ToolMessage)
        ]
        if later_tools:
            payload = json.loads(_message_text(later_tools[-1]))
            return AIMessage(content=_reply_from_tool(payload))

        currency = "USD"
        for message in humans:
            found = find_currency_in_text(_message_text(message))
            if found:
                currency = found
        return _tool_message("get_exchange_rate", {"currency": currency}, "call-quote", "")


def _tool_message(name: str, args: dict[str, Any], call_id: str, content: str) -> AIMessage:
    return AIMessage(
        content=content,
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def _wants_end(normalized: str) -> bool:
    if normalized in {"obrigado", "obrigada", "valeu", "ok"}:
        return True
    hints = ("encerrar", "pode sair", "tchau", "ate logo", "so isso", "era so")
    return any(hint in normalized for hint in hints)


def _wants_credit(normalized: str) -> bool:
    if find_currency_in_text(normalized):
        return False
    hints = ("limite", "credito", "aumento", "score", "cartao")
    return any(hint in normalized for hint in hints)


def _reply_from_tool(payload: dict[str, Any]) -> str:
    status = str(payload.get("status") or "")
    if status == "ok":
        return (
            f"A cotação atual de {payload.get('name', 'moeda')} é "
            f"{payload['bid_brl']} na compra e {payload['ask_brl']} na venda, "
            f"com variação de {payload.get('pct_change')} no dia. "
            f"Atualização: {payload.get('updated_at')}. "
            "Se quiser outra moeda, falar sobre limite de crédito ou encerrar, é só dizer."
        )
    if status == "unsupported_currency":
        return (
            "Não encontrei cotação para a moeda informada. "
            "Posso consultar dólar (USD), euro (EUR), libra (GBP) ou peso argentino (ARS)."
        )
    return (
        "O serviço de cotação em tempo real está temporariamente indisponível. "
        "Podemos tentar de novo em instantes ou seguir com seu limite de crédito."
    )


def _last_ai(graph, config) -> str:
    messages = graph.get_state(config).values.get("messages", [])
    ai_messages = [
        message
        for message in messages
        if isinstance(message, AIMessage) and str(message.content).strip()
    ]
    return str(ai_messages[-1].content) if ai_messages else ""


def _graph(tmp_path: Path, transport: httpx.BaseTransport | None = None):
    client = httpx.Client(transport=transport) if transport else httpx.Client()
    graph = build_bank_graph(
        checkpointer=InMemorySaver(),
        llm=_ExchangeChatLLM(),  # type: ignore[arg-type]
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
    node = build_exchange_node(service=_FixedQuoteService(), llm=_ExchangeChatLLM())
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
    node = build_exchange_node(service=_FixedQuoteService(), llm=_ExchangeChatLLM())
    state = create_initial_state()
    state["authenticated"] = True
    state["active_agent"] = "exchange"
    state["messages"] = [HumanMessage(content="quero falar do meu limite")]

    result = node(state)

    assert isinstance(result, Command)
    assert result.goto == "credit"
    assert result.update["active_agent"] == "credit"


class _FixedQuoteService:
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
