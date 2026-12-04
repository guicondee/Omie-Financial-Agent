"""Fluxo Triagem -> Cambio, erros da AwesomeAPI e encerramento (CA-002.5).

Como ler estes testes:
- Os testes de fluxo completo (`test_triage_to_exchange_quote_then_end` e
  `test_exchange_reports_unavailable_api_without_crashing`) usam o grafo real, o
  `AwesomeApiClient` real e o `respx`, que intercepta a chamada HTTP e devolve a resposta
  combinada no teste (200 com cotação ou 503). Nenhuma requisição sai para a internet.
- Os outros testes chamam o nó do câmbio direto (`node(state)`), sem o grafo, para olhar só
  o que ele devolve: um `dict` (resposta) ou um `Command` (passou a vez para outro agente).
- O modelo é o `Scripted`: a lista de respostas é a ordem das chamadas ao modelo.
"""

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

# URL que o AwesomeApiClient chama para o dólar. O respx intercepta exatamente esta.
AWESOME_USD = "https://economia.awesomeapi.com.br/json/last/USD-BRL"
# Falas prontas do "modelo" (o texto exato não importa, só o que o fluxo faz depois).
QUOTE = (
    "A cotação atual de Dólar Americano/Real Brasileiro é "
    "R$ 5,82 na compra e R$ 5,84 na venda."
)
UNAVAILABLE = "O serviço de cotação em tempo real está temporariamente indisponível."


def _usd_payload() -> dict:
    """Corpo JSON que a AwesomeAPI devolveria para USD-BRL (compra 5.82, venda 5.84)."""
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
    """Extração da triagem sem LLM: usa a regex de produção (`extract_triage_fallback`)."""

    def invoke(self, messages: list[Any]) -> TriageExtraction:
        user_msg = str(messages[-1].content).split("Mensagem do cliente:", 1)[-1].strip()
        return extract_triage_fallback(user_msg)


class _TriageAndTools:
    """LLM falso de duas faces: a triagem extrai por regex e o câmbio segue a lista roteirizada.

    `with_structured_output` é o caminho da triagem; `bind_tools` é o caminho do agente ReAct.
    """

    def __init__(self, replies: list[AIMessage]) -> None:
        self.scripted = Scripted(replies)

    def with_structured_output(self, _schema: type[TriageExtraction]) -> _StructuredTriage:
        return _StructuredTriage()

    def bind_tools(self, _tools: list[Any]) -> Scripted:
        return self.scripted


def _quote_then(*extra: AIMessage) -> list[AIMessage]:
    """Roteiro padrão do câmbio: (1) pede get_exchange_rate(USD), (2) escreve a cotação.
    As mensagens em `extra` entram depois, para turnos seguintes (ex.: end_conversation)."""
    return [tool_call("get_exchange_rate", {"currency": "USD"}, "quote"), AIMessage(content=QUOTE), *extra]


def _last_ai(graph, config) -> str:
    """Texto da última resposta do assistente que não seja vazia (ignora o pedido de tool)."""
    messages = graph.get_state(config).values.get("messages", [])
    ai_messages = [
        message
        for message in messages
        if isinstance(message, AIMessage) and str(message.content).strip()
    ]
    return str(ai_messages[-1].content) if ai_messages else ""


def _graph(tmp_path: Path, replies: list[AIMessage], transport: httpx.BaseTransport | None = None):
    """Monta o grafo real com o AwesomeApiClient de verdade. Devolve `(graph, config)`.

    A chamada HTTP é interceptada pelo `@respx.mock` do teste, então não há rede.
    O `config` leva o `thread_id` que mantém a mesma conversa entre os `graph.invoke`.
    """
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
    """Fluxo completo: triagem -> autenticação -> cotação do dólar -> encerramento.

    A API de cotação responde 200 (respx). Roteiro do modelo do câmbio:
      (1) pede get_exchange_rate, (2) escreve a cotação, (3) no turno seguinte pede end_conversation.
    Turnos do cliente (cada invoke abaixo):
      0. início (o grafo cumprimenta e pede o CPF)
      1. "Quero a cotação do dólar. CPF ..." -> a triagem guarda a intenção e o CPF
      2. data de nascimento                    -> autentica e vai para o câmbio, que cota
      3. "obrigado, pode encerrar"             -> o câmbio encerra a sessão
    """
    # A API de cotação "responde" 200 com os números do _usd_payload.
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

    # Já autenticado e dentro do câmbio, com a cotação na última resposta.
    snapshot = graph.get_state(config)
    assert snapshot.values["active_agent"] == "exchange"
    assert snapshot.values["authenticated"] is True
    reply = _last_ai(graph, config).lower()
    assert "r$ 5,82" in reply
    assert "agente de" not in reply

    # Turno 3: aqui o grafo NÃO está em interrupt (o cliente já saiu da triagem), por isso
    # a fala entra como mensagem nova em vez de Command(resume=...).
    graph.invoke({"messages": [HumanMessage(content="obrigado, pode encerrar")]}, config=config)
    snapshot = graph.get_state(config)
    assert snapshot.values["session_ended"] is True
    assert snapshot.values["end_reason"] == "exchange_completed"
    assert "agente de" not in _last_ai(graph, config).lower()


@respx.mock
def test_exchange_reports_unavailable_api_without_crashing(tmp_path: Path) -> None:
    """Se a API de cotação cai (HTTP 503), o câmbio avisa a indisponibilidade e a sessão segue.

    Roteiro do modelo: (1) pede get_exchange_rate, a tool falha, (2) escreve o aviso de indisponível.
    O teste garante que o erro HTTP não vira exceção nem encerra a conversa.
    """
    # A API "falha" com 503, simulando indisponibilidade do serviço.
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
    """Teste de unidade do histórico (não roda o grafo): o pedido de tool órfão sai do histórico.

    Mesma regra do teste equivalente em test_credit_flow.py: tool_call sem resposta da tool
    faz o DeepSeek responder 400, então `history_for_model` descarta essa mensagem.
    """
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
    """O nó do câmbio ainda cota normalmente quando o histórico traz um tool_call órfão.

    Chama o nó direto (sem grafo): o estado já vem com a mensagem órfã e, mesmo assim,
    o modelo roteirizado consegue pedir a cotação e responder.
    """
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
    """Câmbio -> Crédito: a tool transfer_to_credit faz o nó devolver um Command para o crédito.

    Chama o nó direto. Um `Command` (e não um `dict`) significa "passei a vez para outro
    agente": `goto` é o destino e `update` carrega o novo `active_agent`.
    """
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
    """Cliente de cotação falso (sem HTTP): devolve sempre USD 5,82 (compra) e 5,84 (venda)."""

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
