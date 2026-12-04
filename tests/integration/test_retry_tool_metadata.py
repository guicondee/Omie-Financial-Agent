"""Tools chamadas no retry do guardrail entram no metadata da mensagem final.

Contexto: o Output Guardrail recusa uma resposta que cita número sem ter consultado a tool
(ex.: o modelo "chuta" um limite). O runner então faz UMA nova tentativa (retry) com um prompt
de correção. Estes testes provam que, se no retry o modelo consulta a tool e acerta, a tool
chamada no retry fica registrada na mensagem final (`response_metadata`), como se tivesse sido
chamada na primeira volta.

Sem esse registro, o guardrail não reconheceria a resposta corrigida como "com lastro".
Os testes chamam o nó direto (sem grafo) e o modelo é o `Scripted`.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from src.agents.credit import build_credit_node
from src.agents.exchange import build_exchange_node
from src.agents.state import create_initial_state
from src.domain.models import ExchangeQuote
from src.repositories.client_repo import ClientRepository
from tests.integration.scripted_llm import Scripted, tool_call

BANDS = (
    "score_min,score_max,limite_maximo\n"
    "0,299,1000.00\n"
    "300,499,3000.00\n"
    "500,699,7000.00\n"
    "700,849,15000.00\n"
    "850,1000,30000.00\n"
)


def test_credit_retry_tool_is_recorded_in_message_metadata(tmp_path: Path) -> None:
    """Crédito: o retry do guardrail chama check_credit_limit e a tool entra no metadata.

    Ana tem limite R$ 1.000. O "modelo" primeiro inventa R$ 9.000, o guardrail recusa, e no
    retry ele consulta a tool e escreve o valor certo (R$ 1.000).
    """
    csv_path = tmp_path / "clientes.csv"
    csv_path.write_text(
        "cpf,nome,data_nascimento,limite_atual,score_credito\n"
        "11122233344,Ana Clara Silva,1990-05-20,1000.00,250\n",
        encoding="utf-8",
    )
    (tmp_path / "score_limite.csv").write_text(BANDS, encoding="utf-8")
    llm = Scripted(
        [
            # Primeira volta: afirma valor sem consultar tool -> guardrail recusa.
            AIMessage(content="Seu limite de crédito é R$ 9.000,00."),
            # Retry: o modelo chama a consulta e depois copia o número do JSON.
            tool_call("check_credit_limit", {}, "retry-limit"),
            AIMessage(content="Seu limite de crédito disponível é R$ 1.000,00."),
        ]
    )
    node = build_credit_node(client_repo=ClientRepository(csv_path), llm=llm)
    state = create_initial_state()
    state["authenticated"] = True
    state["active_agent"] = "credit"
    state["client_data"] = {
        "cpf": "11122233344",
        "nome": "Ana Clara Silva",
        "data_nascimento": "1990-05-20",
        "limite_atual": 1000.0,
        "score_credito": 250,
    }
    state["messages"] = [HumanMessage(content="qual é o meu limite atual?")]

    result = node(state)

    assert isinstance(result, dict)
    message = result["messages"][-1]
    # A resposta final é a corrigida (R$ 1.000), e não a inventada (R$ 9.000).
    assert "R$ 1.000,00" in str(message.content)
    # A tool chamada SÓ no retry aparece no registro da mensagem final.
    assert message.response_metadata["tool_names"] == ["check_credit_limit"]
    recorded = message.response_metadata["tool_results"]
    assert recorded[0]["tool_name"] == "check_credit_limit"
    assert recorded[0]["output_data"]["limite_atual"] == 1000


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


def test_exchange_retry_tool_is_recorded_in_message_metadata() -> None:
    """Câmbio: o retry do guardrail chama get_exchange_rate e a tool entra no metadata.

    O "modelo" primeiro inventa "R$ 9,99", o guardrail recusa, e no retry ele consulta a
    cotação e copia os números certos (compra 5,82 e venda 5,84).
    """
    llm = Scripted(
        [
            # Primeira volta: cotação sem tool -> guardrail recusa.
            AIMessage(content="O dólar está R$ 9,99 na compra."),
            # Retry: o modelo consulta a cotação e copia os números do JSON.
            tool_call("get_exchange_rate", {"currency": "USD"}, "retry-quote"),
            AIMessage(content="A cotação do dólar é R$ 5,82 na compra e R$ 5,84 na venda."),
        ]
    )
    node = build_exchange_node(exchange_client=_FixedQuoteClient(), llm=llm)  # type: ignore[arg-type]
    state = create_initial_state()
    state["authenticated"] = True
    state["active_agent"] = "exchange"
    state["messages"] = [HumanMessage(content="qual a cotação do dólar?")]

    result = node(state)

    assert isinstance(result, dict)
    message = result["messages"][-1]
    # Resposta final corrigida e tool do retry registrada, como no teste do crédito.
    assert "R$ 5,82" in str(message.content)
    assert message.response_metadata["tool_names"] == ["get_exchange_rate"]
    assert message.response_metadata["tool_results"][0]["output_data"]["bid"] == 5.82
