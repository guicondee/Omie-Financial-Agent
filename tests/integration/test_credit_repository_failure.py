"""CSV de clientes ilegível: o crédito responde instabilidade e não lança exceção (CA-003.12).

Como ler estes testes:
- Aqui não há grafo: o nó do crédito é chamado direto (`node(state)`) com um estado montado.
- O repositório é um `_BrokenClients`, cuja leitura de cliente SEMPRE falha, simulando um
  clientes.csv corrompido ou sem permissão.
- O modelo é o `Scripted`. O teste mostra que, mesmo com a tool falhando, o nó termina o turno
  com uma mensagem amigável (e não com uma exceção), registrando que a tool falhou.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from src.agents.credit import build_credit_node
from src.agents.credit.messages import CREDIT_UNAVAILABLE
from src.agents.state import BankAgentState, create_initial_state
from src.domain.exceptions import DataRepositoryError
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
# Fala pronta do "modelo" avisando a falha ao cliente.
INSTABILITY = "Tive uma instabilidade ao consultar seus dados agora. Podemos tentar de novo?"


class _BrokenClients(ClientRepository):
    """Repositório cujo clientes.csv não pode ser lido, nem na tool nem na releitura."""

    def find_by_cpf(self, cpf: str):  # type: ignore[override]
        raise DataRepositoryError("Falha simulada ao ler clientes.csv.")


def _state(text: str) -> BankAgentState:
    """Estado de uma conversa da Ana já autenticada no crédito, com `text` como fala do cliente."""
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
    state["messages"] = [HumanMessage(content=text)]
    return state


def _node(tmp_path: Path, replies: list[AIMessage]):
    """Monta só o nó do crédito, ligado ao repositório quebrado e ao `Scripted(replies)`.

    O CSV é escrito de verdade na pasta temporária (a leitura é que falha, por causa da
    subclasse `_BrokenClients`).
    """
    csv_path = tmp_path / "clientes.csv"
    csv_path.write_text(
        "cpf,nome,data_nascimento,limite_atual,score_credito\n"
        "11122233344,Ana Clara Silva,1990-05-20,1000.00,250\n",
        encoding="utf-8",
    )
    (tmp_path / "score_limite.csv").write_text(BANDS, encoding="utf-8")
    return build_credit_node(client_repo=_BrokenClients(csv_path), llm=Scripted(replies))


def test_limit_query_with_unreadable_csv_answers_instability(tmp_path: Path) -> None:
    """Consulta de limite com o CSV ilegível: responde "instabilidade" em vez de quebrar.

    Roteiro do modelo: (1) pede check_credit_limit, que falha; (2) escreve o aviso de instabilidade.
    """
    node = _node(tmp_path, [tool_call("check_credit_limit", {}, "c1"), AIMessage(content=INSTABILITY)])

    result = node(_state("qual é o meu limite atual?"))

    # Devolveu um dict (resposta normal) e continua no crédito, sem lançar exceção.
    assert isinstance(result, dict)
    assert result["active_agent"] == "credit"
    message = result["messages"][-1]
    assert INSTABILITY in str(message.content)
    # `tool_results` na mensagem é o registro do que a tool fez: aqui ela falhou (success=False).
    # É esse registro que o Output Guardrail usa para saber se a resposta tem lastro.
    recorded = message.response_metadata["tool_results"]
    assert recorded[0]["tool_name"] == "check_credit_limit"
    assert recorded[0]["success"] is False


def test_increase_with_unreadable_csv_answers_instability(tmp_path: Path) -> None:
    """Pedido de aumento com o CSV ilegível: responde instabilidade e não deixa pedido pendente.

    Roteiro do modelo: (1) pede request_credit_limit_increase(5000), que falha; (2) avisa a falha.
    Como o pedido não foi registrado, `pending_limit_request` não pode ficar preenchido.
    """
    node = _node(
        tmp_path,
        [
            tool_call("request_credit_limit_increase", {"novo_limite_solicitado": 5000}, "c1"),
            AIMessage(content=INSTABILITY),
        ],
    )

    result = node(_state("quero aumentar meu limite para R$ 5.000,00"))

    assert isinstance(result, dict)
    assert result["active_agent"] == "credit"
    # Pedido não registrado -> nada pendente no estado.
    assert result.get("pending_limit_request") is None
    message = result["messages"][-1]
    assert INSTABILITY in str(message.content)
    assert message.response_metadata["tool_results"][0]["success"] is False


def test_unreadable_csv_without_final_text_uses_fallback(tmp_path: Path) -> None:
    """Se, após a tool falhar, o modelo devolve texto VAZIO, o nó usa a mensagem fixa de reserva.

    Roteiro do modelo: (1) pede check_credit_limit, que falha; (2) responde "" (nada).
    O cliente não pode ficar sem resposta: entra `CREDIT_UNAVAILABLE`, o texto padrão do crédito.
    """
    node = _node(tmp_path, [tool_call("check_credit_limit", {}, "c1"), AIMessage(content="")])

    result = node(_state("qual é o meu limite atual?"))

    assert isinstance(result, dict)
    assert str(result["messages"][-1].content) == CREDIT_UNAVAILABLE
