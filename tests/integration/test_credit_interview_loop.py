"""Ciclo rejeicao -> entrevista -> novo score -> reanalise (CA-004.3 e CA-004.4).

Diferença para test_credit_flow.py: aqui a entrevista é a REAL (não um dublê). O score novo
é calculado pelas regras de verdade a partir das respostas do cliente.

Como ler estes testes:
- O modelo é o `Scripted`. A lista de respostas é a ordem das chamadas ao modelo, somando os
  agentes de crédito e de entrevista, que dividem o mesmo `Scripted`.
- Quem dá o score é o código: o `SUBMIT` (renda 10000, CLT, despesas 1999, sem dependentes e
  sem dívidas) resulta em score 650. O teste só confere esse número no estado e no CSV.
- Ana começa com score 250 e limite R$ 1.000, e pede R$ 5.000.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.graph import build_bank_graph
from src.agents.state import create_initial_state
from src.repositories.client_repo import ClientRepository
from src.repositories.limit_request_repo import LimitRequestRepository
from tests.integration.scripted_llm import Scripted, tool_call

# Tabela score -> limite máximo (cópia do score_limite.csv). Score 650 cai na faixa de R$ 7.000.
BANDS = (
    "score_min,score_max,limite_maximo\n"
    "0,299,1000.00\n"
    "300,499,3000.00\n"
    "500,699,7000.00\n"
    "700,849,15000.00\n"
    "850,1000,30000.00\n"
)
# Linha do clientes.csv: cpf, nome, nascimento, limite atual, score.
ANA = "11122233344,Ana Clara Silva,1990-05-20,1000.00,250"
# O que o cliente escreve na entrevista. Só a fala; quem extrai os dados é o "modelo" (SUBMIT).
PROFILE = (
    "Minha renda mensal é 10000, trabalho com CLT, despesas fixas de 1999, "
    "nenhum dependente e não tenho dívidas."
)
REJECTED = "Seu pedido foi rejeitado. Posso fazer algumas perguntas rápidas."
ASK_INCOME = "Qual é a sua renda mensal aproximada?"
# O "modelo" da entrevista pedindo a tool que calcula o novo score com as 5 respostas do cliente.
SUBMIT = tool_call(
    "submit_credit_interview",
    {
        "renda_mensal": 10000,
        "tipo_emprego": "CLT",
        "despesas_fixas": 1999,
        "num_dependentes": 0,
        "tem_dividas": "não",
    },
    "submit",
)


def _graph(tmp_path: Path, replies: list[AIMessage]):
    """Monta o grafo real (com a entrevista real) e um clientes.csv só com a Ana.

    Devolve `(graph, config, repo)`; o `repo` serve para conferir score e limite no CSV.
    """
    csv_path = tmp_path / "clientes.csv"
    csv_path.write_text(
        "cpf,nome,data_nascimento,limite_atual,score_credito\n" + ANA + "\n",
        encoding="utf-8",
    )
    (tmp_path / "score_limite.csv").write_text(BANDS, encoding="utf-8")
    graph = build_bank_graph(
        checkpointer=InMemorySaver(),
        llm=Scripted(replies),  # type: ignore[arg-type]
        client_repo=ClientRepository(csv_path),
    )
    config = {"configurable": {"thread_id": "interview-loop"}}
    return graph, config, ClientRepository(csv_path)


def _open_rejected(graph: Any, config: dict[str, Any]) -> None:
    """Inicia a conversa com a Ana já autenticada no crédito, pedindo R$ 5.000.

    Pula a triagem preenchendo o estado direto. A primeira fala do cliente é o pedido de
    aumento, que o `Scripted` vai rejeitar (score 250 só permite R$ 1.000).
    """
    cpf, nome, dob, limite, score = ANA.split(",")
    state = create_initial_state()
    state["authenticated"] = True
    state["active_agent"] = "credit"
    state["client_data"] = {
        "cpf": cpf,
        "nome": nome,
        "data_nascimento": dob,
        "limite_atual": float(limite),
        "score_credito": int(score),
    }
    state["messages"] = [HumanMessage(content="Quero aumentar meu limite para R$ 5.000,00")]
    graph.invoke(state, config=config)


def _last_ai(graph: Any, config: dict[str, Any]) -> str:
    """Texto da última resposta do assistente na conversa."""
    messages = graph.get_state(config).values.get("messages", [])
    ai_messages = [message for message in messages if isinstance(message, AIMessage)]
    return str(ai_messages[-1].content) if ai_messages else ""


def _all_ai(graph: Any, config: dict[str, Any]) -> str:
    """Todas as respostas do assistente juntas, para checar algo da conversa inteira."""
    messages = graph.get_state(config).values.get("messages", [])
    return " ".join(str(message.content) for message in messages if isinstance(message, AIMessage))


def _rejected_then_transfer() -> list[AIMessage]:
    """Início de roteiro comum aos dois testes (4 chamadas ao modelo, em ordem):

      1. crédito pede request_credit_limit_increase(5000)   -> a tool rejeita
      2. crédito escreve a rejeição e oferece a entrevista  -> fim do turno 1
      3. crédito pede transfer_to_interview                 -> acontece após o "sim" do cliente
      4. entrevista escreve a primeira pergunta (renda)     -> fim do turno 2
    """
    return [
        tool_call("request_credit_limit_increase", {"novo_limite_solicitado": 5000}, "increase"),
        AIMessage(content=REJECTED),
        tool_call("transfer_to_interview", {}, "interview"),
        AIMessage(content=ASK_INCOME),
    ]


def test_rejected_interview_updates_score_and_approves_limit(tmp_path: Path) -> None:
    """Caminho feliz completo: rejeição -> entrevista -> score sobe -> o mesmo pedido é aprovado.

    Roteiro do modelo: as 4 chamadas de `_rejected_then_transfer()` + o `SUBMIT` (5ª chamada),
    em que o modelo da entrevista pede a tool com os dados do cliente.
    Turnos do cliente:
      0. "Quero aumentar para R$ 5.000"  -> rejeitado, oferece a entrevista
      1. "sim, vamos fazer"              -> o agente vira "interview" e pergunta a renda
      2. PROFILE (os 5 dados de uma vez) -> a tool calcula o score (650), o código volta ao
                                            crédito e reanalisa o pedido de R$ 5.000 (aprova)
    """
    graph, config, repo = _graph(tmp_path, [*_rejected_then_transfer(), SUBMIT])
    _open_rejected(graph, config)
    # Depois da rejeição, o valor pedido fica guardado para a reanálise.
    assert graph.get_state(config).values["pending_limit_request"] == 5000.0

    graph.invoke({"messages": [HumanMessage(content="sim, vamos fazer")]}, config=config)
    assert graph.get_state(config).values["active_agent"] == "interview"
    assert "renda mensal" in _last_ai(graph, config).lower()

    graph.invoke({"messages": [HumanMessage(content=PROFILE)]}, config=config)
    snapshot = graph.get_state(config)
    # Voltou ao crédito, com o pedido pendente resolvido e o score novo no estado.
    assert snapshot.values["active_agent"] == "credit"
    assert snapshot.values["pending_limit_request"] is None
    assert snapshot.values["client_data"]["score_credito"] == 650
    # CSV de clientes: score 650 e limite aumentado para os R$ 5.000 pedidos.
    assert repo.find_by_cpf("11122233344").score_credito == 650  # type: ignore[union-attr]
    assert repo.find_by_cpf("11122233344").limite_atual == 5000.0  # type: ignore[union-attr]
    # CSV de pedidos: a rejeição inicial e a aprovação depois da entrevista.
    stored = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert [item.status_pedido for item in stored] == ["rejeitado", "aprovado"]
    conversation = _all_ai(graph, config).lower()
    assert "novo score" in conversation
    assert "aprovada" in conversation or "aumentado" in conversation
    assert "agente de" not in conversation
    assert "handoff" not in conversation


def test_ending_during_interview_does_not_change_score(tmp_path: Path) -> None:
    """Desistir no meio da entrevista encerra a sessão sem mexer em score nem em limite.

    O cliente responde só 2 das 5 perguntas e depois desiste. Como a tool de score
    (`submit_credit_interview`) nunca é chamada, o CSV tem de continuar igual.
    Os textos do modelo nos turnos de pergunta são só preenchimento da fila do `Scripted`.
    O que importa aqui é que a última chamada é `end_conversation`, e não o `SUBMIT`.
    """
    graph, config, repo = _graph(
        tmp_path,
        [
            *_rejected_then_transfer(),
            # Preenchimento: uma fala do modelo para cada resposta parcial do cliente.
            AIMessage(content=ASK_INCOME),
            AIMessage(content="Você trabalha com carteira assinada, como autônomo ou está sem emprego?"),
            # Desistência: o modelo encerra a conversa com o motivo "interview_cancelled".
            tool_call("end_conversation", {"reason": "interview_cancelled"}, "end"),
        ],
    )
    _open_rejected(graph, config)
    graph.invoke({"messages": [HumanMessage(content="sim, vamos fazer")]}, config=config)
    graph.invoke({"messages": [HumanMessage(content="Minha renda mensal é 4000")]}, config=config)
    graph.invoke({"messages": [HumanMessage(content="Trabalho com CLT")]}, config=config)
    # Com a entrevista pela metade, o score ainda é o original (250).
    assert repo.find_by_cpf("11122233344").score_credito == 250  # type: ignore[union-attr]

    graph.invoke({"messages": [HumanMessage(content="desisto, pode encerrar")]}, config=config)
    snapshot = graph.get_state(config)
    assert snapshot.values["session_ended"] is True
    assert snapshot.values["end_reason"] == "interview_cancelled"
    # Depois de encerrar: score e limite seguem intactos no CSV.
    assert repo.find_by_cpf("11122233344").score_credito == 250  # type: ignore[union-attr]
    assert repo.find_by_cpf("11122233344").limite_atual == 1000.0  # type: ignore[union-attr]
    assert "agente de" not in _last_ai(graph, config).lower()
