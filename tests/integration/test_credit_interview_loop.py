"""Ciclo rejeicao -> entrevista -> novo score -> reanalise (CA-004.3 e CA-004.4)."""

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

BANDS = (
    "score_min,score_max,limite_maximo\n"
    "0,299,1000.00\n"
    "300,499,3000.00\n"
    "500,699,7000.00\n"
    "700,849,15000.00\n"
    "850,1000,30000.00\n"
)
ANA = "11122233344,Ana Clara Silva,1990-05-20,1000.00,250"
PROFILE = (
    "Minha renda mensal é 10000, trabalho com CLT, despesas fixas de 1999, "
    "nenhum dependente e não tenho dívidas."
)
REJECTED = "Seu pedido foi rejeitado. Posso fazer algumas perguntas rápidas."
ASK_INCOME = "Qual é a sua renda mensal aproximada?"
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
    messages = graph.get_state(config).values.get("messages", [])
    ai_messages = [message for message in messages if isinstance(message, AIMessage)]
    return str(ai_messages[-1].content) if ai_messages else ""


def _all_ai(graph: Any, config: dict[str, Any]) -> str:
    messages = graph.get_state(config).values.get("messages", [])
    return " ".join(str(message.content) for message in messages if isinstance(message, AIMessage))


def _rejected_then_transfer() -> list[AIMessage]:
    return [
        tool_call("request_credit_limit_increase", {"novo_limite_solicitado": 5000}, "increase"),
        AIMessage(content=REJECTED),
        tool_call("transfer_to_interview", {}, "interview"),
        AIMessage(content=ASK_INCOME),
    ]


def test_rejected_interview_updates_score_and_approves_limit(tmp_path: Path) -> None:
    graph, config, repo = _graph(tmp_path, [*_rejected_then_transfer(), SUBMIT])
    _open_rejected(graph, config)
    assert graph.get_state(config).values["pending_limit_request"] == 5000.0

    graph.invoke({"messages": [HumanMessage(content="sim, vamos fazer")]}, config=config)
    assert graph.get_state(config).values["active_agent"] == "interview"
    assert "renda mensal" in _last_ai(graph, config).lower()

    graph.invoke({"messages": [HumanMessage(content=PROFILE)]}, config=config)
    snapshot = graph.get_state(config)
    assert snapshot.values["active_agent"] == "credit"
    assert snapshot.values["pending_limit_request"] is None
    assert snapshot.values["client_data"]["score_credito"] == 650
    assert repo.find_by_cpf("11122233344").score_credito == 650  # type: ignore[union-attr]
    assert repo.find_by_cpf("11122233344").limite_atual == 5000.0  # type: ignore[union-attr]
    stored = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert [item.status_pedido for item in stored] == ["rejeitado", "aprovado"]
    conversation = _all_ai(graph, config).lower()
    assert "novo score" in conversation
    assert "aprovada" in conversation or "aumentado" in conversation
    assert "agente de" not in conversation
    assert "handoff" not in conversation


def test_ending_during_interview_does_not_change_score(tmp_path: Path) -> None:
    graph, config, repo = _graph(
        tmp_path,
        [
            *_rejected_then_transfer(),
            AIMessage(content=ASK_INCOME),
            AIMessage(content="Você trabalha com carteira assinada, como autônomo ou está sem emprego?"),
            tool_call("end_conversation", {"reason": "interview_cancelled"}, "end"),
        ],
    )
    _open_rejected(graph, config)
    graph.invoke({"messages": [HumanMessage(content="sim, vamos fazer")]}, config=config)
    graph.invoke({"messages": [HumanMessage(content="Minha renda mensal é 4000")]}, config=config)
    graph.invoke({"messages": [HumanMessage(content="Trabalho com CLT")]}, config=config)
    assert repo.find_by_cpf("11122233344").score_credito == 250  # type: ignore[union-attr]

    graph.invoke({"messages": [HumanMessage(content="desisto, pode encerrar")]}, config=config)
    snapshot = graph.get_state(config)
    assert snapshot.values["session_ended"] is True
    assert snapshot.values["end_reason"] == "interview_cancelled"
    assert repo.find_by_cpf("11122233344").score_credito == 250  # type: ignore[union-attr]
    assert repo.find_by_cpf("11122233344").limite_atual == 1000.0  # type: ignore[union-attr]
    assert "agente de" not in _last_ai(graph, config).lower()
