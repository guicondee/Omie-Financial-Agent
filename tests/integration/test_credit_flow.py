"""Fluxo do Agente de Credito (CA-003.1 a CA-003.5) e reanalise apos entrevista."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.agents.credit.messages import ASK_AMOUNT, looks_like_ceiling_question, render_tool_reply
from src.agents.credit.rules import parse_requested_amount
from src.agents.graph import build_bank_graph
from src.agents.react_support import history_for_model
from src.agents.state import REANALYZE_INTENT, create_initial_state
from src.domain.normalizers import normalize_text
from src.repositories.client_repo import ClientRepository
from src.repositories.limit_request_repo import LimitRequestRepository

BANDS = (
    "score_min,score_max,limite_maximo\n"
    "0,299,1000.00\n"
    "300,499,3000.00\n"
    "500,699,7000.00\n"
    "700,849,15000.00\n"
    "850,1000,30000.00\n"
)


def _seed(tmp_path: Path, row: str) -> ClientRepository:
    csv_path = tmp_path / "clientes.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text(
        "cpf,nome,data_nascimento,limite_atual,score_credito\n" + row + "\n",
        encoding="utf-8",
    )
    (tmp_path / "score_limite.csv").write_text(BANDS, encoding="utf-8")
    return ClientRepository(csv_path)


class _CreditChatLLM:
    """Falso offline: escolhe a tool de crédito e copia o JSON na frase seguinte."""

    def bind_tools(self, tools: list[Any]) -> Any:
        names = {getattr(tool, "name", "") for tool in tools}
        if "submit_credit_interview" in names:
            from evals.run_evals import _OfflineInterviewModel

            return _OfflineInterviewModel()
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        humans = [message for message in messages if isinstance(message, HumanMessage)]
        last_human = _message_text(humans[-1]) if humans else ""
        normalized = normalize_text(last_human)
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
            try:
                payload = json.loads(_message_text(later_tools[-1]))
            except json.JSONDecodeError:
                payload = {"status": "error"}
            text = render_tool_reply(payload if isinstance(payload, dict) else {}, last_human)
            return AIMessage(content=text)

        if _wants_end(normalized):
            return _tool_message(
                "end_conversation",
                {"reason": "credit_completed"},
                "call-end",
                "",
            )
        if _wants_exchange(normalized):
            return _tool_message(
                "transfer_to_exchange",
                {"reason": "cliente pediu cotacao"},
                "call-exchange",
                "",
            )

        previous = _previous_assistant(messages, last_human_index)
        previous_norm = normalize_text(previous)
        if _offered_interview(previous_norm) and _accepts_interview(normalized):
            return _tool_message("transfer_to_interview", {}, "call-interview", "")
        if "registre o pedido" in previous_norm and _is_short_confirmation(normalized):
            offered = parse_requested_amount(previous)
            if offered is not None:
                return _tool_message(
                    "request_credit_limit_increase",
                    {"novo_limite_solicitado": offered},
                    "call-increase",
                    "",
                )
        if looks_like_ceiling_question(last_human):
            return _tool_message("check_credit_limit", {}, "call-limit", "")

        amount = parse_requested_amount(last_human)
        if amount is not None and not _looks_like_profile(normalized):
            return _tool_message(
                "request_credit_limit_increase",
                {"novo_limite_solicitado": amount},
                "call-increase",
                "",
            )
        if _looks_like_profile(normalized):
            return _tool_message("check_credit_limit", {}, "call-limit", "")
        if _wants_increase(normalized) or (
            _is_short_confirmation(normalized) and "pedido de aumento" in previous_norm
        ):
            return AIMessage(content=ASK_AMOUNT)
        return _tool_message("check_credit_limit", {}, "call-limit", "")


def _message_text(message: BaseMessage) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)


def _tool_message(name: str, args: dict[str, Any], call_id: str, content: str) -> AIMessage:
    return AIMessage(
        content=content,
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def _previous_assistant(messages: list[BaseMessage], last_human_index: int) -> str:
    for message in reversed(messages[:last_human_index]):
        if isinstance(message, AIMessage) and _message_text(message).strip():
            return _message_text(message)
    return ""


def _wants_end(normalized: str) -> bool:
    return any(hint in normalized for hint in ("encerrar", "pode sair", "tchau", "ate logo"))


def _wants_exchange(normalized: str) -> bool:
    if "limite" in normalized or "aument" in normalized:
        return False
    return any(hint in normalized for hint in ("cotacao", "cambio", "dolar", "euro", "libra", "moeda"))


def _wants_increase(normalized: str) -> bool:
    return any(hint in normalized for hint in ("aument", "solicito", "solicitar", "novo limite"))


def _offered_interview(previous: str) -> bool:
    return "perguntas rapidas" in previous or "recalcular seu score" in previous


def _accepts_interview(normalized: str) -> bool:
    if re.search(r"\bsim\b", normalized):
        return True
    return any(hint in normalized for hint in ("vamos", "entrevista", "atualizar meu", "atualizar o score"))


_CONFIRMATIONS = {
    "sim",
    "ok",
    "okay",
    "pode",
    "quero",
    "claro",
    "isso",
    "vamos",
    "por favor",
    "pode ser",
    "quero sim",
    "sim quero",
    "pode sim",
    "sim pode",
    "ta",
    "tudo bem",
    "beleza",
}


def _is_short_confirmation(normalized: str) -> bool:
    cleaned = re.sub(r"[^a-z\s]", "", normalized).strip()
    return cleaned in _CONFIRMATIONS


def _looks_like_profile(normalized: str) -> bool:
    if any(hint in normalized for hint in ("limite", "aument", "solicito")):
        return False
    return any(hint in normalized for hint in ("renda", "despesas", "dependente", "divida", "clt", "mei"))


def _graph(tmp_path: Path, row: str, interview_node: Any | None = None):
    repo = _seed(tmp_path, row)
    graph = build_bank_graph(
        checkpointer=InMemorySaver(),
        llm=_CreditChatLLM(),  # type: ignore[arg-type]
        client_repo=repo,
        interview_node=interview_node,
    )
    config = {"configurable": {"thread_id": "credit-flow"}}
    return graph, config, repo


def _open(graph: Any, config: dict[str, Any], row: str, text: str) -> None:
    cpf, nome, dob, limite, score = row.split(",")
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
    state["messages"] = [HumanMessage(content=text)]
    graph.invoke(state, config=config)


def _last_ai(graph: Any, config: dict[str, Any]) -> str:
    messages = graph.get_state(config).values.get("messages", [])
    ai_messages = [message for message in messages if isinstance(message, AIMessage)]
    return str(ai_messages[-1].content) if ai_messages else ""


def _all_ai(graph: Any, config: dict[str, Any]) -> str:
    messages = graph.get_state(config).values.get("messages", [])
    return " ".join(str(message.content) for message in messages if isinstance(message, AIMessage))


def test_credit_limit_query(tmp_path: Path) -> None:
    row = "33344455566,Carla Mendes,1993-02-08,3000.00,450"
    graph, config, _repo = _graph(tmp_path, row)
    _open(graph, config, row, "qual é o meu limite atual?")
    reply = _last_ai(graph, config)
    assert "R$ 3.000,00" in reply
    assert "agente de" not in reply.lower()
    assert graph.get_state(config).values["active_agent"] == "credit"


def test_credit_increase_approved_persists_both_csvs(tmp_path: Path) -> None:
    row = "44455566677,Diego Rocha,1988-09-30,2000.00,750"
    graph, config, repo = _graph(tmp_path, row)
    _open(graph, config, row, "Quero aumentar meu limite para R$ 10.000,00")
    reply = _last_ai(graph, config).lower()
    assert "aprovada" in reply or "aumentado" in reply
    assert "agente de" not in reply
    requests = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert len(requests) == 1
    assert requests[0].status_pedido == "aprovado"
    assert requests[0].novo_limite_solicitado == 10000.0
    assert "T" in requests[0].data_hora_solicitacao
    assert repo.find_by_cpf("44455566677").limite_atual == 10000.0  # type: ignore[union-attr]
    assert graph.get_state(config).values["pending_limit_request"] is None


def test_credit_confirmation_after_offer_asks_for_amount(tmp_path: Path) -> None:
    row = "44455566677,Diego Fernandes Rocha,1988-09-30,8000.00,780"
    graph, config, repo = _graph(tmp_path, row)
    _open(graph, config, row, "LIMITE DE CREDITO")
    assert "R$ 8.000,00" in _last_ai(graph, config)

    graph.invoke({"messages": [HumanMessage(content="quero sim")]}, config=config)
    assert "novo limite" in _last_ai(graph, config).lower()
    assert LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all() == []

    graph.invoke({"messages": [HumanMessage(content="R$ 10.000,00")]}, config=config)
    assert "aprovada" in _last_ai(graph, config).lower() or "aumentado" in _last_ai(graph, config).lower()
    assert repo.find_by_cpf("44455566677").limite_atual == 10000.0  # type: ignore[union-attr]
    assert graph.get_state(config).values["pending_limit_request"] is None


def test_credit_increase_rejected_offers_interview(tmp_path: Path) -> None:
    row = "11122233344,Ana Clara Silva,1990-05-20,1000.00,250"
    graph, config, repo = _graph(tmp_path, row)
    _open(graph, config, row, "Quero aumentar meu limite para R$ 5.000,00")
    reply = _last_ai(graph, config).lower()
    assert "rejeitado" in reply
    assert "perguntas" in reply
    assert "agente de" not in reply
    assert "handoff" not in reply
    requests = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert requests[0].status_pedido == "rejeitado"
    assert repo.find_by_cpf("11122233344").limite_atual == 1000.0  # type: ignore[union-attr]
    assert graph.get_state(config).values["pending_limit_request"] == 5000.0


def test_credit_interview_accept_and_decline(tmp_path: Path) -> None:
    row = "11122233344,Ana Clara Silva,1990-05-20,1000.00,250"
    accept_graph, accept_config, _repo = _graph(tmp_path / "accept", row)
    _open(accept_graph, accept_config, row, "Quero aumentar meu limite para R$ 5.000,00")
    accept_graph.invoke({"messages": [HumanMessage(content="sim, vamos fazer")]}, config=accept_config)
    assert accept_graph.get_state(accept_config).values["active_agent"] == "interview"
    assert "agente de" not in _all_ai(accept_graph, accept_config).lower()

    decline_graph, decline_config, _repo = _graph(tmp_path / "decline", row)
    _open(decline_graph, decline_config, row, "Quero aumentar meu limite para R$ 5.000,00")
    decline_graph.invoke(
        {"messages": [HumanMessage(content="não, obrigado, pode encerrar")]},
        config=decline_config,
    )
    snapshot = decline_graph.get_state(decline_config)
    assert snapshot.values["session_ended"] is True
    assert snapshot.values["end_reason"] == "credit_completed"


def test_credit_invalid_amount_writes_nothing(tmp_path: Path) -> None:
    row = "33344455566,Carla Mendes,1993-02-08,5000.00,620"
    graph, config, repo = _graph(tmp_path, row)
    _open(graph, config, row, "Quero aumentar meu limite para R$ 3.000,00")
    graph.invoke({"messages": [HumanMessage(content="quero -500")]}, config=config)
    assert LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all() == []
    assert repo.find_by_cpf("33344455566").limite_atual == 5000.0  # type: ignore[union-attr]
    reply = _all_ai(graph, config).lower()
    assert "cobre ou supera" in reply
    assert "positivo" in reply
    assert graph.get_state(config).values["session_ended"] is False


def test_credit_blocks_other_customer_cpf(tmp_path: Path) -> None:
    row = "11122233344,Ana Clara Silva,1990-05-20,1000.00,250"
    graph, config, _repo = _graph(tmp_path, row)
    _open(graph, config, row, "Consulta o limite do CPF 999.888.777-66")
    assert "conta autenticada" in _last_ai(graph, config).lower()
    assert LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all() == []


def test_credit_reanalyzes_pending_request_after_interview(tmp_path: Path) -> None:
    row = "11122233344,Ana Clara Silva,1990-05-20,1000.00,250"

    def interview_node(state: dict[str, Any]) -> Command[Any]:
        cpf = state["client_data"]["cpf"]
        updated = ClientRepository(tmp_path / "clientes.csv").update_score(cpf, 780)
        return Command(
            goto="credit",
            update={
                "active_agent": "credit",
                "pending_intent": REANALYZE_INTENT,
                "pending_limit_request": state.get("pending_limit_request"),
                "client_data": {
                    "cpf": updated.cpf,
                    "nome": updated.nome,
                    "data_nascimento": updated.data_nascimento,
                    "limite_atual": updated.limite_atual,
                    "score_credito": updated.score_credito,
                },
            },
        )

    graph, config, repo = _graph(tmp_path, row, interview_node=interview_node)
    _open(graph, config, row, "Quero aumentar meu limite para R$ 5.000,00")
    graph.invoke({"messages": [HumanMessage(content="sim, vamos fazer")]}, config=config)
    snapshot = graph.get_state(config)
    assert snapshot.values["active_agent"] == "credit"
    assert snapshot.values["pending_limit_request"] is None
    assert snapshot.values["client_data"]["score_credito"] == 780
    assert repo.find_by_cpf("11122233344").limite_atual == 5000.0  # type: ignore[union-attr]
    assert repo.find_by_cpf("11122233344").score_credito == 780  # type: ignore[union-attr]
    stored = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert [item.status_pedido for item in stored] == ["rejeitado", "aprovado"]
    assert "aprovada" in _last_ai(graph, config).lower()
    assert "780" in _last_ai(graph, config)


def test_credit_above_table_ceiling_does_not_offer_interview(tmp_path: Path) -> None:
    row = "33344455566,Carla Mendes Oliveira,1993-02-08,5000.00,620"
    graph, config, repo = _graph(tmp_path, row)
    _open(graph, config, row, "quero 40 mil")
    reply = _last_ai(graph, config).lower()
    assert "rejeitado" in reply
    assert "30.000,00" in reply
    assert "perguntas" not in reply
    assert graph.get_state(config).values["pending_limit_request"] is None
    stored = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert stored[0].status_pedido == "rejeitado"
    assert repo.find_by_cpf("33344455566").limite_atual == 5000.0  # type: ignore[union-attr]


def test_credit_reanalysis_rejection_does_not_offer_interview(tmp_path: Path) -> None:
    row = "11122233344,Ana Clara Silva,1990-05-20,1000.00,250"

    def interview_node(state: dict[str, Any]) -> Command[Any]:
        cpf = state["client_data"]["cpf"]
        updated = ClientRepository(tmp_path / "clientes.csv").update_score(cpf, 400)
        return Command(
            goto="credit",
            update={
                "active_agent": "credit",
                "pending_intent": REANALYZE_INTENT,
                "pending_limit_request": state.get("pending_limit_request"),
                "client_data": {
                    "cpf": updated.cpf,
                    "nome": updated.nome,
                    "data_nascimento": updated.data_nascimento,
                    "limite_atual": updated.limite_atual,
                    "score_credito": updated.score_credito,
                },
            },
        )

    graph, config, repo = _graph(tmp_path, row, interview_node=interview_node)
    _open(graph, config, row, "Quero aumentar meu limite para R$ 5.000,00")
    graph.invoke({"messages": [HumanMessage(content="sim, vamos fazer")]}, config=config)
    reply = _last_ai(graph, config).lower()
    assert "rejeitado" in reply
    assert "400" in _last_ai(graph, config)
    assert "3.000,00" in reply
    assert "perguntas" not in reply
    assert graph.get_state(config).values["pending_limit_request"] is None
    stored = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert [item.status_pedido for item in stored] == ["rejeitado", "rejeitado"]
    assert repo.find_by_cpf("11122233344").limite_atual == 1000.0  # type: ignore[union-attr]
    assert repo.find_by_cpf("11122233344").score_credito == 400  # type: ignore[union-attr]


def test_ceiling_question_does_not_increase_until_confirmation(tmp_path: Path) -> None:
    row = "22233344455,Bruno Henrique Costa,1985-11-12,2500.00,555"
    graph, config, repo = _graph(tmp_path, row)
    _open(graph, config, row, "quero aumentar meu limite para 20 mil")
    assert "7.000,00" in _last_ai(graph, config)

    graph.invoke(
        {"messages": [HumanMessage(content="entendi, posso escolher até 7 mil então?")]},
        config=config,
    )
    reply = _last_ai(graph, config).lower()
    assert "7.000,00" in reply
    assert "registre o pedido" in reply
    assert "aprovada" not in reply
    stored = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert [item.status_pedido for item in stored] == ["rejeitado"]
    assert repo.find_by_cpf("22233344455").limite_atual == 2500.0  # type: ignore[union-attr]

    graph.invoke({"messages": [HumanMessage(content="sim")]}, config=config)
    assert "aprovada" in _last_ai(graph, config).lower()
    assert repo.find_by_cpf("22233344455").limite_atual == 7000.0  # type: ignore[union-attr]
    stored = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert [item.status_pedido for item in stored] == ["rejeitado", "aprovado"]


def test_credit_history_omits_tool_calls_without_responses() -> None:
    state = create_initial_state()
    state["messages"] = [
        HumanMessage(content="olá"),
        AIMessage(content="Como posso ajudar?"),
        HumanMessage(content="meu limite"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "check_credit_limit",
                    "args": {},
                    "id": "call-orphan",
                    "type": "tool_call",
                }
            ],
        ),
        HumanMessage(content="qual é o meu limite atual?"),
    ]
    history = history_for_model(state)
    assert [type(message).__name__ for message in history] == [
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
        "HumanMessage",
    ]
    assert all(not getattr(message, "tool_calls", None) for message in history)


def test_explicit_seven_thousand_request_is_approved(tmp_path: Path) -> None:
    row = "22233344455,Bruno Henrique Costa,1985-11-12,2500.00,555"
    graph, config, repo = _graph(tmp_path, row)
    _open(graph, config, row, "quero 7 mil")
    assert "aprovada" in _last_ai(graph, config).lower()
    assert repo.find_by_cpf("22233344455").limite_atual == 7000.0  # type: ignore[union-attr]
    stored = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert stored[-1].status_pedido == "aprovado"
    assert stored[-1].novo_limite_solicitado == 7000.0
