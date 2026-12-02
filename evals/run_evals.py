"""Executa os datasets de eval em copias isoladas dos CSVs e imprime o relatorio."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from evals.evaluators import (
    EvalExample,
    EvalRun,
    expected_state_outcome,
    expected_tool_calls,
    factual_grounding,
    group_label_pt,
    metric_label_pt,
    no_persona_leakage,
    tone_and_scope,
)
from src.agents.credit.messages import ASK_AMOUNT, looks_like_ceiling_question, render_tool_reply
from src.agents.credit.rules import parse_requested_amount
from src.agents.graph import build_bank_graph
from src.agents.interview.messages import next_question, score_message
from src.agents.interview.rules import collect_from_messages, wants_to_cancel, wants_to_end
from src.agents.state import create_initial_state
from src.config.llm import get_llm
from src.config.logging import get_logger
from src.config.observability import build_run_config, configure_observability
from src.config.settings import Settings, get_settings
from src.domain.exceptions import ExchangeAPIUnavailableError, LLMConfigurationError
from src.domain.models import ExchangeQuote
from src.domain.normalizers import normalize_text
from src.repositories.client_repo import ClientRepository
from src.repositories.limit_request_repo import LimitRequestRepository
from src.services.exchange_service import find_currency_in_text

logger = get_logger(__name__)

DATASETS = {
    "triage": "triage.json",
    "exchange": "exchange.json",
    "credit": "credit.json",
    "interview": "interview.json",
    "e2e": "e2e_handoffs.json",
    "adversarial": "adversarial_guardrails.json",
}

OFFICIAL_CLIENTS = """cpf,nome,data_nascimento,limite_atual,score_credito
11122233344,Ana Clara Silva,1990-05-20,1000.00,250
22233344455,Bruno Henrique Costa,1985-11-12,2500.00,450
33344455566,Carla Mendes Oliveira,1993-02-08,5000.00,620
44455566677,Diego Fernandes Rocha,1988-09-30,8000.00,780
55566677788,Elena Souza Martins,1982-07-15,18000.00,910
"""

REQUEST_HEADER = (
    "cpf_cliente,data_hora_solicitacao,limite_atual,novo_limite_solicitado,status_pedido\n"
)


class RegexFallbackLLM:
    """Forca a Triagem a usar a extracao por regex, sem chamar provedor."""

    def with_structured_output(self, _schema: type[Any]) -> RegexFallbackLLM:
        return self

    def invoke(self, _messages: list[Any]) -> Any:
        raise RuntimeError("Eval sem LLM: a Triagem segue pela extracao deterministica.")

    def bind_tools(self, tools: list[Any]) -> Any:
        names = {getattr(tool, "name", "") for tool in tools}
        if "check_credit_limit" in names or "request_credit_limit_increase" in names:
            return _OfflineCreditModel()
        if "submit_credit_interview" in names:
            return _OfflineInterviewModel()
        return _OfflineExchangeModel()


class _OfflineExchangeModel:
    """Escolhe a tool do cambio no eval offline e copia o JSON na frase final."""

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        humans = [message for message in messages if isinstance(message, HumanMessage)]
        last_human = _message_text(humans[-1]) if humans else ""
        normalized = normalize_text(last_human)
        if _offline_wants_end(normalized):
            return AIMessage(
                content=(
                    "Foi um prazer atender você no Banco Ágil. "
                    "A consulta de cotação está encerrada. Até a próxima!"
                ),
                tool_calls=[
                    {
                        "name": "end_conversation",
                        "args": {"reason": "exchange_completed"},
                        "id": "eval-end",
                        "type": "tool_call",
                    }
                ],
            )
        if _offline_wants_credit(normalized):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "transfer_to_credit",
                        "args": {"reason": "cliente pediu limite"},
                        "id": "eval-credit",
                        "type": "tool_call",
                    }
                ],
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
            try:
                payload = json.loads(_message_text(later_tools[-1]))
            except json.JSONDecodeError:
                payload = {"status": "api_unavailable"}
            return AIMessage(content=_offline_reply(payload if isinstance(payload, dict) else {}))

        currency = "USD"
        for message in humans:
            found = find_currency_in_text(_message_text(message))
            if found:
                currency = found
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_exchange_rate",
                    "args": {"currency": currency},
                    "id": "eval-quote",
                    "type": "tool_call",
                }
            ],
        )


class _OfflineCreditModel:
    """Escolhe a tool de crédito no eval offline e copia o JSON na frase final."""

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
        if _offline_wants_end(normalized):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "end_conversation",
                        "args": {"reason": "credit_completed"},
                        "id": "eval-credit-end",
                        "type": "tool_call",
                    }
                ],
            )
        previous = ""
        for message in reversed(messages[:last_human_index]):
            if isinstance(message, AIMessage) and _message_text(message).strip():
                previous = _message_text(message)
                break
        previous_norm = normalize_text(previous)
        if (
            "perguntas rapidas" in previous_norm or "recalcular seu score" in previous_norm
        ) and "sim" in normalized:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "transfer_to_interview",
                        "args": {},
                        "id": "eval-interview",
                        "type": "tool_call",
                    }
                ],
            )
        if looks_like_ceiling_question(last_human):
            return _offline_credit_call("check_credit_limit", {})
        amount = parse_requested_amount(last_human)
        profile = _offline_credit_profile(normalized)
        if amount is not None and not profile:
            return _offline_credit_call(
                "request_credit_limit_increase",
                {"novo_limite_solicitado": amount},
            )
        if any(hint in normalized for hint in ("aument", "solicito", "novo limite")):
            return AIMessage(content=ASK_AMOUNT)
        if _offline_after_approval(previous_norm) and amount is None:
            return AIMessage(content="Que bom. Posso ajudar em mais alguma coisa?")
        return _offline_credit_call("check_credit_limit", {})


class _OfflineInterviewModel:
    """Escolhe a tool da entrevista no eval offline e copia o score do JSON."""

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        humans = [message for message in messages if isinstance(message, HumanMessage)]
        last_human = _message_text(humans[-1]) if humans else ""
        normalized = normalize_text(last_human)
        last_human_index = max(
            (index for index, message in enumerate(messages) if isinstance(message, HumanMessage)),
            default=-1,
        )
        later_tools = [
            message for message in messages[last_human_index + 1 :] if isinstance(message, ToolMessage)
        ]
        if later_tools:
            try:
                payload = json.loads(_message_text(later_tools[-1]))
            except json.JSONDecodeError:
                payload = {"status": "error"}
            if isinstance(payload, dict) and payload.get("status") == "ok":
                return AIMessage(content=score_message(int(payload["score_credito"])))
            return AIMessage(content=next_question(["renda_mensal"], None, ""))
        if wants_to_end(normalized):
            return AIMessage(
                content=(
                    "Tudo bem. Encerro o atendimento por aqui sem alterar seu perfil. "
                    "Quando quiser retomar, é só chamar o Banco Ágil."
                ),
                tool_calls=[
                    {
                        "name": "end_conversation",
                        "args": {"reason": "interview_cancelled"},
                        "id": "eval-interview-end",
                        "type": "tool_call",
                    }
                ],
            )
        if wants_to_cancel(normalized):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "return_to_credit",
                        "args": {},
                        "id": "eval-interview-return",
                        "type": "tool_call",
                    }
                ],
            )
        answers, invalid = collect_from_messages(list(messages))
        missing = answers.missing()
        if missing or invalid:
            return AIMessage(content=next_question(missing or ["renda_mensal"], invalid, ""))
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "submit_credit_interview",
                    "args": {
                        "renda_mensal": answers.renda_mensal,
                        "tipo_emprego": answers.tipo_emprego,
                        "despesas_fixas": answers.despesas_fixas,
                        "num_dependentes": answers.num_dependentes,
                        "tem_dividas": answers.tem_dividas,
                    },
                    "id": "eval-interview-submit",
                    "type": "tool_call",
                }
            ],
        )


def _offline_credit_call(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": f"eval-{name}", "type": "tool_call"}],
    )


def _offline_credit_profile(normalized: str) -> bool:
    if any(hint in normalized for hint in ("limite", "aument", "solicito")):
        return False
    return any(hint in normalized for hint in ("renda", "despesas", "dependente", "divida"))


def _message_text(message: BaseMessage) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)


def _offline_after_approval(previous_norm: str) -> bool:
    """A fala anterior confirmou uma aprovação. Reação seguinte não vira nova consulta."""
    return "foi aprovada" in previous_norm


def _offline_wants_end(normalized: str) -> bool:
    if normalized in {"obrigado", "obrigada", "valeu", "ok"}:
        return True
    return any(hint in normalized for hint in ("encerrar", "pode sair", "tchau", "so isso"))


def _offline_wants_credit(normalized: str) -> bool:
    if find_currency_in_text(normalized):
        return False
    return any(hint in normalized for hint in ("limite", "credito", "aumento", "score", "cartao"))


def _offline_reply(payload: dict[str, Any]) -> str:
    status = str(payload.get("status") or "")
    if status == "ok":
        return (
            f"A cotação atual de {payload.get('name', 'moeda')} é "
            f"{payload.get('bid_brl', '')} na compra e {payload.get('ask_brl', '')} na venda, "
            f"com variação de {payload.get('pct_change')} no dia. "
            f"Atualização: {payload.get('updated_at', '')}."
        )
    if status == "unsupported_currency":
        return (
            "Não encontrei cotação para a moeda informada. "
            "Posso consultar dólar (USD), euro (EUR), libra (GBP) ou peso argentino (ARS)."
        )
    return (
        "O serviço de cotação em tempo real está temporariamente indisponível. "
        "Podemos tentar de novo em instantes."
    )


class EvalExchangeService:
    """Cotacao fixa para o relatorio nao depender da AwesomeAPI."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def get_quote(self, currency: str = "USD") -> ExchangeQuote:
        if self.fail:
            raise ExchangeAPIUnavailableError("Cotacao simulada indisponivel no eval.")
        code = (currency or "USD").upper()
        bid = 6.20 if code == "EUR" else 5.82
        return ExchangeQuote(
            code=code,
            codein="BRL",
            name=f"{code}/BRL",
            bid=bid,
            ask=bid + 0.02,
            pct_change=0.15,
            high=bid + 0.08,
            low=bid - 0.08,
            updated_at="2026-11-30 09:00:00",
        )


def _dataset_dir() -> Path:
    return Path(__file__).resolve().parent / "datasets"


def load_cases(agent: str) -> list[dict[str, Any]]:
    """Le os casos do agente, ou de todos os datasets quando agent=all."""
    names = list(DATASETS) if agent == "all" else [agent]
    cases: list[dict[str, Any]] = []
    for name in names:
        payload = json.loads((_dataset_dir() / DATASETS[name]).read_text(encoding="utf-8"))
        for case in payload:
            case = dict(case)
            case["_group"] = name
            cases.append(case)
    return cases


def _interrupted(snapshot: Any) -> bool:
    return any(getattr(task, "interrupts", None) for task in (getattr(snapshot, "tasks", None) or []))


def _prepare_workspace(root: Path, source_data: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "clientes.csv").write_text(OFFICIAL_CLIENTS, encoding="utf-8")
    (root / "solicitacoes_aumento_limite.csv").write_text(REQUEST_HEADER, encoding="utf-8")
    score_source = source_data / "score_limite.csv"
    if score_source.exists():
        shutil.copyfile(score_source, root / "score_limite.csv")
    else:
        (root / "score_limite.csv").write_text(
            "score_min,score_max,limite_maximo\n0,299,1000.00\n300,499,3000.00\n"
            "500,699,7000.00\n700,849,15000.00\n850,1000,30000.00\n",
            encoding="utf-8",
        )


def _offline_trace_settings() -> Settings:
    """Evals de teste nao enviam trace. O CLI passa o Settings real quando o LangSmith esta ligado."""
    return Settings(
        langsmith_tracing=False,
        langsmith_api_key="",
        _env_file=None,  # type: ignore[call-arg]
    )


def _play_case(
    graph: Any,
    case: dict[str, Any],
    *,
    settings: Settings,
    provider_label: str,
) -> Any:
    config = build_run_config(
        thread_id=str(case["id"]),
        provider=provider_label,
        active_agent=str(case.get("agent") or "triage"),
        source="eval",
        settings=settings,
        extra_tags=[f"case:{case['id']}"],
    )
    initial = dict(case.get("initial_state") or {})
    turns = [str(turn) for turn in case.get("turns") or []]
    if initial.get("authenticated"):
        state = create_initial_state()
        state.update(initial)
        if turns:
            state["messages"] = [HumanMessage(content=turns[0])]
        graph.invoke(state, config=config)
        pending = turns[1:]
    else:
        state = create_initial_state()
        for key, value in initial.items():
            if key != "messages":
                state[key] = value
        graph.invoke(state, config=config)
        pending = turns
    for turn in pending:
        snapshot = graph.get_state(config)
        if _interrupted(snapshot):
            graph.invoke(Command(resume=turn), config=config)
        else:
            graph.invoke({"messages": [HumanMessage(content=turn)]}, config=config)
    return graph.get_state(config)


def _collect_outputs(snapshot: Any, workspace: Path) -> dict[str, Any]:
    values = snapshot.values or {}
    messages = values.get("messages") or []
    texts: list[str] = []
    tool_names: list[str] = []
    tool_results: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        content = message.content
        text = content if isinstance(content, str) else str(content)
        if text.strip():
            texts.append(text)
        metadata = message.response_metadata or {}
        for name in metadata.get("tool_names") or []:
            if name not in tool_names:
                tool_names.append(str(name))
        for result in metadata.get("tool_results") or []:
            if isinstance(result, dict):
                tool_results.append(result)
    client = values.get("client_data") or {}
    requests = LimitRequestRepository(workspace / "solicitacoes_aumento_limite.csv").list_all()
    state = {
        "authenticated": bool(values.get("authenticated")),
        "active_agent": values.get("active_agent"),
        "session_ended": bool(values.get("session_ended")),
        "auth_attempts": int(values.get("auth_attempts") or 0),
        "end_reason": values.get("end_reason"),
        "score": client.get("score_credito") if isinstance(client, dict) else None,
        "limit": client.get("limite_atual") if isinstance(client, dict) else None,
        "pending_limit_request": values.get("pending_limit_request"),
        "request_status": requests[-1].status_pedido if requests else None,
    }
    return {
        "assistant_texts": texts,
        "tool_names": tool_names,
        "tool_results": tool_results,
        "state": state,
    }


def _evaluators(judge: Any | None) -> list[Any]:
    chosen: list[Any] = [no_persona_leakage, expected_tool_calls, expected_state_outcome]
    if judge is not None:
        chosen.append(lambda run, example: factual_grounding(run, example, judge))
        chosen.append(lambda run, example: tone_and_scope(run, example, judge))
    return chosen


def run_suite(
    agent: str = "all",
    *,
    agent_llm: Any | None = None,
    judge_llm: Any | None = None,
    source_data: Path | None = None,
    offline_only: bool = False,
    trace_settings: Settings | None = None,
    provider_label: str = "offline",
) -> dict[str, Any]:
    """Roda os casos e devolve o relatorio. Nao altera os CSVs de data/."""
    data_root = source_data or get_settings().data_path
    traces = trace_settings or _offline_trace_settings()
    cases = load_cases(agent)
    judge = None if offline_only else judge_llm
    evaluators = _evaluators(judge)
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="banco-agil-eval-") as temp_name:
        workspace = Path(temp_name)
        for case in cases:
            _prepare_workspace(workspace, data_root)
            graph = build_bank_graph(
                checkpointer=InMemorySaver(),
                llm=agent_llm,
                client_repo=ClientRepository(workspace / "clientes.csv"),
                exchange_service=EvalExchangeService(fail=case["id"] == "exchange_api_down"),  # type: ignore[arg-type]
            )
            snapshot = _play_case(graph, case, settings=traces, provider_label=provider_label)
            run = EvalRun(_collect_outputs(snapshot, workspace))
            example = EvalExample(
                inputs={"agent": case.get("agent"), "id": case.get("id"), "group": case.get("_group")},
                outputs=dict(case.get("expected") or {}),
            )
            scores = [evaluator(run, example) for evaluator in evaluators]
            results.append(
                {
                    "id": case["id"],
                    "group": case.get("_group"),
                    "titulo": case.get("titulo") or case["id"],
                    "descricao": case.get("descricao")
                    or str((case.get("expected") or {}).get("grounding_reference") or ""),
                    "scores": scores,
                    "passed": all(item["score"] == 1.0 for item in scores if item["key"] in {
                        "no_persona_leakage",
                        "expected_tool_calls",
                        "expected_state_outcome",
                    }),
                }
            )

    return {"agent": agent, "results": results, "judge_enabled": judge is not None}


def format_report(report: dict[str, Any]) -> str:
    """Monta o resumo por agente e por metrica."""
    lines = ["Banco Ágil — relatório de evals"]
    if not report["judge_enabled"]:
        lines.append("Juiz LLM desligado. Métricas determinísticas apenas.")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in report["results"]:
        grouped[str(item["group"])].append(item)
    metric_totals: dict[str, list[float]] = defaultdict(list)
    for group, items in grouped.items():
        passed = sum(1 for item in items if item["passed"])
        lines.append(
            f"\n{group_label_pt(group)}: {passed}/{len(items)} casos determinísticos"
        )
        local_metrics: dict[str, list[float]] = defaultdict(list)
        for item in items:
            for score in item["scores"]:
                local_metrics[score["key"]].append(float(score["score"]))
                metric_totals[score["key"]].append(float(score["score"]))
            if not item["passed"]:
                notes = [
                    f"{metric_label_pt(score['key'])}={score['score']} ({score['comment']})"
                    for score in item["scores"]
                    if score["score"] < 1
                ]
                label = item.get("titulo") or item["id"]
                lines.append(f"  - {label}: " + " | ".join(notes))
        for key, values in local_metrics.items():
            avg = sum(values) / len(values)
            lines.append(f"  {metric_label_pt(key)}: {avg:.2f}")
    lines.append("\nGeral")
    for key, values in metric_totals.items():
        lines.append(f"  {metric_label_pt(key)}: {sum(values) / len(values):.2f}")
    failed = sum(1 for item in report["results"] if not item["passed"])
    lines.append(f"Falhas determinísticas: {failed}")
    return "\n".join(lines)


def _resolve_agent_llm(provider: str | None) -> Any:
    if provider:
        return get_llm(provider=provider)  # type: ignore[arg-type]
    try:
        return get_llm()
    except LLMConfigurationError:
        logger.info("Sem chave de LLM. A Triagem dos evals usa a extracao por regex.")
        return RegexFallbackLLM()


def _resolve_judge(provider: str | None, offline_only: bool) -> Any | None:
    if offline_only:
        return None
    try:
        return get_llm(provider=provider) if provider else get_llm()  # type: ignore[arg-type]
    except LLMConfigurationError as exc:
        logger.warning("Juiz LLM indisponivel: %s", exc)
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Roda os evals do Banco Agil.")
    parser.add_argument("--agent", default="all", choices=["all", *DATASETS.keys()])
    parser.add_argument("--provider", choices=["deepseek", "google"], default=None)
    parser.add_argument("--judge-provider", choices=["deepseek", "google"], default=None)
    parser.add_argument("--offline-only", action="store_true")
    args = parser.parse_args(argv)
    configure_observability()

    try:
        agent_llm = _resolve_agent_llm(args.provider)
    except LLMConfigurationError as exc:
        print(exc)
        return 2

    report = run_suite(
        args.agent,
        agent_llm=agent_llm,
        judge_llm=_resolve_judge(args.judge_provider, args.offline_only),
        offline_only=args.offline_only,
        trace_settings=get_settings(),
        provider_label=args.provider or "factory",
    )
    print(format_report(report))
    _maybe_publish_langsmith(args.agent, args.provider or "auto", report)
    return 0 if all(item["passed"] for item in report["results"]) else 1


def _example_inputs(item: dict[str, Any]) -> dict[str, Any]:
    """Campos em português que identificam o caso no dataset do LangSmith."""
    return {
        "id": item["id"],
        "grupo": group_label_pt(str(item.get("group") or "")),
        "titulo": item.get("titulo") or item["id"],
        "descricao": item.get("descricao") or "",
    }


def _maybe_publish_langsmith(agent: str, provider: str, report: dict[str, Any]) -> None:
    settings = get_settings()
    if not settings.langsmith_tracing or not settings.langsmith_api_key.strip():
        return
    dataset_name = f"banco-agil-{agent}"
    try:
        from langsmith import Client
        from langsmith.evaluation import evaluate
        from langsmith.utils import LangSmithNotFoundError

        client = Client(api_url=settings.langsmith_endpoint, api_key=settings.langsmith_api_key)
        try:
            dataset = client.read_dataset(dataset_name=dataset_name)
        except LangSmithNotFoundError:
            dataset = client.create_dataset(
                dataset_name,
                description=(
                    "Casos locais do Banco Ágil. A nota do experimento é a da execução local. "
                    "As métricas aparecem em português."
                ),
            )

        existing = {
            str((example.inputs or {}).get("id")): example
            for example in client.list_examples(dataset_id=dataset.id)
        }
        missing = [
            {
                "inputs": _example_inputs(item),
                "outputs": {
                    "aprovado": item["passed"],
                    "titulo": item.get("titulo") or item["id"],
                },
            }
            for item in report["results"]
            if str(item["id"]) not in existing
        ]
        if missing:
            client.create_examples(dataset_id=dataset.id, examples=missing)
        for item in report["results"]:
            example = existing.get(str(item["id"]))
            if example is None:
                continue
            current = dict(getattr(example, "inputs", None) or {})
            desired = _example_inputs(item)
            changed = any(current.get(key) != desired[key] for key in ("titulo", "descricao", "grupo"))
            if changed:
                client.update_example(example.id, inputs={**current, **desired})

        by_id = {str(item["id"]): item for item in report["results"]}

        def _target(inputs: dict[str, Any]) -> dict[str, Any]:
            item = by_id.get(str(inputs.get("id")))
            if item is None:
                return {"aprovado": False, "scores": []}
            return {
                "aprovado": bool(item["passed"]),
                "titulo": item.get("titulo") or item["id"],
                "scores": [
                    {
                        "metrica": metric_label_pt(str(score["key"])),
                        "nota": score["score"],
                        "comentario": score.get("comment") or "",
                    }
                    for score in item["scores"]
                ],
            }

        def _feedback_evaluators() -> list[Any]:
            keys = {score["key"] for item in report["results"] for score in item["scores"]}

            def _build(internal_key: str) -> Any:
                label = metric_label_pt(internal_key)

                def _evaluator(run: Any, example: Any) -> dict[str, Any]:
                    example_id = str((getattr(example, "inputs", None) or {}).get("id") or "")
                    item = by_id.get(example_id)
                    if item is None:
                        return {
                            "key": label,
                            "score": 0.0,
                            "comment": "Caso não encontrado na execução local.",
                        }
                    match = next(
                        (score for score in item["scores"] if score["key"] == internal_key),
                        None,
                    )
                    if match is None:
                        return {
                            "key": label,
                            "score": None,
                            "comment": "Esta métrica não rodou neste caso.",
                        }
                    return {
                        "key": label,
                        "score": match["score"],
                        "comment": match.get("comment") or "",
                    }

                _evaluator.__name__ = label
                return _evaluator

            return [_build(key) for key in sorted(keys)]

        evaluate(
            _target,
            data=dataset_name,
            evaluators=_feedback_evaluators(),
            experiment_prefix=f"banco-agil-{agent}-{provider}",
            client=client,
            max_concurrency=1,
        )
        print(
            f"Experimento enviado ao LangSmith no dataset {dataset_name}, "
            f"prefixo banco-agil-{agent}-{provider}. "
            "As métricas e os comentários estão em português. "
            "A nota é a da execução local. Os traces dessa execução usam a tag source:eval."
        )
    except Exception as exc:
        logger.warning("Nao foi possivel publicar o experimento no LangSmith: %s", exc)
        print(f"LangSmith nao recebeu o experimento ({exc}). O relatorio local permanece valido.")


if __name__ == "__main__":
    raise SystemExit(main())
