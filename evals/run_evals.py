"""Executa os datasets de eval em copias isoladas dos CSVs e imprime o relatorio."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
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
from src.agents.graph import build_bank_graph
from src.agents.state import create_initial_state
from src.config.llm import get_llm
from src.config.logging import get_logger
from src.config.observability import (
    build_langsmith_client,
    build_run_config,
    configure_observability,
    mask_cpf_in_text,
)
from src.config.settings import Settings, get_settings
from src.domain.exceptions import ExchangeAPIUnavailableError, LLMConfigurationError
from src.domain.models import ExchangeQuote
from src.repositories.client_repo import ClientRepository
from src.repositories.limit_request_repo import LimitRequestRepository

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


class EvalAwesomeApiClient:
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
    return any(
        getattr(task, "interrupts", None) for task in (getattr(snapshot, "tasks", None) or [])
    )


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


def _untraced_settings() -> Settings:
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


def _evaluators(judge: Any) -> list[Any]:
    """Métricas em Python e as duas notas do juiz. O juiz é obrigatório."""
    return [
        no_persona_leakage,
        expected_tool_calls,
        expected_state_outcome,
        lambda run, example: factual_grounding(run, example, judge),
        lambda run, example: tone_and_scope(run, example, judge),
    ]


def run_suite(
    agent: str = "all",
    *,
    agent_llm: Any,
    judge_llm: Any,
    source_data: Path | None = None,
    trace_settings: Settings | None = None,
    provider_label: str = "test",
) -> dict[str, Any]:
    """Roda os casos e devolve o relatorio. Nao altera os CSVs de data/."""
    data_root = source_data or get_settings().data_path
    traces = trace_settings or _untraced_settings()
    cases = load_cases(agent)
    evaluators = _evaluators(judge_llm)
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="banco-agil-eval-") as temp_name:
        workspace = Path(temp_name)
        for case in cases:
            _prepare_workspace(workspace, data_root)
            graph = build_bank_graph(
                checkpointer=InMemorySaver(),
                llm=agent_llm,
                client_repo=ClientRepository(workspace / "clientes.csv"),
                exchange_client=EvalAwesomeApiClient(fail=case["id"] == "exchange_api_down"),  # type: ignore[arg-type]
            )
            snapshot = _play_case(graph, case, settings=traces, provider_label=provider_label)
            run = EvalRun(_collect_outputs(snapshot, workspace))
            example = EvalExample(
                inputs={
                    "agent": case.get("agent"),
                    "id": case.get("id"),
                    "group": case.get("_group"),
                },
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
                    "mensagens": _format_turns(case.get("turns") or []),
                    "resposta": "\n".join(
                        str(text) for text in run.outputs.get("assistant_texts") or []
                    ),
                    "scores": scores,
                    "passed": all(
                        item["score"] == 1.0
                        for item in scores
                        if item["key"]
                        in {
                            "no_persona_leakage",
                            "expected_tool_calls",
                            "expected_state_outcome",
                        }
                    ),
                }
            )

    return {"agent": agent, "results": results}


def format_report(report: dict[str, Any]) -> str:
    """Monta o resumo por agente e por metrica."""
    lines = ["Banco Ágil — relatório de evals"]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in report["results"]:
        grouped[str(item["group"])].append(item)
    metric_totals: dict[str, list[float]] = defaultdict(list)
    for group, items in grouped.items():
        passed = sum(1 for item in items if item["passed"])
        lines.append(f"\n{group_label_pt(group)}: {passed}/{len(items)} casos determinísticos")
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
    """Modelo do agente. Sem chave, a factory levanta LLMConfigurationError."""
    if provider:
        return get_llm(provider=provider)  # type: ignore[arg-type]
    return get_llm()


def _resolve_judge(provider: str | None) -> Any:
    """Juiz. Sem chave, a factory levanta LLMConfigurationError."""
    return get_llm(provider=provider) if provider else get_llm()  # type: ignore[arg-type]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Roda os evals do Banco Agil.")
    parser.add_argument("--agent", default="all", choices=["all", *DATASETS.keys()])
    parser.add_argument("--provider", choices=["deepseek", "google"], default=None)
    parser.add_argument("--judge-provider", choices=["deepseek", "google"], default=None)
    args = parser.parse_args(argv)
    configure_observability()

    try:
        agent_llm = _resolve_agent_llm(args.provider)
        judge_llm = _resolve_judge(args.judge_provider)
    except LLMConfigurationError as exc:
        print(exc)
        return 2

    report = run_suite(
        args.agent,
        agent_llm=agent_llm,
        judge_llm=judge_llm,
        trace_settings=get_settings(),
        provider_label=args.provider or "factory",
    )
    print(format_report(report))
    _maybe_publish_langsmith(args.agent, args.provider or "auto", report)
    return 0 if all(item["passed"] for item in report["results"]) else 1


def _format_turns(turns: list[Any]) -> str:
    """Numera as falas do cliente para a coluna de entrada do LangSmith."""
    lines = [str(turn).strip() for turn in turns if str(turn).strip()]
    return "\n".join(f"{index}. {text}" for index, text in enumerate(lines, start=1))


def _masked(text: Any, enabled: bool) -> str:
    """Mascara CPF no texto que sai para o LangSmith. O anonymizer do Client só cobre runs."""
    value = str(text or "")
    return mask_cpf_in_text(value) if enabled else value


def _example_inputs(item: dict[str, Any], mask_pii: bool = True) -> dict[str, Any]:
    """Campos em português que identificam o caso no dataset do LangSmith."""
    return {
        "titulo": _masked(item.get("titulo") or item["id"], mask_pii),
        "mensagens": _masked(item.get("mensagens"), mask_pii),
        "grupo": group_label_pt(str(item.get("group") or "")),
        "id": item["id"],
    }


def _example_reference(item: dict[str, Any], mask_pii: bool = True) -> dict[str, Any]:
    """Texto esperado, em português, usado como referência no LangSmith."""
    return {"esperado": _masked(item.get("descricao"), mask_pii)}


def _maybe_publish_langsmith(agent: str, provider: str, report: dict[str, Any]) -> None:
    settings = get_settings()
    if not settings.langsmith_tracing or not settings.langsmith_api_key.strip():
        return
    dataset_name = f"banco-agil-{agent}"
    mask_pii = settings.langsmith_mask_pii
    try:
        from langsmith.evaluation import evaluate
        from langsmith.utils import LangSmithNotFoundError

        # Cliente com anonymizer, que mascara CPF nas runs do experimento.
        client = build_langsmith_client(settings)
        if client is None:
            print(
                "LangSmith nao recebeu o experimento (cliente indisponivel). O relatorio local permanece valido."
            )
            return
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
                "inputs": _example_inputs(item, mask_pii),
                "outputs": _example_reference(item, mask_pii),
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
            current_inputs = dict(getattr(example, "inputs", None) or {})
            current_outputs = dict(getattr(example, "outputs", None) or {})
            desired_inputs = _example_inputs(item, mask_pii)
            desired_outputs = _example_reference(item, mask_pii)
            if current_inputs != desired_inputs or current_outputs != desired_outputs:
                client.update_example(
                    example.id,
                    inputs=desired_inputs,
                    outputs=desired_outputs,
                )

        by_id = {str(item["id"]): item for item in report["results"]}

        def _target(inputs: dict[str, Any]) -> dict[str, Any]:
            item = by_id.get(str(inputs.get("id")))
            if item is None:
                return {"resposta": "", "aprovado": False, "scores": []}
            return {
                "resposta": _masked(item.get("resposta"), mask_pii),
                "aprovado": bool(item["passed"]),
                "scores": [
                    {
                        "metrica": metric_label_pt(str(score["key"])),
                        "nota": score["score"],
                        "comentario": _masked(score.get("comment"), mask_pii),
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
                        "comment": _masked(match.get("comment"), mask_pii),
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
