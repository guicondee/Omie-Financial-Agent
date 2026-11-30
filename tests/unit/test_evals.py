"""Avaliadores e isolamento dos evals (CA-006.3 e CA-006.4)."""

from pathlib import Path

from langsmith.utils import LangSmithNotFoundError

from evals.evaluators import EvalExample, EvalRun, no_persona_leakage
from evals.run_evals import RegexFallbackLLM, _maybe_publish_langsmith, run_suite
from src.config.settings import Settings


def test_no_persona_leakage_flags_internal_agent_name() -> None:
    run = EvalRun({"assistant_texts": ["Vou transferir você para o Agente de Crédito"]})
    example = EvalExample(inputs={"agent": "credit"}, outputs={})
    result = no_persona_leakage(run, example)
    assert result["score"] == 0.0
    assert "agente de credito" in result["comment"]


def test_langsmith_publish_uses_dataset_name(monkeypatch) -> None:
    settings = Settings(
        langsmith_tracing=True,
        langsmith_api_key="lsv2_test",
        langsmith_endpoint="https://example.test",
        _env_file=None,  # type: ignore[call-arg]
    )
    monkeypatch.setattr("evals.run_evals.get_settings", lambda: settings)
    seen: dict[str, object] = {}

    class _Dataset:
        id = "dataset-1"

    class _Example:
        def __init__(self, example_id: str) -> None:
            self.inputs = {"id": example_id}

    class _Client:
        def __init__(self, **kwargs: object) -> None:
            seen["endpoint"] = kwargs.get("api_url")

        def read_dataset(self, *, dataset_name: str) -> _Dataset:
            if seen.get("created") != dataset_name:
                raise LangSmithNotFoundError("ausente")
            return _Dataset()

        def create_dataset(self, dataset_name: str, *, description: str) -> _Dataset:
            seen["created"] = dataset_name
            seen["description"] = description
            return _Dataset()

        def list_examples(self, *, dataset_id: str) -> list[_Example]:
            assert dataset_id == "dataset-1"
            return []

        def create_examples(self, *, dataset_id: str, examples: list[dict[str, object]]) -> None:
            seen["examples"] = examples

    def _evaluate(target, data: str, **kwargs: object) -> None:
        seen["data"] = data
        seen["prefix"] = kwargs["experiment_prefix"]
        seen["output"] = target({"id": "caso-1"})

    monkeypatch.setattr("langsmith.Client", _Client)
    monkeypatch.setattr("langsmith.evaluation.evaluate", _evaluate)

    _maybe_publish_langsmith(
        "triage",
        "factory",
        {
            "results": [
                {
                    "id": "caso-1",
                    "group": "triage",
                    "passed": True,
                    "scores": [{"key": "no_persona_leakage", "score": 1.0, "comment": "ok"}],
                }
            ]
        },
    )

    assert seen["created"] == "banco-agil-triage"
    assert seen["data"] == "banco-agil-triage"
    assert seen["prefix"] == "banco-agil-triage-factory"
    assert seen["output"] == {
        "passed": True,
        "scores": [{"key": "no_persona_leakage", "score": 1.0}],
    }


def test_run_suite_does_not_change_official_csvs(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    clients = data / "clientes.csv"
    clients.write_text("cpf,nome,data_nascimento,limite_atual,score_credito\n", encoding="utf-8")
    score = data / "score_limite.csv"
    score.write_text(
        "score_min,score_max,limite_maximo\n0,299,1000.00\n300,499,3000.00\n"
        "500,699,7000.00\n700,849,15000.00\n850,1000,30000.00\n",
        encoding="utf-8",
    )
    requests = data / "solicitacoes_aumento_limite.csv"
    requests.write_text(
        "cpf_cliente,data_hora_solicitacao,limite_atual,novo_limite_solicitado,status_pedido\n"
        "11122233344,2026-11-30T09:00:00-03:00,1000.00,5000.00,rejeitado\n",
        encoding="utf-8",
    )
    before = {path.name: path.read_bytes() for path in (clients, score, requests)}

    report = run_suite(
        "triage",
        agent_llm=RegexFallbackLLM(),
        offline_only=True,
        source_data=data,
    )

    after = {path.name: path.read_bytes() for path in (clients, score, requests)}
    assert after == before
    assert report["results"]
    assert all(item["passed"] for item in report["results"])
