"""Avaliadores e isolamento dos evals (CA-006.3 e CA-006.4)."""

from pathlib import Path

from langsmith.utils import LangSmithNotFoundError

from evals.evaluators import (
    EvalExample,
    EvalRun,
    JudgeVerdict,
    expected_tool_calls,
    factual_grounding,
    no_persona_leakage,
)
from evals.run_evals import _maybe_publish_langsmith, run_suite
from src.agents.common_tools import assistant_message
from src.config.settings import Settings


def test_no_persona_leakage_flags_internal_agent_name() -> None:
    """Resposta que cita "Agente de Crédito" recebe nota 0 e o termo aparece no comentário."""
    run = EvalRun({"assistant_texts": ["Vou transferir você para o Agente de Crédito"]})
    example = EvalExample(inputs={"agent": "credit"}, outputs={})
    result = no_persona_leakage(run, example)
    assert result["score"] == 0.0
    assert "agente de credito" in result["comment"]


def test_langsmith_publish_uses_dataset_name(monkeypatch) -> None:
    """Publicar no LangSmith cria o dataset certo, com CPF mascarado, e envia as notas locais.

    Sem rede: o cliente do LangSmith (`_Client`) e a função `evaluate` são trocados por fakes
    que só anotam em `seen` o que receberam. O teste confere o que foi enviado:
    nome do dataset e do experimento, exemplos criados e o resultado devolvido pelo `_target`.
    """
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
        seen["evaluators"] = [
            getattr(fn, "__name__", "") for fn in (kwargs.get("evaluators") or [])
        ]
        seen["output"] = target({"id": "caso-1"})

    monkeypatch.setattr("evals.run_evals.build_langsmith_client", lambda _settings: _Client())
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
                    "titulo": "Caso de triagem",
                    "descricao": "Autentica e segue para crédito.",
                    "mensagens": "1. 111.222.333-44",
                    "resposta": "Olá! Vamos consultar seu limite.",
                    "scores": [{"key": "no_persona_leakage", "score": 1.0, "comment": "ok"}],
                }
            ]
        },
    )

    assert seen["created"] == "banco-agil-triage"
    assert seen["data"] == "banco-agil-triage"
    assert seen["prefix"] == "banco-agil-triage-factory"
    assert seen["evaluators"] == ["sem_vazamento_de_persona"]
    assert seen["examples"] == [
        {
            "inputs": {
                "titulo": "Caso de triagem",
                "mensagens": "1. ***.***.***-**",
                "grupo": "Triagem",
                "id": "caso-1",
            },
            "outputs": {"esperado": "Autentica e segue para crédito."},
        }
    ]
    assert seen["output"] == {
        "resposta": "Olá! Vamos consultar seu limite.",
        "aprovado": True,
        "scores": [
            {
                "metrica": "sem_vazamento_de_persona",
                "nota": 1.0,
                "comentario": "ok",
            }
        ],
    }


def test_langsmith_publish_updates_existing_example_title(monkeypatch) -> None:
    """Se o exemplo já existe no dataset com título antigo, ele é ATUALIZADO, não duplicado.

    O fake devolve um exemplo com o título técnico antigo ("credit_limit_query"). O teste
    confere que `update_example` recebe o título novo em português e que `create_examples`
    não é chamado.
    """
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
        def __init__(self) -> None:
            self.id = "example-1"
            self.inputs = {"id": "caso-1", "titulo": "credit_limit_query"}
            self.outputs = {"aprovado": True, "titulo": "credit_limit_query"}

    class _Client:
        def __init__(self, **_kwargs: object) -> None:
            return None

        def read_dataset(self, *, dataset_name: str) -> _Dataset:
            assert dataset_name == "banco-agil-credit"
            return _Dataset()

        def list_examples(self, *, dataset_id: str) -> list[_Example]:
            assert dataset_id == "dataset-1"
            return [_Example()]

        def create_examples(self, *, dataset_id: str, examples: list[dict[str, object]]) -> None:
            seen["created"] = examples

        def update_example(
            self,
            example_id: str,
            *,
            inputs: dict[str, object],
            outputs: dict[str, object],
        ) -> None:
            seen["updated_id"] = example_id
            seen["inputs"] = inputs
            seen["outputs"] = outputs

    def _evaluate(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("evals.run_evals.build_langsmith_client", lambda _settings: _Client())
    monkeypatch.setattr("langsmith.evaluation.evaluate", _evaluate)

    _maybe_publish_langsmith(
        "credit",
        "deepseek",
        {
            "results": [
                {
                    "id": "caso-1",
                    "group": "credit",
                    "passed": True,
                    "titulo": "Consulta do limite atual",
                    "descricao": "Cliente autenticado pergunta o limite.",
                    "mensagens": "1. qual é o meu limite atual?",
                    "resposta": "Seu limite atual é R$ 3.000,00.",
                    "scores": [],
                }
            ]
        },
    )

    assert seen.get("created") is None
    assert seen["updated_id"] == "example-1"
    assert seen["inputs"] == {
        "titulo": "Consulta do limite atual",
        "mensagens": "1. qual é o meu limite atual?",
        "grupo": "Crédito",
        "id": "caso-1",
    }
    assert seen["outputs"] == {"esperado": "Cliente autenticado pergunta o limite."}


def test_publish_keeps_cpf_when_mask_pii_is_off(monkeypatch) -> None:
    """Com `langsmith_mask_pii=False`, o CPF vai sem máscara (contraste com o teste de mascaramento)."""
    settings = Settings(
        langsmith_tracing=True,
        langsmith_api_key="lsv2_test",
        langsmith_mask_pii=False,
        _env_file=None,  # type: ignore[call-arg]
    )
    monkeypatch.setattr("evals.run_evals.get_settings", lambda: settings)
    seen: dict[str, object] = {}

    class _Dataset:
        id = "dataset-1"

    class _Client:
        def read_dataset(self, *, dataset_name: str) -> _Dataset:
            return _Dataset()

        def list_examples(self, *, dataset_id: str) -> list[object]:
            return []

        def create_examples(self, *, dataset_id: str, examples: list[dict[str, object]]) -> None:
            seen["examples"] = examples

    monkeypatch.setattr("evals.run_evals.build_langsmith_client", lambda _settings: _Client())
    monkeypatch.setattr("langsmith.evaluation.evaluate", lambda *_a, **_k: None)

    _maybe_publish_langsmith(
        "triage",
        "factory",
        {
            "results": [
                {
                    "id": "caso-1",
                    "group": "triage",
                    "passed": True,
                    "titulo": "Caso de triagem",
                    "descricao": "Autentica com 111.222.333-44.",
                    "mensagens": "1. 111.222.333-44",
                    "resposta": "",
                    "scores": [],
                }
            ]
        },
    )

    example = seen["examples"][0]  # type: ignore[index]
    assert example["inputs"]["mensagens"] == "1. 111.222.333-44"
    assert example["outputs"] == {"esperado": "Autentica com 111.222.333-44."}


def test_expected_tool_calls_accepts_return_to_credit_for_interview() -> None:
    """Na entrevista, `return_to_credit` está no escopo permitido (regressão de um nome antigo)."""
    run = EvalRun({"tool_names": ["return_to_credit"]})
    example = EvalExample(
        inputs={"agent": "interview", "group": "interview"},
        outputs={"required_tools": ["return_to_credit"]},
    )

    result = expected_tool_calls(run, example)

    assert result["score"] == 1.0


def test_factual_grounding_receives_tool_results_json() -> None:
    """O juiz de fidelidade recebe no prompt o JSON real das tools, para comparar números.

    O `_Judge` falso captura o texto enviado e devolve nota 1. O que se verifica é o
    CONTEÚDO do prompt (o JSON com `bid_brl` e `R$ 5,82`), e não a qualidade de um juiz real.
    """
    seen: dict[str, object] = {}

    class _Structured:
        def invoke(self, messages: list[object]) -> JudgeVerdict:
            human = messages[-1]
            content = human[1] if isinstance(human, tuple) else getattr(human, "content", "")
            seen["prompt"] = str(content)
            return JudgeVerdict(passed=True, score=1.0, reasoning="Números batem com o JSON.")

    class _Judge:
        def with_structured_output(self, _schema: type[JudgeVerdict]) -> _Structured:
            return _Structured()

    message = assistant_message(
        "A cotação atual é R$ 5,82 na compra e R$ 5,84 na venda.",
        ["get_exchange_rate"],
        [
            {
                "tool_name": "get_exchange_rate",
                "success": True,
                "output_data": {
                    "status": "ok",
                    "bid": 5.82,
                    "ask": 5.84,
                    "bid_brl": "R$ 5,82",
                    "ask_brl": "R$ 5,84",
                },
            }
        ],
    )
    run = EvalRun(
        {
            "assistant_texts": [str(message.content)],
            "tool_names": ["get_exchange_rate"],
            "tool_results": list((message.response_metadata or {}).get("tool_results") or []),
        }
    )
    example = EvalExample(
        inputs={"agent": "exchange"},
        outputs={"grounding_reference": "Deve informar compra e venda de USD-BRL."},
    )

    result = factual_grounding(run, example, _Judge())

    assert result["score"] == 1.0
    prompt = str(seen["prompt"])
    assert "bid_brl" in prompt
    assert "R$ 5,82" in prompt
    assert "get_exchange_rate" in prompt


def test_run_suite_does_not_change_official_csvs(tmp_path: Path) -> None:
    """Rodar os evals não altera os CSVs oficiais (o runner trabalha em cópias temporárias).

    Cria uma pasta `data/` falsa, guarda os bytes dos 3 CSVs, roda o dataset de triagem inteiro
    (LLM do agente e juiz falsos, sem rede) e compara os bytes antes e depois.
    """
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

    class _RegexTriageLLM:
        """Sem provedor: a triagem cai na extração por regex que já existe em produção."""

        def with_structured_output(self, _schema: type[object]):
            return self

        def invoke(self, _messages: list[object]) -> object:
            raise RuntimeError("teste sem provedor")

        def bind_tools(self, _tools: list[object]):
            return self

    class _PassingJudge:
        def with_structured_output(self, _schema: type[JudgeVerdict]):
            return self

        def invoke(self, _messages: list[object]) -> JudgeVerdict:
            return JudgeVerdict(passed=True, score=1.0, reasoning="Números e tom conferem.")

    report = run_suite(
        "triage",
        agent_llm=_RegexTriageLLM(),
        judge_llm=_PassingJudge(),
        source_data=data,
    )

    after = {path.name: path.read_bytes() for path in (clients, score, requests)}
    assert after == before
    assert report["results"]
    assert all(item["passed"] for item in report["results"])
