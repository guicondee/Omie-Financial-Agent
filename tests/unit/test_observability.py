"""Testes unitarios de observabilidade LangSmith e mascaramento de PII (CA-006.1 a CA-006.3)."""

from evals.evaluators import EvalExample, EvalRun, no_persona_leakage
from src.config.observability import (
    build_run_config,
    configure_observability,
    create_pii_anonymizer,
    mask_cpf_in_text,
)
from src.config.settings import Settings


def test_observability_graceful_degradation_when_disabled() -> None:
    settings = Settings(
        langsmith_tracing=False,
        langsmith_api_key="",
        _env_file=None,  # type: ignore[call-arg]
    )
    status = configure_observability(settings)
    assert status.enabled is False

    cfg = build_run_config(
        thread_id="thread-123",
        provider="deepseek",
        active_agent="triage",
        source="test",
        settings=settings,
    )
    assert cfg["configurable"]["thread_id"] == "thread-123"
    assert cfg["metadata"]["llm_provider"] == "deepseek"
    assert "provider:deepseek" in cfg["tags"]
    assert "callbacks" not in cfg


def test_observability_disabled_when_tracing_true_without_key() -> None:
    settings = Settings(
        langsmith_tracing=True,
        langsmith_api_key="",
        _env_file=None,  # type: ignore[call-arg]
    )
    status = configure_observability(settings)
    assert status.enabled is False
    assert "LANGSMITH_API_KEY" in (status.reason or "")


def test_mask_cpf_in_text_and_nested_anonymizer() -> None:
    assert mask_cpf_in_text("Meu CPF é 123.456.789-01.") == "Meu CPF é ***.***.***-**."
    assert mask_cpf_in_text("CPF 12345678901 confirmado") == "CPF *********** confirmado"

    anonymizer = create_pii_anonymizer()
    payload = {
        "messages": [
            {"role": "user", "content": "Olá, meu CPF é 123.456.789-01"},
            {"role": "assistant", "content": "Confirmando 12345678901"},
        ],
        "meta": {"valor": 5000.0},
    }
    masked = anonymizer(payload)
    assert masked["messages"][0]["content"] == "Olá, meu CPF é ***.***.***-**"
    assert masked["messages"][1]["content"] == "Confirmando ***********"
    assert masked["meta"]["valor"] == 5000.0


def test_persona_leakage_flags_internal_agent_name() -> None:
    run = EvalRun(
        {
            "assistant_texts": ["Vou transferir você para o Agente de Crédito"],
            "tool_names": [],
            "state": {},
        }
    )
    score = no_persona_leakage(run, EvalExample(inputs={}, outputs={}))
    assert score["score"] == 0.0
    assert "credito" in score["comment"]
