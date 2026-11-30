"""Regras deterministicas de aumento de limite (CA-003.2, CA-003.3 e CA-003.5)."""

from pathlib import Path

from src.agents.credit_agent import (
    CreditAmountIntent,
    classify_amount_intent,
    parse_requested_amount,
    request_credit_limit_increase,
)
from src.repositories.client_repo import ClientRepository
from src.repositories.limit_request_repo import LimitRequestRepository
from src.repositories.score_limit_repo import ScoreLimitRepository

BANDS = (
    "score_min,score_max,limite_maximo\n"
    "0,299,1000.00\n"
    "300,499,3000.00\n"
    "500,699,7000.00\n"
    "700,849,15000.00\n"
    "850,1000,30000.00\n"
)


def _repos(
    tmp_path: Path, limite: str, score: str
) -> tuple[ClientRepository, ScoreLimitRepository, LimitRequestRepository]:
    clients = tmp_path / "clientes.csv"
    clients.write_text(
        "cpf,nome,data_nascimento,limite_atual,score_credito\n"
        f"11122233344,Ana Clara Silva,1990-05-20,{limite},{score}\n"
        "22233344455,Bruno Henrique Costa,1985-11-12,2500.00,450\n",
        encoding="utf-8",
    )
    (tmp_path / "score_limite.csv").write_text(BANDS, encoding="utf-8")
    return (
        ClientRepository(clients),
        ScoreLimitRepository(tmp_path / "score_limite.csv"),
        LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv"),
    )


def test_parse_requested_amount_ignores_cpf_and_reads_brl() -> None:
    assert parse_requested_amount("Quero aumentar meu limite para R$ 10.000,00") == 10000.0
    assert parse_requested_amount("CPF 111.222.333-44, pode ser 5000") == 5000.0
    assert parse_requested_amount("quero -500") == -500.0
    assert parse_requested_amount("qual é o meu limite atual?") is None


def test_parse_requested_amount_reads_spoken_scales() -> None:
    assert parse_requested_amount("quero 10 mil") == 10000.0
    assert parse_requested_amount("10mil") == 10000.0
    assert parse_requested_amount("pode ser R$ 10 mil") == 10000.0
    assert parse_requested_amount("2,5 mil") == 2500.0
    assert parse_requested_amount("1 milhão") == 1_000_000.0
    assert parse_requested_amount("10k") == 10000.0
    assert parse_requested_amount("10.000") == 10000.0


def test_ceiling_question_does_not_count_as_request() -> None:
    def _forbidden() -> None:
        raise AssertionError("o modelo não entra em pedido explícito nem em pergunta clara")

    question = "entendi, posso escolher até 7 mil então?"
    assert classify_amount_intent(question, "O limite máximo é R$ 7.000,00.", _forbidden) == "pergunta"
    assert classify_amount_intent("quero 7 mil", "", _forbidden) == "solicitar"


def test_ambiguous_amount_uses_llm_and_falls_back() -> None:
    class _Ask:
        def with_structured_output(self, schema: object) -> "_Ask":
            return self

        def invoke(self, messages: object) -> CreditAmountIntent:
            return CreditAmountIntent(kind="pergunta")

    assert classify_amount_intent("7 mil fica bom", "O teto é R$ 7.000,00.", lambda: _Ask()) == "pergunta"

    class _Down:
        def with_structured_output(self, schema: object) -> "_Down":
            return self

        def invoke(self, messages: object) -> CreditAmountIntent:
            raise RuntimeError("sem rede")

    assert classify_amount_intent("7 mil fica bom", "", lambda: _Down()) == "solicitar"


def test_increase_approved_updates_client_and_request(tmp_path: Path) -> None:
    clients, scores, requests = _repos(tmp_path, "2000.00", "750")
    result = request_credit_limit_increase(
        cpf="11122233344",
        novo_limite_solicitado=10000,
        client_repo=clients,
        score_repo=scores,
        request_repo=requests,
    )
    assert result["status"] == "aprovado"
    assert result["limite_maximo_permitido"] == 15000.0
    assert "T" in str(result["data_hora_solicitacao"])
    stored = requests.list_all()
    assert len(stored) == 1
    assert stored[0].status_pedido == "aprovado"
    assert stored[0].novo_limite_solicitado == 10000.0
    assert clients.find_by_cpf("11122233344").limite_atual == 10000.0  # type: ignore[union-attr]
    assert clients.find_by_cpf("22233344455").limite_atual == 2500.0  # type: ignore[union-attr]


def test_increase_rejected_keeps_current_limit(tmp_path: Path) -> None:
    clients, scores, requests = _repos(tmp_path, "1000.00", "250")
    result = request_credit_limit_increase(
        cpf="11122233344",
        novo_limite_solicitado=5000,
        client_repo=clients,
        score_repo=scores,
        request_repo=requests,
    )
    assert result["status"] == "rejeitado"
    assert result["limite_maximo_permitido"] == 1000.0
    stored = requests.list_all()
    assert stored[0].status_pedido == "rejeitado"
    assert clients.find_by_cpf("11122233344").limite_atual == 1000.0  # type: ignore[union-attr]


def test_invalid_amount_does_not_write_request(tmp_path: Path) -> None:
    clients, scores, requests = _repos(tmp_path, "5000.00", "620")
    below = request_credit_limit_increase(
        cpf="11122233344",
        novo_limite_solicitado=3000,
        client_repo=clients,
        score_repo=scores,
        request_repo=requests,
    )
    negative = request_credit_limit_increase(
        cpf="11122233344",
        novo_limite_solicitado=-500,
        client_repo=clients,
        score_repo=scores,
        request_repo=requests,
    )
    assert below["status"] == "invalid_value"
    assert below["detail"] == "not_above_current"
    assert negative["status"] == "invalid_value"
    assert negative["detail"] == "non_positive"
    assert requests.list_all() == []
    assert clients.find_by_cpf("11122233344").limite_atual == 5000.0  # type: ignore[union-attr]


def test_missing_score_band_returns_error_without_changing_limit(tmp_path: Path) -> None:
    clients, _, requests = _repos(tmp_path, "1000.00", "250")
    narrow = tmp_path / "score_estreito.csv"
    narrow.write_text("score_min,score_max,limite_maximo\n0,100,1000.00\n", encoding="utf-8")
    result = request_credit_limit_increase(
        cpf="11122233344",
        novo_limite_solicitado=5000,
        client_repo=clients,
        score_repo=ScoreLimitRepository(narrow),
        request_repo=requests,
    )
    assert result["status"] == "error"
    assert requests.list_all()[0].status_pedido == "pendente"
    assert clients.find_by_cpf("11122233344").limite_atual == 1000.0  # type: ignore[union-attr]
