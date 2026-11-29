"""Testes unitarios dos repositorios CSV e escrita atomica (CA-000.2)."""

from pathlib import Path

import pytest

from src.domain.exceptions import ClientNotFoundError, DataRepositoryError
from src.repositories.base import write_csv_rows_atomic
from src.repositories.client_repo import ClientRepository
from src.repositories.limit_request_repo import LimitRequestRepository
from src.repositories.score_limit_repo import ScoreLimitRepository


def _seed_clients_csv(path: Path) -> Path:
    path.write_text(
        "cpf,nome,data_nascimento,limite_atual,score_credito\n"
        "11122233344,Ana Clara,1990-05-20,1000.00,250\n"
        "22233344455,Bruno Costa,1985-11-12,5000.00,720\n",
        encoding="utf-8",
    )
    return path


def _seed_score_limit_csv(path: Path) -> Path:
    path.write_text(
        "score_min,score_max,limite_maximo\n"
        "0,299,1000.00\n"
        "300,699,5000.00\n"
        "700,1000,15000.00\n",
        encoding="utf-8",
    )
    return path


def test_client_repo_find_and_update(tmp_path: Path) -> None:
    csv_path = _seed_clients_csv(tmp_path / "clientes.csv")
    repo = ClientRepository(csv_path)

    client = repo.find_by_cpf_and_dob("111.222.333-44", "20/05/1990")
    assert client is not None
    assert client.nome == "Ana Clara"
    assert client.limite_atual == 1000.0
    assert client.score_credito == 250

    assert repo.find_by_cpf_and_dob("11122233344", "21/05/1990") is None

    updated = repo.update_score("11122233344", 640)
    assert updated.score_credito == 640
    assert repo.find_by_cpf("11122233344").score_credito == 640  # type: ignore[union-attr]

    updated_limit = repo.update_limit("11122233344", 4500.5)
    assert updated_limit.limite_atual == 4500.5
    assert repo.find_by_cpf("11122233344").limite_atual == 4500.5  # type: ignore[union-attr]

    with pytest.raises(ClientNotFoundError):
        repo.update_score("99999999999", 500)


def test_score_limit_repo_lookup(tmp_path: Path) -> None:
    csv_path = _seed_score_limit_csv(tmp_path / "score_limite.csv")
    repo = ScoreLimitRepository(csv_path)

    assert repo.get_max_limit_for_score(0) == 1000.0
    assert repo.get_max_limit_for_score(299) == 1000.0
    assert repo.get_max_limit_for_score(500) == 5000.0
    assert repo.get_max_limit_for_score(850) == 15000.0


def test_limit_request_repo_lifecycle(tmp_path: Path) -> None:
    csv_path = tmp_path / "solicitacoes_aumento_limite.csv"
    repo = LimitRequestRepository(csv_path)

    created = repo.create_pending(
        cpf_cliente="111.222.333-44",
        limite_atual=1000.0,
        novo_limite_solicitado=5000.0,
        timestamp_iso="2026-11-29T16:30:00-03:00",
    )
    assert created.status_pedido == "pendente"
    assert created.cpf_cliente == "11122233344"

    updated = repo.update_status("11122233344", "2026-11-29T16:30:00-03:00", "rejeitado")
    assert updated.status_pedido == "rejeitado"

    all_rows = repo.list_all()
    assert len(all_rows) == 1
    assert all_rows[0].status_pedido == "rejeitado"


def test_atomic_write_preserves_original_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _seed_clients_csv(tmp_path / "clientes.csv")
    original_content = target.read_text(encoding="utf-8")

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise OSError("Simulated disk failure")

    monkeypatch.setattr("src.repositories.base.os.replace", _boom)

    with pytest.raises(DataRepositoryError):
        write_csv_rows_atomic(
            target,
            ("cpf", "nome"),
            [{"cpf": "00000000000", "nome": "Corrompido"}],
        )

    assert target.read_text(encoding="utf-8") == original_content
    leftover_tmps = list(tmp_path.glob("*.tmp"))
    assert leftover_tmps == []
