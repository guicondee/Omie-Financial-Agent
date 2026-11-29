"""Repositorio de acesso e atualizacao de data/clientes.csv."""

from __future__ import annotations

from pathlib import Path

from src.domain.exceptions import ClientNotFoundError, DataRepositoryError
from src.domain.models import ClientRecord
from src.domain.normalizers import normalize_birth_date, normalize_cpf
from src.repositories.base import read_csv_rows, write_csv_rows_atomic

CLIENT_FIELDNAMES = (
    "cpf",
    "nome",
    "data_nascimento",
    "limite_atual",
    "score_credito",
)


class ClientRepository:
    """Gerencia leitura e escrita atomica na base de clientes (clientes.csv)."""

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path

    def list_all(self) -> list[ClientRecord]:
        rows = read_csv_rows(self.csv_path)
        try:
            return [ClientRecord.model_validate(row) for row in rows]
        except Exception as exc:
            raise DataRepositoryError("Dados corrompidos em clientes.csv.") from exc

    def find_by_cpf(self, cpf: str) -> ClientRecord | None:
        normalized_cpf = normalize_cpf(cpf)
        for client in self.list_all():
            if client.cpf == normalized_cpf:
                return client
        return None

    def find_by_cpf_and_dob(self, cpf: str, birth_date: str) -> ClientRecord | None:
        normalized_cpf = normalize_cpf(cpf)
        normalized_dob = normalize_birth_date(birth_date)
        for client in self.list_all():
            if client.cpf == normalized_cpf and client.data_nascimento == normalized_dob:
                return client
        return None

    def update_limit(self, cpf: str, new_limit: float) -> ClientRecord:
        normalized_cpf = normalize_cpf(cpf)
        clients = self.list_all()
        updated: ClientRecord | None = None
        new_clients: list[ClientRecord] = []

        for client in clients:
            if client.cpf == normalized_cpf:
                updated = client.model_copy(update={"limite_atual": round(float(new_limit), 2)})
                new_clients.append(updated)
            else:
                new_clients.append(client)

        if updated is None:
            raise ClientNotFoundError("Cliente nao encontrado para atualizacao de limite.")

        write_csv_rows_atomic(
            self.csv_path,
            CLIENT_FIELDNAMES,
            [c.to_csv_row() for c in new_clients],
        )
        return updated

    def update_score(self, cpf: str, new_score: int) -> ClientRecord:
        normalized_cpf = normalize_cpf(cpf)
        clamped_score = max(0, min(1000, int(new_score)))
        clients = self.list_all()
        updated: ClientRecord | None = None
        new_clients: list[ClientRecord] = []

        for client in clients:
            if client.cpf == normalized_cpf:
                updated = client.model_copy(update={"score_credito": clamped_score})
                new_clients.append(updated)
            else:
                new_clients.append(client)

        if updated is None:
            raise ClientNotFoundError("Cliente nao encontrado para atualizacao de score.")

        write_csv_rows_atomic(
            self.csv_path,
            CLIENT_FIELDNAMES,
            [c.to_csv_row() for c in new_clients],
        )
        return updated
