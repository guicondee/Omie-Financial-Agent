"""Repositorio de registro formal em data/solicitacoes_aumento_limite.csv."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from src.domain.exceptions import DataRepositoryError
from src.domain.models import LimitIncreaseRequest, RequestStatus
from src.domain.normalizers import normalize_cpf
from src.repositories.base import read_csv_rows, write_csv_rows_atomic

LIMIT_REQUEST_FIELDNAMES = (
    "cpf_cliente",
    "data_hora_solicitacao",
    "limite_atual",
    "novo_limite_solicitado",
    "status_pedido",
)


class LimitRequestRepository:
    """Persiste solicitacoes de aumento de limite com escrita atomica."""

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path

    def _ensure_file(self) -> None:
        if not self.csv_path.exists():
            write_csv_rows_atomic(self.csv_path, LIMIT_REQUEST_FIELDNAMES, [])

    def list_all(self) -> list[LimitIncreaseRequest]:
        self._ensure_file()
        rows = read_csv_rows(self.csv_path)
        try:
            return [LimitIncreaseRequest.model_validate(row) for row in rows]
        except Exception as exc:
            raise DataRepositoryError(
                "Dados corrompidos em solicitacoes_aumento_limite.csv."
            ) from exc

    def create_pending(
        self,
        cpf_cliente: str,
        limite_atual: float,
        novo_limite_solicitado: float,
        timestamp_iso: str | None = None,
    ) -> LimitIncreaseRequest:
        self._ensure_file()
        requests = self.list_all()
        record = LimitIncreaseRequest(
            cpf_cliente=normalize_cpf(cpf_cliente),
            data_hora_solicitacao=timestamp_iso
            or datetime.now(UTC).astimezone().isoformat(timespec="microseconds"),
            limite_atual=round(float(limite_atual), 2),
            novo_limite_solicitado=round(float(novo_limite_solicitado), 2),
            status_pedido="pendente",
        )
        requests.append(record)
        write_csv_rows_atomic(
            self.csv_path,
            LIMIT_REQUEST_FIELDNAMES,
            [item.to_csv_row() for item in requests],
        )
        return record

    def update_status(
        self,
        cpf_cliente: str,
        data_hora_solicitacao: str,
        new_status: RequestStatus,
    ) -> LimitIncreaseRequest:
        normalized_cpf = normalize_cpf(cpf_cliente)
        requests = self.list_all()
        match_index: int | None = None
        for index, item in enumerate(requests):
            if (
                item.cpf_cliente == normalized_cpf
                and item.data_hora_solicitacao == data_hora_solicitacao
            ):
                match_index = index

        if match_index is None:
            raise DataRepositoryError(
                "Solicitacao de aumento de limite nao encontrada para atualizacao de status."
            )

        updated = requests[match_index].model_copy(update={"status_pedido": new_status})
        new_requests = list(requests)
        new_requests[match_index] = updated

        write_csv_rows_atomic(
            self.csv_path,
            LIMIT_REQUEST_FIELDNAMES,
            [item.to_csv_row() for item in new_requests],
        )
        return updated
