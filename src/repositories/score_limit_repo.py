"""Repositorio de consulta de faixas de score em data/score_limite.csv."""

from __future__ import annotations

from pathlib import Path

from src.domain.exceptions import DataRepositoryError
from src.domain.models import ScoreLimitBand
from src.repositories.base import read_csv_rows


class ScoreLimitRepository:
    """Consulta o limite maximo permitido para um determinado score de credito."""

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path

    def list_bands(self) -> list[ScoreLimitBand]:
        rows = read_csv_rows(self.csv_path)
        try:
            return [ScoreLimitBand.model_validate(row) for row in rows]
        except Exception as exc:
            raise DataRepositoryError("Dados corrompidos em score_limite.csv.") from exc

    def get_max_limit_for_score(self, score: int) -> float:
        for band in self.list_bands():
            if band.score_min <= score <= band.score_max:
                return band.limite_maximo
        raise DataRepositoryError(
            f"Nenhuma faixa de limite cadastrada em score_limite.csv para o score {score}."
        )
