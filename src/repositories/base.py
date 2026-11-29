"""Utilitarios base de leitura e escrita atomica para arquivos CSV."""

from __future__ import annotations

import contextlib
import csv
import os
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path

from src.config.logging import get_logger
from src.domain.exceptions import DataRepositoryError

logger = get_logger(__name__)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Le todas as linhas de um arquivo CSV em UTF-8."""
    try:
        if not path.exists():
            raise FileNotFoundError(f"Arquivo CSV nao encontrado: {path}")
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            return [dict(row) for row in reader]
    except Exception as exc:
        logger.error("Erro ao ler CSV %s: %s", path, exc)
        raise DataRepositoryError(f"Falha ao ler arquivo de dados '{path.name}'.") from exc


def write_csv_rows_atomic(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[dict[str, str]],
) -> None:
    """Escreve linhas CSV de forma atomica (arquivo temporario + fsync + os.replace)."""
    tmp_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            writer = csv.DictWriter(tmp_file, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        os.replace(tmp_path, path)
        tmp_path = None
    except Exception as exc:
        logger.error("Erro ao gravar CSV %s: %s", path, exc)
        if tmp_path is not None and tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise DataRepositoryError(f"Falha ao gravar arquivo de dados '{path.name}'.") from exc
