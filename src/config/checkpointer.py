"""Factory de checkpointer LangGraph (PostgreSQL com fallback controlado para memoria)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from src.config.logging import get_logger
from src.config.settings import Settings, get_settings

logger = get_logger(__name__)


@dataclass
class CheckpointerBundle:
    """Agrupa o checkpointer ativo e recursos de conexao para ciclo de vida limpo."""

    backend: str
    checkpointer: BaseCheckpointSaver
    pool: ConnectionPool | None = None
    warning: str | None = None

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()


def create_checkpointer(
    settings: Settings | None = None,
    *,
    allow_memory_fallback: bool = False,
) -> CheckpointerBundle:
    """Cria PostgresSaver (padrao) ou InMemorySaver conforme configuracao."""
    cfg = settings or get_settings()

    if cfg.checkpointer_backend == "memory":
        logger.info("Checkpointer inicializado em memoria (CHECKPOINTER_BACKEND=memory).")
        return CheckpointerBundle(backend="memory", checkpointer=InMemorySaver())

    pool: ConnectionPool[Any] | None = None
    try:
        pool = ConnectionPool(
            conninfo=cfg.database_url,
            max_size=10,
            open=True,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
        )
        pool.wait(timeout=5.0)
        saver = PostgresSaver(pool)
        saver.setup()
        logger.info("PostgresSaver inicializado com sucesso.")
        return CheckpointerBundle(backend="postgres", checkpointer=saver, pool=pool)
    except Exception as exc:
        if pool is not None:
            pool.close()
        logger.error("Falha ao inicializar PostgresSaver: %s", exc)
        if allow_memory_fallback:
            warning = (
                "PostgreSQL indisponivel; operando temporariamente em memoria. "
                "Suba o banco com 'docker compose up -d' para persistencia real."
            )
            logger.warning(warning)
            return CheckpointerBundle(
                backend="memory",
                checkpointer=InMemorySaver(),
                warning=warning,
            )
        raise
