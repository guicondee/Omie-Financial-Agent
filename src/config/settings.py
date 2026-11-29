"""Configuracoes tipadas carregadas via variaveis de ambiente (.env)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["google", "deepseek"]
CheckpointerBackend = Literal["postgres", "memory"]


class Settings(BaseSettings):
    """Configuracao central do Banco Agil."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: LLMProvider = "deepseek"
    llm_temperature: float = 0.1

    google_api_key: str = ""
    google_model: str = "gemini-2.5-flash"

    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-chat"

    checkpointer_backend: CheckpointerBackend = "postgres"
    database_url: str = "postgresql://postgres:postgres@localhost:5432/banco_agil"

    data_dir: str = "data"
    log_level: str = "INFO"

    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "banco-agil"
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_mask_pii: bool = True

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Retorna instancia cacheada de Settings."""
    return Settings()
