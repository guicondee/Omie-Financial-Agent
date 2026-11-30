"""LLM Factory para DeepSeek, com fallback para Google Gemini."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_deepseek import ChatDeepSeek
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config.settings import LLMProvider, Settings, get_settings
from src.domain.exceptions import LLMConfigurationError


def resolve_llm_provider(settings: Settings | None = None) -> LLMProvider:
    """Prefere DeepSeek quando a chave existe; caso contrario, usa Gemini."""
    cfg = settings or get_settings()
    if cfg.deepseek_api_key.strip():
        return "deepseek"
    if cfg.google_api_key.strip():
        return "google"
    raise LLMConfigurationError(
        "Nenhuma chave de LLM configurada. Defina DEEPSEEK_API_KEY "
        "ou GOOGLE_API_KEY no arquivo .env."
    )


def get_llm(
    provider: LLMProvider | None = None,
    model: str | None = None,
    temperature: float | None = None,
    settings: Settings | None = None,
) -> BaseChatModel:
    """Instancia DeepSeek, ou Gemini quando a chave do DeepSeek nao existe."""
    cfg = settings or get_settings()
    selected_provider = provider or resolve_llm_provider(cfg)
    selected_temp = cfg.llm_temperature if temperature is None else temperature

    if selected_provider == "google":
        if not cfg.google_api_key.strip():
            raise LLMConfigurationError(
                "GOOGLE_API_KEY nao configurada. Defina GOOGLE_API_KEY no arquivo .env."
            )
        return ChatGoogleGenerativeAI(
            model=model or cfg.google_model,
            google_api_key=cfg.google_api_key,
            temperature=selected_temp,
        )

    if selected_provider == "deepseek":
        if not cfg.deepseek_api_key.strip():
            raise LLMConfigurationError(
                "DEEPSEEK_API_KEY nao configurada. Defina DEEPSEEK_API_KEY no arquivo .env."
            )
        return ChatDeepSeek(
            model=model or cfg.deepseek_model,
            api_key=cfg.deepseek_api_key,
            temperature=selected_temp,
            # O flash entra em thinking mode e rejeita tool_choice nomeado,
            # usado por with_structured_output na Triagem.
            extra_body={"thinking": {"type": "disabled"}},
        )

    raise LLMConfigurationError(
        f"Provedor de LLM nao suportado: '{selected_provider}'. Use 'deepseek' ou 'google'."
    )
