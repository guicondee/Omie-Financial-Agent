"""Testes unitarios da LLM Factory: DeepSeek por padrao, Gemini como fallback."""

import pytest
from langchain_deepseek import ChatDeepSeek
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config.llm import get_llm, resolve_llm_provider
from src.config.settings import Settings
from src.domain.exceptions import LLMConfigurationError


def test_get_llm_prefers_deepseek_when_both_keys_present() -> None:
    settings = Settings(
        deepseek_api_key="fake-deepseek-key",
        google_api_key="fake-google-key",
        deepseek_model="deepseek-chat",
        _env_file=None,  # type: ignore[call-arg]
    )
    assert resolve_llm_provider(settings) == "deepseek"
    llm = get_llm(settings=settings)
    assert isinstance(llm, ChatDeepSeek)
    assert llm.extra_body == {"thinking": {"type": "disabled"}}


def test_get_llm_falls_back_to_gemini_without_deepseek_key() -> None:
    settings = Settings(
        deepseek_api_key="",
        google_api_key="fake-google-key",
        google_model="gemini-2.5-flash",
        _env_file=None,  # type: ignore[call-arg]
    )
    assert resolve_llm_provider(settings) == "google"
    llm = get_llm(settings=settings)
    assert isinstance(llm, ChatGoogleGenerativeAI)


def test_get_llm_missing_keys_raises() -> None:
    settings = Settings(
        deepseek_api_key="",
        google_api_key="",
        _env_file=None,  # type: ignore[call-arg]
    )
    with pytest.raises(LLMConfigurationError, match="DEEPSEEK_API_KEY"):
        get_llm(settings=settings)


def test_explicit_provider_does_not_fallback() -> None:
    settings = Settings(
        deepseek_api_key="",
        google_api_key="fake-google-key",
        _env_file=None,  # type: ignore[call-arg]
    )
    with pytest.raises(LLMConfigurationError, match="DEEPSEEK_API_KEY"):
        get_llm(provider="deepseek", settings=settings)
