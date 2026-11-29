"""Testes unitarios dos normalizadores de dominio (CA-000.1)."""

import pytest

from src.domain.exceptions import InvalidInputError
from src.domain.normalizers import normalize_birth_date, normalize_cpf, normalize_text


def test_normalize_cpf_formatted_and_plain() -> None:
    assert normalize_cpf("123.456.789-01") == "12345678901"
    assert normalize_cpf(" 12345678901 ") == "12345678901"
    assert normalize_cpf("123 456 789-01") == "12345678901"


@pytest.mark.parametrize("invalid_cpf", ["", "   ", "12345", "123456789012", "123.456.789-AB"])
def test_normalize_cpf_invalid(invalid_cpf: str) -> None:
    with pytest.raises(InvalidInputError):
        normalize_cpf(invalid_cpf)


def test_normalize_birth_date_formats() -> None:
    assert normalize_birth_date("15/03/1990") == "1990-03-15"
    assert normalize_birth_date("15-03-1990") == "1990-03-15"
    assert normalize_birth_date("1990-03-15") == "1990-03-15"


@pytest.mark.parametrize("invalid_date", ["", "32/13/1990", "29/02/2023", "2099-01-01", "1850-01-01"])
def test_normalize_birth_date_invalid(invalid_date: str) -> None:
    with pytest.raises(InvalidInputError):
        normalize_birth_date(invalid_date)


def test_normalize_text_removes_accents_and_extra_spaces() -> None:
    assert normalize_text("  Agente de Crédito   e Câmbio! ") == "agente de credito e cambio!"
