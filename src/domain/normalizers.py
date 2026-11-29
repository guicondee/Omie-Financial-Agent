"""Normalizadores deterministicos de CPF, datas e texto."""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime

from src.domain.exceptions import InvalidInputError

_DATE_FORMATS = ("%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d")
_CPF_STRIP_RE = re.compile(r"[\s.\-]")


def normalize_cpf(raw: str) -> str:
    """Remove pontuacao e valida que o CPF possui exatamente 11 digitos."""
    if not isinstance(raw, str) or not raw.strip():
        raise InvalidInputError("CPF vazio ou invalido. Informe os 11 digitos do CPF.")

    cleaned = _CPF_STRIP_RE.sub("", raw.strip())
    if len(cleaned) != 11 or not cleaned.isdigit():
        raise InvalidInputError(
            "Formato de CPF invalido. Informe 11 digitos numericos (ex.: 123.456.789-01)."
        )
    return cleaned


def normalize_birth_date(raw: str) -> str:
    """Aceita DD/MM/AAAA, DD-MM-AAAA ou YYYY-MM-DD e retorna ISO YYYY-MM-DD."""
    if not isinstance(raw, str) or not raw.strip():
        raise InvalidInputError(
            "Data de nascimento vazia. Informe no formato DD/MM/AAAA (ex.: 15/03/1990)."
        )

    candidate = raw.strip()
    parsed: date | None = None
    for fmt in _DATE_FORMATS:
        try:
            parsed = datetime.strptime(candidate, fmt).date()
            break
        except ValueError:
            continue

    if parsed is None:
        raise InvalidInputError(
            "Data de nascimento invalida. Informe no formato DD/MM/AAAA (ex.: 15/03/1990)."
        )

    today = date.today()
    if parsed > today or parsed.year < 1900:
        raise InvalidInputError(
            "Data de nascimento fora do intervalo valido. Verifique o ano informado."
        )

    return parsed.isoformat()


def normalize_text(raw: str) -> str:
    """Remove acentos, converte para minusculas e normaliza espacos."""
    decomposed = unicodedata.normalize("NFKD", raw)
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", without_accents).strip().lower()
