"""Leitura de valores em reais, inclusive escalas faladas como mil e k."""

from __future__ import annotations

import re

from src.domain.normalizers import normalize_text

SCALE_WORD = r"milhoes|milhao|milhares|milhar|mil|k"
AMOUNT_CORE = r"(?:-?\d{1,3}(?:\.\d{3})+(?:,\d{2})?|-?\d+[.,]\d+|-?\d+)"
AMOUNT_WITH_SCALE = rf"(?P<amount>{AMOUNT_CORE})(?:\s*(?P<scale>{SCALE_WORD}))?(?![a-z0-9])"

_TOKEN_RE = re.compile(rf"^(?:r\$\s*)?{AMOUNT_WITH_SCALE}$")
_THOUSANDS_RE = re.compile(r"\d{1,3}(\.\d{3})+")
_MULTIPLIER = {
    "mil": 1_000.0,
    "milhar": 1_000.0,
    "milhares": 1_000.0,
    "milhao": 1_000_000.0,
    "milhoes": 1_000_000.0,
    "k": 1_000.0,
}


def parse_scaled_amount(token: str) -> float:
    """Converte um trecho numerico com escala opcional (mil, milhao, k) em float."""
    match = _TOKEN_RE.fullmatch(normalize_text(token))
    if match is None:
        raise ValueError(f"valor invalido: {token}")
    value = _parse_number(match.group("amount"))
    scale = match.group("scale")
    if scale:
        value *= _MULTIPLIER[scale]
    return value


def format_brl(value: float) -> str:
    """Formata um float no padrao monetario brasileiro."""
    formatted = f"{value:,.2f}"
    return "R$ " + formatted.replace(",", "X").replace(".", ",").replace("X", ".")


def _parse_number(raw: str) -> float:
    sign = -1.0 if raw.startswith("-") else 1.0
    body = raw.lstrip("-")
    if "," in body:
        body = body.replace(".", "").replace(",", ".")
    elif _THOUSANDS_RE.fullmatch(body):
        body = body.replace(".", "")
    return sign * float(body)
