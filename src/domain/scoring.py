"""Calculo deterministico do score de credito da entrevista (0 a 1000)."""

from __future__ import annotations

from src.domain.models import CreditInterviewData, EmploymentType, YesNo
from src.domain.normalizers import normalize_text

PESO_RENDA = 30
PESO_EMPREGO = {"formal": 300, "autônomo": 200, "desempregado": 0}
PESO_DEPENDENTES = {0: 100, 1: 80, 2: 60, "3+": 30}
PESO_DIVIDAS = {"sim": -100, "não": 100}

_EMPLOYMENT_FORMAL = ("clt", "carteira assinada", "empregado", "empregada", "formal")
_EMPLOYMENT_AUTONOMO = ("autonomo", "mei", "freelancer", "conta propria")
_DEBT_POSITIVE = ("sim", "s", "tenho", "possuo")


def dependent_bucket(num_dependentes: int) -> int | str:
    """Agrupa dependentes em 0, 1, 2 ou 3+."""
    if num_dependentes <= 0:
        return 0
    if num_dependentes == 1:
        return 1
    if num_dependentes == 2:
        return 2
    return "3+"


def normalize_employment(raw: str) -> EmploymentType | None:
    """Converte sinonimos de tipo de emprego para o valor canonico."""
    text = normalize_text(raw)
    if "desempregad" in text or "sem emprego" in text:
        return "desempregado"
    if any(token in text for token in _EMPLOYMENT_AUTONOMO):
        return "autônomo"
    if any(token in text for token in _EMPLOYMENT_FORMAL):
        return "formal"
    return None


def normalize_debts(raw: str) -> YesNo | None:
    """Converte sinonimos de dividas para sim ou nao."""
    text = normalize_text(raw).strip()
    if (
        text in {"n", "nao", "nenhuma", "nenhum"}
        or "sem divida" in text
        or "nao tenho" in text
        or "nao possuo" in text
        or text.startswith("nao")
    ):
        return "não"
    if text in {"s", "sim"} or any(token in text for token in _DEBT_POSITIVE):
        return "sim"
    return None


def calculate_credit_score(data: CreditInterviewData) -> int:
    """Aplica a formula oficial e limita o resultado ao intervalo 0..1000."""
    bucket = dependent_bucket(data.num_dependentes)
    raw_score = (
        (data.renda_mensal / (data.despesas_fixas + 1.0)) * PESO_RENDA
        + PESO_EMPREGO[data.tipo_emprego]
        + PESO_DEPENDENTES[bucket]
        + PESO_DIVIDAS[data.tem_dividas]
    )
    return max(0, min(1000, int(round(raw_score))))
