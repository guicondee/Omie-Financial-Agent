"""Regras da entrevista. A fórmula do score fica em scoring.py."""

from __future__ import annotations

from src.agents.state import ClientProfile
from src.config.logging import get_logger
from src.domain.exceptions import DataRepositoryError
from src.domain.models import ClientRecord, CreditInterviewData
from src.domain.scoring import calculate_credit_score, normalize_debts, normalize_employment
from src.repositories.client_repo import ClientRepository

logger = get_logger(__name__)


def client_profile(client: ClientRecord) -> ClientProfile:
    """Copia o cadastro lido do CSV para o formato guardado no estado."""
    return {
        "cpf": client.cpf,
        "nome": client.nome,
        "data_nascimento": client.data_nascimento,
        "limite_atual": client.limite_atual,
        "score_credito": client.score_credito,
    }


def submit_credit_interview(
    *,
    cpf: str,
    renda_mensal: float,
    tipo_emprego: str,
    despesas_fixas: float,
    num_dependentes: int,
    tem_dividas: str,
    client_repo: ClientRepository,
) -> dict:
    """Normaliza os cinco campos, calcula o score e grava em clientes.csv."""
    if renda_mensal < 0 or despesas_fixas < 0 or num_dependentes < 0:
        return {"status": "invalid_value", "detail": "negative"}

    employment = normalize_employment(tipo_emprego)
    debts = normalize_debts(tem_dividas)
    if employment is None:
        return {"status": "invalid_value", "detail": "employment"}
    if debts is None:
        return {"status": "invalid_value", "detail": "debts"}

    data = CreditInterviewData(
        renda_mensal=float(renda_mensal),
        tipo_emprego=employment,
        despesas_fixas=float(despesas_fixas),
        num_dependentes=int(num_dependentes),
        tem_dividas=debts,
    )
    score = calculate_credit_score(data)
    try:
        updated = client_repo.update_score(cpf, score)
    except DataRepositoryError:
        logger.error("Falha ao atualizar o score do cliente autenticado.")
        return {"status": "error", "detail": "repository"}

    return {
        "status": "ok",
        "score_credito": updated.score_credito,
        "renda_mensal": data.renda_mensal,
        "tipo_emprego": data.tipo_emprego,
        "despesas_fixas": data.despesas_fixas,
        "num_dependentes": data.num_dependentes,
        "tem_dividas": data.tem_dividas,
        "client": updated,
    }
