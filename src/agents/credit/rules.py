"""Regras de limite e de pedido. Não chamam o modelo."""

from __future__ import annotations

import re
from typing import Any

from src.agents.state import ClientProfile
from src.config.logging import get_logger
from src.domain.exceptions import DataRepositoryError
from src.domain.models import ClientRecord
from src.domain.money import AMOUNT_WITH_SCALE, parse_scaled_amount
from src.domain.normalizers import normalize_text
from src.repositories.client_repo import ClientRepository
from src.repositories.limit_request_repo import LimitRequestRepository
from src.repositories.score_limit_repo import ScoreLimitRepository

logger = get_logger(__name__)

_CPF_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b|(?<!\d)\d{11}(?!\d)")
_DATE_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
_AMOUNT_RE = re.compile(rf"(?:r\$\s*|(?<!\d)){AMOUNT_WITH_SCALE}")


def parse_requested_amount(text: str) -> float | None:
    """Extrai o último valor em reais da mensagem, ignorando CPF e data."""
    stripped = _DATE_RE.sub(" ", _CPF_RE.sub(" ", text or ""))
    matches = list(_AMOUNT_RE.finditer(normalize_text(stripped)))
    if not matches:
        return None
    try:
        return round(parse_scaled_amount(matches[-1].group(0)), 2)
    except ValueError:
        return None


def client_profile(client: ClientRecord) -> ClientProfile:
    """Copia o cadastro lido do CSV para o formato guardado no estado."""
    return {
        "cpf": client.cpf,
        "nome": client.nome,
        "data_nascimento": client.data_nascimento,
        "limite_atual": client.limite_atual,
        "score_credito": client.score_credito,
    }


def check_credit_limit(cpf: str, client_repo: ClientRepository) -> dict[str, Any]:
    """Lê o cliente autenticado em clientes.csv. O CPF vem do estado, nunca da mensagem."""
    client = client_repo.find_by_cpf(cpf)
    if client is None:
        raise DataRepositoryError("Cliente autenticado nao encontrado em clientes.csv.")
    return {
        "status": "ok",
        "nome": client.nome,
        "limite_atual": client.limite_atual,
        "score_credito": client.score_credito,
        "client": client,
    }


def request_credit_limit_increase(
    *,
    cpf: str,
    novo_limite_solicitado: float,
    client_repo: ClientRepository,
    score_repo: ScoreLimitRepository,
    request_repo: LimitRequestRepository,
) -> dict[str, Any]:
    """Aplica a regra de aumento e devolve o JSON da tool request_credit_limit_increase."""
    requested = round(float(novo_limite_solicitado), 2)
    client = client_repo.find_by_cpf(cpf)
    if client is None:
        raise DataRepositoryError("Cliente autenticado nao encontrado em clientes.csv.")

    base = {
        "limite_atual": client.limite_atual,
        "novo_limite_solicitado": requested,
        "score_atual": client.score_credito,
        "limite_maximo_permitido": None,
        "data_hora_solicitacao": None,
        "client": client,
    }
    if requested <= 0:
        return {**base, "status": "invalid_value", "detail": "non_positive"}
    if requested <= client.limite_atual:
        return {**base, "status": "invalid_value", "detail": "not_above_current"}

    pending = request_repo.create_pending(
        cpf_cliente=client.cpf,
        limite_atual=client.limite_atual,
        novo_limite_solicitado=requested,
    )
    base["data_hora_solicitacao"] = pending.data_hora_solicitacao
    try:
        max_limit = score_repo.get_max_limit_for_score(client.score_credito)
    except DataRepositoryError:
        logger.error(
            "Faixa de score ausente para o cliente autenticado (score=%s).",
            client.score_credito,
        )
        return {**base, "status": "error", "detail": "score_band_missing"}

    base["limite_maximo_permitido"] = max_limit
    if requested <= max_limit:
        request_repo.update_status(client.cpf, pending.data_hora_solicitacao, "aprovado")
        updated = client_repo.update_limit(client.cpf, requested)
        return {
            **base,
            "status": "aprovado",
            "limite_atual": updated.limite_atual,
            "client": updated,
        }

    request_repo.update_status(client.cpf, pending.data_hora_solicitacao, "rejeitado")
    return {**base, "status": "rejeitado", "detail": "above_score_band"}


def max_for_score(score_repo: ScoreLimitRepository, score: int) -> float | None:
    """Teto da faixa do score. None quando a faixa não existe."""
    try:
        return score_repo.get_max_limit_for_score(score)
    except DataRepositoryError:
        return None


def _table_ceiling(score_repo: ScoreLimitRepository) -> float | None:
    """Maior limite da tabela. None quando a tabela não pode ser lida."""
    try:
        bands = score_repo.list_bands()
    except DataRepositoryError:
        return None
    if not bands:
        return None
    return max(band.limite_maximo for band in bands)


def _higher_band_covers(score_repo: ScoreLimitRepository, score: int, requested: float) -> bool:
    """Uma faixa acima do score atual alcança o valor pedido."""
    try:
        bands = score_repo.list_bands()
    except DataRepositoryError:
        return False
    return any(band.score_min > score and band.limite_maximo >= requested for band in bands)


def decorate_increase(
    raw: dict[str, Any],
    score_repo: ScoreLimitRepository,
    *,
    allow_interview: bool,
) -> tuple[dict[str, Any], ClientProfile]:
    """Acrescenta oferta de entrevista, teto da tabela e o perfil atualizado."""
    client: ClientRecord = raw["client"]
    public = {key: value for key, value in raw.items() if key != "client"}
    ceiling = _table_ceiling(score_repo)
    requested = float(public["novo_limite_solicitado"])
    score = int(public["score_atual"])
    above = False
    offer = False
    if public.get("status") == "rejeitado" and allow_interview:
        above = ceiling is not None and requested > ceiling
        offer = (not above) and _higher_band_covers(score_repo, score, requested)
    public["offer_interview"] = offer
    public["above_table"] = above
    public["table_ceiling"] = ceiling
    return public, client_profile(client)
