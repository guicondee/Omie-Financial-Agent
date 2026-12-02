"""Tools do crédito. O CPF sai do estado autenticado, nunca do modelo."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from src.agents.credit.rules import (
    check_credit_limit as read_limit,
)
from src.agents.credit.rules import (
    decorate_increase,
    max_for_score,
)
from src.agents.credit.rules import (
    request_credit_limit_increase as apply_increase,
)
from src.config.logging import get_logger
from src.domain.exceptions import DataRepositoryError
from src.repositories.client_repo import ClientRepository
from src.repositories.limit_request_repo import LimitRequestRepository
from src.repositories.score_limit_repo import ScoreLimitRepository

logger = get_logger(__name__)


def make_credit_tools(
    cpf: str,
    *,
    clients: ClientRepository,
    scores: ScoreLimitRepository,
    requests: LimitRequestRepository,
) -> list[Any]:
    """Monta as cinco tools do turno. O CPF autenticado fica fechado nelas."""

    @tool
    def check_credit_limit() -> str:
        """Lê limite, score e teto do cliente autenticado. Não recebe CPF."""
        if not cpf:
            return json.dumps({"status": "error", "detail": "unauthenticated"}, ensure_ascii=False)
        try:
            payload = read_limit(cpf, clients)
        except DataRepositoryError:
            logger.error("Falha ao consultar limite do cliente autenticado.")
            return json.dumps({"status": "error", "detail": "repository"}, ensure_ascii=False)
        public = {key: value for key, value in payload.items() if key != "client"}
        public["limite_maximo_permitido"] = max_for_score(scores, int(public["score_credito"]))
        return json.dumps(public, ensure_ascii=False)

    @tool
    def request_credit_limit_increase(novo_limite_solicitado: float) -> str:
        """Registra e avalia o aumento. O CPF sai do cliente autenticado, não do argumento."""
        if not cpf:
            return json.dumps({"status": "error", "detail": "unauthenticated"}, ensure_ascii=False)
        try:
            amount = float(novo_limite_solicitado)
        except (TypeError, ValueError):
            return json.dumps(
                {"status": "invalid_value", "detail": "non_numeric"},
                ensure_ascii=False,
            )
        try:
            raw = apply_increase(
                cpf=cpf,
                novo_limite_solicitado=amount,
                client_repo=clients,
                score_repo=scores,
                request_repo=requests,
            )
        except DataRepositoryError:
            logger.error("Falha ao registrar solicitacao de aumento de limite.")
            return json.dumps({"status": "error", "detail": "repository"}, ensure_ascii=False)
        public, _profile_data = decorate_increase(raw, scores, allow_interview=True)
        return json.dumps(public, ensure_ascii=False)

    @tool
    def transfer_to_interview() -> str:
        """Leva o cliente às perguntas de perfil depois da rejeição, sem anunciar troca."""
        return json.dumps({"action": "transfer_to_interview"}, ensure_ascii=False)

    @tool
    def transfer_to_exchange(reason: str = "cliente pediu cotacao") -> str:
        """Leva o atendimento para cotação de moedas sem anunciar troca de atendente."""
        return json.dumps(
            {"action": "transfer_to_exchange", "reason": reason},
            ensure_ascii=False,
        )

    @tool
    def end_conversation(reason: str = "credit_completed") -> str:
        """Encerra o atendimento quando o cliente se despede ou pede para sair."""
        return json.dumps(
            {"action": "end_conversation", "reason": reason},
            ensure_ascii=False,
        )

    return [
        check_credit_limit,
        request_credit_limit_increase,
        transfer_to_interview,
        transfer_to_exchange,
        end_conversation,
    ]
