"""Tools da entrevista. O CPF sai do estado autenticado, nunca do modelo."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from src.agents.interview.rules import submit_credit_interview as apply_interview
from src.repositories.client_repo import ClientRepository


def make_interview_tools(cpf: str, clients: ClientRepository) -> list[Any]:
    """Monta as três tools do turno. O CPF autenticado fica fechado na de score."""

    @tool
    def submit_credit_interview(
        renda_mensal: float,
        tipo_emprego: str,
        despesas_fixas: float,
        num_dependentes: int,
        tem_dividas: str,
    ) -> str:
        """Calcula o score com os cinco dados e grava o perfil. Não recebe CPF."""
        if not cpf:
            return json.dumps({"status": "error", "detail": "unauthenticated"}, ensure_ascii=False)
        raw = apply_interview(
            cpf=cpf,
            renda_mensal=float(renda_mensal),
            tipo_emprego=tipo_emprego,
            despesas_fixas=float(despesas_fixas),
            num_dependentes=int(num_dependentes),
            tem_dividas=tem_dividas,
            client_repo=clients,
        )
        public = {key: value for key, value in raw.items() if key != "client"}
        return json.dumps(public, ensure_ascii=False)

    @tool
    def return_to_credit() -> str:
        """Volta ao limite sem alterar o perfil e sem anunciar troca de atendente."""
        return json.dumps({"action": "return_to_credit"}, ensure_ascii=False)

    @tool
    def end_conversation(reason: str = "interview_cancelled") -> str:
        """Encerra o atendimento quando o cliente desiste ou pede para sair."""
        return json.dumps(
            {"action": "end_conversation", "reason": reason},
            ensure_ascii=False,
        )

    return [submit_credit_interview, return_to_credit, end_conversation]
