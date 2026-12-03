"""Tools do câmbio. A cotação sai do serviço, não do modelo."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from src.domain.exceptions import ExchangeAPIUnavailableError, UnsupportedCurrencyError
from src.domain.money import format_brl
from src.services.awesomeapi import AwesomeApiClient


def make_exchange_tools(exchange_client: AwesomeApiClient) -> list[Any]:
    """Monta as três tools do câmbio em volta do cliente da AwesomeAPI."""

    @tool
    def get_exchange_rate(currency: str = "USD") -> str:
        """Consulta a cotação atual da moeda contra o real. Sem moeda citada, use USD."""
        try:
            quote = exchange_client.get_quote(currency or "USD")
        except UnsupportedCurrencyError as exc:
            payload: dict[str, Any] = {
                "status": "unsupported_currency",
                "currency": currency,
                "detail": str(exc),
            }
            return json.dumps(payload, ensure_ascii=False)
        except ExchangeAPIUnavailableError as exc:
            payload = {
                "status": "api_unavailable",
                "currency": currency,
                "detail": str(exc),
            }
            return json.dumps(payload, ensure_ascii=False)

        payload = {
            "status": "ok",
            **quote.model_dump(),
            "bid_brl": format_brl(quote.bid),
            "ask_brl": format_brl(quote.ask),
            "high_brl": format_brl(quote.high),
            "low_brl": format_brl(quote.low),
        }
        return json.dumps(payload, ensure_ascii=False)

    @tool
    def transfer_to_credit(reason: str = "cliente pediu limite") -> str:
        """Leva o atendimento para limite de crédito sem anunciar troca de atendente."""
        return json.dumps(
            {"action": "transfer_to_credit", "reason": reason},
            ensure_ascii=False,
        )

    @tool
    def end_conversation(reason: str = "exchange_completed") -> str:
        """Encerra o atendimento quando o cliente se despede ou pede para sair."""
        return json.dumps(
            {"action": "end_conversation", "reason": reason},
            ensure_ascii=False,
        )

    return [get_exchange_rate, transfer_to_credit, end_conversation]
