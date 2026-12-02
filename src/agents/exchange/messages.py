"""Frases fixas e fallback do câmbio, montadas com a cotação já consultada."""

from __future__ import annotations

from collections.abc import Sequence

from src.domain.models import ExchangeQuote
from src.domain.money import format_brl
from src.guardrails.models import TurnToolExecution

EXCHANGE_FAREWELL = (
    "Foi um prazer atender você no Banco Ágil. "
    "A consulta de cotação está encerrada. Até a próxima!"
)
EXCHANGE_UNAVAILABLE = (
    "O serviço de cotação em tempo real está temporariamente indisponível. "
    "Podemos tentar de novo em instantes ou, se preferir, seguir com seu limite de crédito."
)
EXCHANGE_UNSUPPORTED = (
    "Não encontrei cotação para a moeda informada. "
    "Posso consultar, por exemplo, dólar (USD), euro (EUR), libra (GBP) "
    "ou peso argentino (ARS)."
)


def format_quote_message(quote: ExchangeQuote, client_name: str = "") -> str:
    """Monta a resposta de cotacao com os numeros ja retornados pela consulta."""
    first_name = client_name.split()[0] if client_name else ""
    greeting = f"{first_name}, a" if first_name else "A"
    variation = f"{quote.pct_change:+.2f}".replace(".", ",")
    return (
        f"{greeting} cotação atual de {quote.name} é "
        f"{format_brl(quote.bid)} na compra e {format_brl(quote.ask)} na venda, "
        f"com variação de {variation}% no dia. "
        f"Atualização: {quote.updated_at}. "
        "Encerro por aqui a consulta de cotação. Se quiser outra moeda, falar sobre "
        "limite de crédito ou encerrar o atendimento, é só me dizer."
    )


def quote_from_payload(payload: dict, client_name: str) -> str:
    """Monta a frase de cotação, moeda desconhecida ou API fora a partir do JSON."""
    status = str(payload.get("status") or "")
    if status == "ok":
        quote = ExchangeQuote.model_validate(
            {key: payload[key] for key in ExchangeQuote.model_fields if key in payload}
        )
        return format_quote_message(quote, client_name)
    if status == "unsupported_currency":
        return EXCHANGE_UNSUPPORTED
    return EXCHANGE_UNAVAILABLE


def text_from_executions(executions: Sequence[TurnToolExecution], client_name: str) -> str:
    """Usa o último get_exchange_rate do turno quando o modelo não escreveu frase final."""
    for execution in reversed(executions):
        if execution.tool_name == "get_exchange_rate":
            return quote_from_payload(execution.output_data, client_name)
    return EXCHANGE_UNAVAILABLE
