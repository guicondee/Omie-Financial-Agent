"""Agente de Cambio: consulta AwesomeAPI, apresenta cotacao e encerra o atendimento."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END
from langgraph.types import Command

from src.agents.common_tools import assistant_message, build_end_command
from src.agents.prompts import BANCO_AGIL_PERSONA_RULES
from src.agents.state import BankAgentState
from src.config.logging import get_logger
from src.domain.exceptions import ExchangeAPIUnavailableError, UnsupportedCurrencyError
from src.domain.models import ExchangeQuote
from src.domain.normalizers import normalize_text
from src.guardrails.models import TurnToolExecution
from src.guardrails.runner import build_llm_retry, execute_with_output_retry, run_input_guardrails
from src.services.exchange_service import ExchangeService, find_currency_in_text

logger = get_logger(__name__)

EXCHANGE_SYSTEM_PROMPT = f"""
{BANCO_AGIL_PERSONA_RULES}

Escopo atual: cotacao de moedas em tempo real.
- Nunca invente valores. A cotacao vem exclusivamente da ferramenta get_exchange_rate.
- Se o cliente pedir limite de credito, chame transfer_to_credit.
- Se o cliente quiser encerrar, chame end_conversation.
- Se nenhuma moeda for citada, consulte USD.
""".strip()

_END_HINTS = (
    "encerrar",
    "pode sair",
    "quero sair",
    "tchau",
    "ate logo",
    "so isso",
    "era so",
    "nao preciso de mais nada",
    "pode finalizar",
)
_CREDIT_HINTS = (
    "limite",
    "credito",
    "aumento",
    "score",
    "cartao",
    "entrevista",
    "meu limite",
    "meu credito",
)


def format_brl(value: float) -> str:
    """Formata um float no padrao monetario brasileiro."""
    formatted = f"{value:,.2f}"
    return "R$ " + formatted.replace(",", "X").replace(".", ",").replace("X", ".")


def format_quote_message(quote: ExchangeQuote, client_name: str = "") -> str:
    """Monta a resposta amigavel de cotacao e encerra o atendimento especifico."""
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


def _last_human_text(state: BankAgentState) -> str:
    for message in reversed(state.get("messages") or []):
        if isinstance(message, HumanMessage):
            content = message.content
            return content if isinstance(content, str) else str(content)
    return ""


def _history_currency(state: BankAgentState) -> str | None:
    for message in reversed(state.get("messages") or []):
        if isinstance(message, HumanMessage):
            content = message.content if isinstance(message.content, str) else str(message.content)
            found = find_currency_in_text(content)
            if found:
                return found
    return None


def _wants_end(text: str) -> bool:
    normalized = normalize_text(text)
    if normalized in {"obrigado", "obrigada", "valeu", "ok"}:
        return True
    return any(hint in normalized for hint in _END_HINTS)


def _wants_credit(text: str) -> bool:
    normalized = normalize_text(text)
    if find_currency_in_text(normalized):
        return False
    return any(hint in normalized for hint in _CREDIT_HINTS)


def build_exchange_node(
    service: ExchangeService | None = None,
    *,
    llm_factory: Callable[[], Any] | None = None,
) -> Callable[[BankAgentState], dict[str, Any] | Command[Any]]:
    """Cria o no de cambio. A decisao usa heuristica deterministica e a cotacao sai da tool."""
    exchange_service = service or ExchangeService()
    del llm_factory  # reservado para refinamento futuro sem mudar a assinatura do grafo

    def _quote_tool(currency: str) -> tuple[dict[str, Any], TurnToolExecution]:
        try:
            quote = exchange_service.get_quote(currency)
        except UnsupportedCurrencyError as exc:
            payload = {"status": "unsupported_currency", "currency": currency, "detail": str(exc)}
            return payload, TurnToolExecution(
                tool_name="get_exchange_rate",
                args={"currency": currency},
                output_data=payload,
                success=False,
            )
        except ExchangeAPIUnavailableError as exc:
            payload = {"status": "api_unavailable", "currency": currency, "detail": str(exc)}
            return payload, TurnToolExecution(
                tool_name="get_exchange_rate",
                args={"currency": currency},
                output_data=payload,
                success=False,
            )

        payload = {"status": "ok", **quote.model_dump()}
        return payload, TurnToolExecution(
            tool_name="get_exchange_rate",
            args={"currency": quote.code},
            output_data=payload,
            success=True,
        )

    def exchange_node(state: BankAgentState) -> dict[str, Any] | Command[Any]:
        if state.get("session_ended"):
            return Command(goto=END)

        user_text = _last_human_text(state)
        guard = run_input_guardrails("exchange", user_text or "cotacao", state)
        if not guard.allowed:
            return {
                "messages": [
                    AIMessage(
                        content=guard.safe_fallback_message
                        or "Não consegui seguir com essa solicitação. Posso consultar uma cotação?"
                    )
                ]
            }

        text = guard.sanitized_text or user_text
        client_name = str((state.get("client_data") or {}).get("nome", ""))

        if text and _wants_end(text) and find_currency_in_text(text) is None:
            farewell = (
                "Foi um prazer atender você no Banco Ágil. "
                "A consulta de cotação está encerrada. Até a próxima!"
            )
            logger.info("Encerramento solicitado no atendimento de cambio.")
            return build_end_command(farewell, reason="exchange_completed")

        if text and _wants_credit(text):
            logger.info("Handoff implicito: exchange -> credit")
            return Command(
                goto="credit",
                update={"active_agent": "credit"},
            )

        currency = find_currency_in_text(text) or _history_currency(state) or "USD"
        payload, tool_execution = _quote_tool(currency)
        logger.info("get_exchange_rate currency=%s status=%s", currency, payload.get("status"))

        if payload["status"] == "ok":
            quote = ExchangeQuote.model_validate(
                {key: value for key, value in payload.items() if key != "status"}
            )
            draft = format_quote_message(quote, client_name)
        elif payload["status"] == "unsupported_currency":
            draft = (
                "Não encontrei cotação para a moeda informada. "
                "Posso consultar, por exemplo, dólar (USD), euro (EUR), libra (GBP) "
                "ou peso argentino (ARS)."
            )
        else:
            draft = (
                "O serviço de cotação em tempo real está temporariamente indisponível. "
                "Podemos tentar de novo em instantes ou, se preferir, seguir com seu limite de crédito."
            )

        final_text, _ = execute_with_output_retry(
            agent_name="exchange",
            initial_response=draft,
            state=state,
            turn_tool_calls=[tool_execution],
            retry_fn=build_llm_retry(),
        )
        return {
            "messages": [assistant_message(final_text, [tool_execution.tool_name])],
            "active_agent": "exchange",
        }

    # Mantem o prompt e o contrato JSON das tools acessiveis para observabilidade e evals.
    exchange_node.system_prompt = EXCHANGE_SYSTEM_PROMPT  # type: ignore[attr-defined]
    exchange_node.tool_schema = {  # type: ignore[attr-defined]
        "get_exchange_rate": "Consulta AwesomeAPI e devolve JSON com status ok, unsupported_currency ou api_unavailable.",
        "transfer_to_credit": "Handoff implicito para o fluxo de credito.",
        "end_conversation": json.dumps({"action": "end_conversation"}),
    }
    return exchange_node
