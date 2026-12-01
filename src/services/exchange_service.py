"""Cliente HTTP da AwesomeAPI para cotacao de moedas em tempo real."""

from __future__ import annotations

import re

import httpx

from src.config.logging import get_logger
from src.domain.exceptions import ExchangeAPIUnavailableError, UnsupportedCurrencyError
from src.domain.models import ExchangeQuote
from src.domain.normalizers import normalize_text

logger = get_logger(__name__)

AWESOME_API_URL = "https://economia.awesomeapi.com.br/json/last/{pair}"
DEFAULT_TIMEOUT_SECONDS = 8.0

_CURRENCY_ALIASES: tuple[tuple[str, str], ...] = (
    ("dolar americano", "USD"),
    ("dolar", "USD"),
    ("usd", "USD"),
    ("euro", "EUR"),
    ("eur", "EUR"),
    ("libra esterlina", "GBP"),
    ("libra", "GBP"),
    ("gbp", "GBP"),
    ("peso argentino", "ARS"),
    ("peso", "ARS"),
    ("ars", "ARS"),
    ("dolar canadense", "CAD"),
    ("cad", "CAD"),
    ("franco suico", "CHF"),
    ("franco", "CHF"),
    ("chf", "CHF"),
    ("iene", "JPY"),
    ("jpy", "JPY"),
    ("dolar australiano", "AUD"),
    ("aud", "AUD"),
    ("yuan", "CNY"),
    ("cny", "CNY"),
    ("bitcoin", "BTC"),
    ("btc", "BTC"),
    ("ethereum", "ETH"),
    ("eth", "ETH"),
    ("solana", "SOL"),
)

SUPPORTED_CURRENCIES = (
    "USD",
    "EUR",
    "GBP",
    "ARS",
    "CAD",
    "CHF",
    "JPY",
    "AUD",
    "CNY",
    "BTC",
    "ETH",
)


def resolve_currency_code(raw: str) -> str:
    """Converte codigo ISO ou alias em portugues para o codigo da AwesomeAPI."""
    cleaned = normalize_text(raw or "")
    if not cleaned:
        raise UnsupportedCurrencyError("Informe a moeda desejada, por exemplo dolar ou euro.")

    if re.fullmatch(r"[a-z]{3}", cleaned) and cleaned.upper() in SUPPORTED_CURRENCIES:
        return cleaned.upper()

    for alias, code in _CURRENCY_ALIASES:
        if cleaned == alias:
            return code

    raise UnsupportedCurrencyError(
        f"Moeda '{raw}' nao suportada. Exemplos: dolar (USD), euro (EUR), "
        "libra (GBP) e peso argentino (ARS)."
    )


def find_currency_in_text(text: str) -> str | None:
    """Localiza a ultima moeda mencionada em um texto livre."""
    normalized = normalize_text(text)
    found: tuple[int, str] | None = None
    for alias, code in _CURRENCY_ALIASES:
        match = re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", normalized)
        if match and (found is None or match.start() >= found[0]):
            found = (match.start(), code)
    return found[1] if found else None


class ExchangeService:
    """Consulta pares MOEDA-BRL na AwesomeAPI com timeout e erros tipados."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._client = client or httpx.Client(timeout=timeout)
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def get_quote(self, currency: str = "USD") -> ExchangeQuote:
        code = resolve_currency_code(currency)
        url = AWESOME_API_URL.format(pair=f"{code}-BRL")
        try:
            response = self._client.get(url)
        except httpx.TimeoutException as exc:
            logger.error("Timeout ao consultar AwesomeAPI para %s: %s", code, exc)
            raise ExchangeAPIUnavailableError(
                "O servico de cotacao esta temporariamente indisponivel."
            ) from exc
        except httpx.RequestError as exc:
            logger.error("Falha de rede ao consultar AwesomeAPI para %s: %s", code, exc)
            raise ExchangeAPIUnavailableError(
                "O servico de cotacao esta temporariamente indisponivel."
            ) from exc

        if response.status_code == 404:
            logger.warning("AwesomeAPI nao encontrou o par %s-BRL.", code)
            raise UnsupportedCurrencyError(f"Nao ha cotacao disponivel para {code}.")
        if response.status_code >= 400:
            logger.error("AwesomeAPI retornou HTTP %s para %s.", response.status_code, code)
            raise ExchangeAPIUnavailableError(
                "O servico de cotacao esta temporariamente indisponivel."
            )

        try:
            payload = response.json()
            item = payload[f"{code}BRL"]
            return ExchangeQuote(
                code=str(item["code"]),
                codein=str(item.get("codein", "BRL")),
                name=str(item.get("name", code)),
                bid=float(item["bid"]),
                ask=float(item["ask"]),
                pct_change=float(item.get("pctChange", 0)),
                high=float(item.get("high", item["bid"])),
                low=float(item.get("low", item["bid"])),
                updated_at=str(item.get("create_date", "")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            logger.error("Resposta invalida da AwesomeAPI para %s: %s", code, exc)
            raise ExchangeAPIUnavailableError(
                "O servico de cotacao retornou uma resposta invalida."
            ) from exc
