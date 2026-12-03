"""Testes do AwesomeApiClient com AwesomeAPI mockada via respx (CA-002.1 a CA-002.4)."""

import httpx
import pytest
import respx

from src.domain.exceptions import ExchangeAPIUnavailableError, UnsupportedCurrencyError
from src.domain.models import ExchangeQuote
from src.services.awesomeapi import AwesomeApiClient, resolve_currency_code

AWESOME_URL = "https://economia.awesomeapi.com.br/json/last/{pair}"


def _payload(code: str, bid: str = "5.82", ask: str = "5.84") -> dict:
    return {
        f"{code}BRL": {
            "code": code,
            "codein": "BRL",
            "name": f"{code}/BRL",
            "bid": bid,
            "ask": ask,
            "pctChange": "0.20",
            "high": "5.90",
            "low": "5.70",
            "create_date": "2026-11-29 18:00:00",
        }
    }


def test_resolve_currency_aliases() -> None:
    assert resolve_currency_code("euro") == "EUR"
    assert resolve_currency_code("dólar") == "USD"
    assert resolve_currency_code("libra esterlina") == "GBP"
    assert resolve_currency_code("btc") == "BTC"


def test_resolve_currency_rejects_unknown() -> None:
    with pytest.raises(UnsupportedCurrencyError):
        resolve_currency_code("moeda inexistente")


@respx.mock
def test_get_quote_usd_and_eur_alias() -> None:
    respx.get(AWESOME_URL.format(pair="USD-BRL")).mock(
        return_value=httpx.Response(200, json=_payload("USD"))
    )
    respx.get(AWESOME_URL.format(pair="EUR-BRL")).mock(
        return_value=httpx.Response(200, json=_payload("EUR", bid="6.10", ask="6.12"))
    )
    api_client = AwesomeApiClient(client=httpx.Client())

    usd = api_client.get_quote("USD")
    euro = api_client.get_quote("euro")

    assert isinstance(usd, ExchangeQuote)
    assert usd.bid == 5.82
    assert euro.code == "EUR"
    assert euro.ask == 6.12


@respx.mock
def test_get_quote_not_found() -> None:
    respx.get(AWESOME_URL.format(pair="USD-BRL")).mock(return_value=httpx.Response(404))
    api_client = AwesomeApiClient(client=httpx.Client())
    with pytest.raises(UnsupportedCurrencyError):
        api_client.get_quote("USD")


@respx.mock
def test_get_quote_http_503() -> None:
    respx.get(AWESOME_URL.format(pair="USD-BRL")).mock(return_value=httpx.Response(503))
    api_client = AwesomeApiClient(client=httpx.Client())
    with pytest.raises(ExchangeAPIUnavailableError):
        api_client.get_quote("USD")


@respx.mock
def test_get_quote_timeout() -> None:
    respx.get(AWESOME_URL.format(pair="USD-BRL")).mock(side_effect=httpx.TimeoutException("slow"))
    api_client = AwesomeApiClient(client=httpx.Client())
    with pytest.raises(ExchangeAPIUnavailableError):
        api_client.get_quote("dolar")
