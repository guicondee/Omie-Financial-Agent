"""Excecoes tipadas de dominio e infraestrutura do Banco Agil."""


class BancoAgilError(Exception):
    """Excecao base do sistema Banco Agil."""


class DataRepositoryError(BancoAgilError):
    """Falha de leitura ou escrita na camada de persistencia CSV."""


class ClientNotFoundError(BancoAgilError):
    """Cliente nao encontrado na base cadastral."""


class InvalidInputError(BancoAgilError):
    """Entrada fornecida pelo usuario esta em formato ou faixa invalida."""


class UnsupportedCurrencyError(BancoAgilError):
    """Moeda solicitada nao suportada ou nao encontrada na API de cambio."""


class ExchangeAPIUnavailableError(BancoAgilError):
    """Indisponibilidade temporaria ou erro de comunicacao com a API de cambio."""


class LLMConfigurationError(BancoAgilError):
    """Configuracao ausente ou invalida para o provedor de LLM selecionado."""
