"""Modelos Pydantic de dominio do Banco Agil."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from src.domain.normalizers import normalize_birth_date, normalize_cpf

RequestStatus = Literal["pendente", "aprovado", "rejeitado"]
EmploymentType = Literal["formal", "autônomo", "desempregado"]
YesNo = Literal["sim", "não"]


class ClientRecord(BaseModel):
    """Registro de cliente persistido em data/clientes.csv."""

    cpf: str
    nome: str = Field(min_length=1)
    data_nascimento: str
    limite_atual: float = Field(ge=0.0)
    score_credito: int = Field(ge=0, le=1000)

    @field_validator("cpf", mode="before")
    @classmethod
    def _validate_cpf(cls, value: str) -> str:
        return normalize_cpf(str(value))

    @field_validator("data_nascimento", mode="before")
    @classmethod
    def _validate_dob(cls, value: str) -> str:
        return normalize_birth_date(str(value))

    @field_validator("nome", mode="before")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        return str(value).strip()

    def to_csv_row(self) -> dict[str, str]:
        return {
            "cpf": self.cpf,
            "nome": self.nome,
            "data_nascimento": self.data_nascimento,
            "limite_atual": f"{self.limite_atual:.2f}",
            "score_credito": str(self.score_credito),
        }


class ScoreLimitBand(BaseModel):
    """Faixa de score x limite maximo em data/score_limite.csv."""

    score_min: int = Field(ge=0, le=1000)
    score_max: int = Field(ge=0, le=1000)
    limite_maximo: float = Field(ge=0.0)


class LimitIncreaseRequest(BaseModel):
    """Registro de solicitacao de aumento em data/solicitacoes_aumento_limite.csv."""

    cpf_cliente: str
    data_hora_solicitacao: str
    limite_atual: float = Field(ge=0.0)
    novo_limite_solicitado: float = Field(gt=0.0)
    status_pedido: RequestStatus

    @field_validator("cpf_cliente", mode="before")
    @classmethod
    def _validate_cpf(cls, value: str) -> str:
        return normalize_cpf(str(value))

    def to_csv_row(self) -> dict[str, str]:
        return {
            "cpf_cliente": self.cpf_cliente,
            "data_hora_solicitacao": self.data_hora_solicitacao,
            "limite_atual": f"{self.limite_atual:.2f}",
            "novo_limite_solicitado": f"{self.novo_limite_solicitado:.2f}",
            "status_pedido": self.status_pedido,
        }


class ExchangeQuote(BaseModel):
    """Cotacao de moeda estruturada retornada pela AwesomeAPI."""

    code: str
    codein: str = "BRL"
    name: str
    bid: float
    ask: float
    pct_change: float
    high: float
    low: float
    updated_at: str


class CreditInterviewData(BaseModel):
    """Dados financeiros coletados pelo Agente de Entrevista de Credito."""

    renda_mensal: float = Field(ge=0.0)
    tipo_emprego: EmploymentType
    despesas_fixas: float = Field(ge=0.0)
    num_dependentes: int = Field(ge=0)
    tem_dividas: YesNo
