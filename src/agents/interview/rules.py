"""Regras da entrevista. A fórmula do score fica em scoring.py."""

from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage

from src.agents.state import ClientProfile
from src.config.logging import get_logger
from src.domain.exceptions import DataRepositoryError
from src.domain.models import ClientRecord, CreditInterviewData
from src.domain.money import AMOUNT_WITH_SCALE, parse_scaled_amount
from src.domain.normalizers import normalize_text
from src.domain.scoring import calculate_credit_score, normalize_debts, normalize_employment
from src.repositories.client_repo import ClientRepository

logger = get_logger(__name__)

FIELD_ORDER = (
    "renda_mensal",
    "tipo_emprego",
    "despesas_fixas",
    "num_dependentes",
    "tem_dividas",
)
_END_HINTS = ("encerrar", "pode sair", "quero sair", "tchau", "desisto", "pode encerrar")
_CANCEL_HINTS = ("cancela", "deixa pra la", "voltar ao limite", "nao quero responder")
_MONEY_RE = re.compile(AMOUNT_WITH_SCALE)
_WORD_NUMBERS = {
    "nenhum": 0,
    "zero": 0,
    "um": 1,
    "uma": 1,
    "dois": 2,
    "duas": 2,
    "tres": 3,
    "quatro": 4,
    "cinco": 5,
}


@dataclass
class InterviewAnswers:
    """Respostas parciais reconstruidas a partir da conversa."""

    renda_mensal: float | None = None
    tipo_emprego: str | None = None
    despesas_fixas: float | None = None
    num_dependentes: int | None = None
    tem_dividas: str | None = None

    def missing(self) -> list[str]:
        """Campos ainda vazios, na ordem da entrevista."""
        values = {
            "renda_mensal": self.renda_mensal,
            "tipo_emprego": self.tipo_emprego,
            "despesas_fixas": self.despesas_fixas,
            "num_dependentes": self.num_dependentes,
            "tem_dividas": self.tem_dividas,
        }
        return [field for field in FIELD_ORDER if values[field] is None]


def wants_to_end(normalized: str) -> bool:
    """A fala pede para encerrar. Usada pelo modelo offline, não pelo nó de produção."""
    return any(hint in normalized for hint in _END_HINTS)


def wants_to_cancel(normalized: str) -> bool:
    """A fala desiste da entrevista e quer voltar ao limite. Usada pelo modelo offline."""
    return any(hint in normalized for hint in _CANCEL_HINTS)


def _message_text(message: HumanMessage | AIMessage) -> str:
    """Texto da mensagem, mesmo quando o content não vem em string."""
    content = message.content
    return content if isinstance(content, str) else str(content)


def _parse_number_token(token: str) -> float:
    """Converte um número falado, com sinal, vírgula ou milhar separado por ponto."""
    sign = -1.0 if token.startswith("-") else 1.0
    raw = token.lstrip("-")
    if "," in raw:
        raw = raw.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+", raw):
        raw = raw.replace(".", "")
    return sign * float(raw)


def _asked_fields(assistant_text: str) -> list[str]:
    """Descobre quais perguntas a última fala do atendente fez, para ler a resposta curta."""
    normalized = normalize_text(assistant_text)
    asked: list[str] = []
    if "renda mensal" in normalized:
        asked.append("renda_mensal")
    if "carteira assinada" in normalized or "tipo de emprego" in normalized:
        asked.append("tipo_emprego")
    if "despesas fixas" in normalized:
        asked.append("despesas_fixas")
    if "dependentes financeiros" in normalized:
        asked.append("num_dependentes")
    if "dividas ativas" in normalized:
        asked.append("tem_dividas")
    return asked


def _amount_from_match(match: re.Match[str]) -> float | None:
    """Valor do trecho casado, já com a escala de mil quando houver."""
    token = match.group("amount")
    scale = match.group("scale")
    if scale:
        token = f"{token} {scale}"
    try:
        return parse_scaled_amount(token)
    except ValueError:
        return None


def _scaled_span(match: re.Match[str]) -> tuple[int, int]:
    """Posição do valor no texto, incluindo a palavra mil."""
    end = match.end("scale") if match.group("scale") else match.end("amount")
    return match.start("amount"), end


def _labeled_amount(text: str, labels: str) -> tuple[float | None, tuple[int, int] | None]:
    """Procura um valor depois de um rótulo, como renda ou despesa."""
    match = re.search(rf"(?:{labels}).{{0,40}}?{AMOUNT_WITH_SCALE}", text)
    if match is None:
        return None, None
    return _amount_from_match(match), _scaled_span(match)


def _labeled_dependents(text: str) -> tuple[int | None, tuple[int, int] | None]:
    """Lê o número de dependentes por palavra ou dígito, sem multiplicar por mil."""
    pattern = (
        r"(nenhum|zero|um|uma|dois|duas|tres|quatro|cinco|-?\d+)\s*(?:dependente|filho)"
        r"|(?:dependente|filho)s?.{0,15}?(nenhum|zero|um|uma|dois|duas|tres|quatro|cinco|-?\d+)"
    )
    match = re.search(pattern, text)
    if match is None:
        return None, None
    group = 1 if match.group(1) is not None else 2
    token = match.group(group)
    value = _WORD_NUMBERS[token] if token in _WORD_NUMBERS else int(_parse_number_token(token))
    return value, match.span(group)


def absorb_interview_answer(answers: InterviewAnswers, text: str, asked: list[str]) -> str | None:
    """Incorpora uma resposta. Devolve o campo invalido, quando houver."""
    normalized = normalize_text(text)
    invalid: str | None = None

    income, income_span = _labeled_amount(normalized, "renda|salario|ganho|recebo")
    expenses, expense_span = _labeled_amount(normalized, "despesa|gasto")
    dependents, dependent_span = _labeled_dependents(normalized)
    employment = normalize_employment(normalized)
    mentions_debt = "divida" in normalized
    short_yes_no = re.sub(r"[^a-z\s]", "", normalized).strip() in {
        "sim",
        "nao",
        "n",
        "s",
        "tenho",
        "nenhuma",
        "nenhum",
    }
    debts = normalize_debts(normalized) if mentions_debt or ("tem_dividas" in asked and short_yes_no) else None

    if income is not None:
        if income < 0:
            invalid = "renda_mensal"
        else:
            answers.renda_mensal = income
    if expenses is not None:
        if expenses < 0:
            invalid = "despesas_fixas"
        else:
            answers.despesas_fixas = expenses
    if dependents is not None:
        if dependents < 0:
            invalid = "num_dependentes"
        else:
            answers.num_dependentes = dependents
    if employment is not None:
        answers.tipo_emprego = employment
    if debts is not None:
        answers.tem_dividas = debts

    consumed = [span for span in (income_span, expense_span, dependent_span) if span is not None]
    unlabeled = [
        match
        for match in _MONEY_RE.finditer(normalized)
        if not any(match.start() < end and match.end() > start for start, end in consumed)
    ]
    numeric_fields = [
        field
        for field in asked
        if field in {"renda_mensal", "despesas_fixas", "num_dependentes"} and getattr(answers, field) is None
    ]
    cursor = 0
    for field in numeric_fields:
        while cursor < len(unlabeled):
            match = unlabeled[cursor]
            cursor += 1
            has_scale = match.group("scale") is not None
            if field == "num_dependentes" and has_scale:
                continue
            if field == "num_dependentes":
                number = _parse_number_token(match.group("amount"))
            else:
                token = match.group("amount")
                if has_scale:
                    token = f"{token} {match.group('scale')}"
                number = parse_scaled_amount(token)
            if number < 0:
                invalid = field
                break
            if field == "num_dependentes":
                answers.num_dependentes = int(number)
            else:
                setattr(answers, field, float(number))
            break

    if (
        "tipo_emprego" in asked
        and answers.tipo_emprego is None
        and employment is None
        and not unlabeled
        and normalized.strip()
        and "tem_dividas" not in asked
    ):
        invalid = invalid or "tipo_emprego"
    return invalid


def collect_from_messages(messages: list) -> tuple[InterviewAnswers, str | None]:
    """Lê as respostas já ditas. O modelo de produção não usa isto para escolher a pergunta."""
    answers = InterviewAnswers()
    start = 0
    for index, message in enumerate(messages):
        if isinstance(message, AIMessage) and "perguntas rapidas" in normalize_text(_message_text(message)):
            start = index + 1
    asked: list[str] = []
    invalid: str | None = None
    for message in messages[start:]:
        if isinstance(message, AIMessage):
            asked = _asked_fields(_message_text(message))
            continue
        if isinstance(message, HumanMessage):
            invalid = absorb_interview_answer(answers, _message_text(message), asked)
    return answers, invalid


def client_profile(client: ClientRecord) -> ClientProfile:
    """Copia o cadastro lido do CSV para o formato guardado no estado."""
    return {
        "cpf": client.cpf,
        "nome": client.nome,
        "data_nascimento": client.data_nascimento,
        "limite_atual": client.limite_atual,
        "score_credito": client.score_credito,
    }


def submit_credit_interview(
    *,
    cpf: str,
    renda_mensal: float,
    tipo_emprego: str,
    despesas_fixas: float,
    num_dependentes: int,
    tem_dividas: str,
    client_repo: ClientRepository,
) -> dict:
    """Normaliza os cinco campos, calcula o score e grava em clientes.csv."""
    if renda_mensal < 0 or despesas_fixas < 0 or num_dependentes < 0:
        return {"status": "invalid_value", "detail": "negative"}

    employment = normalize_employment(tipo_emprego)
    debts = normalize_debts(tem_dividas)
    if employment is None:
        return {"status": "invalid_value", "detail": "employment"}
    if debts is None:
        return {"status": "invalid_value", "detail": "debts"}

    data = CreditInterviewData(
        renda_mensal=float(renda_mensal),
        tipo_emprego=employment,
        despesas_fixas=float(despesas_fixas),
        num_dependentes=int(num_dependentes),
        tem_dividas=debts,
    )
    score = calculate_credit_score(data)
    try:
        updated = client_repo.update_score(cpf, score)
    except DataRepositoryError:
        logger.error("Falha ao atualizar o score do cliente autenticado.")
        return {"status": "error", "detail": "repository"}

    return {
        "status": "ok",
        "score_credito": updated.score_credito,
        "renda_mensal": data.renda_mensal,
        "tipo_emprego": data.tipo_emprego,
        "despesas_fixas": data.despesas_fixas,
        "num_dependentes": data.num_dependentes,
        "tem_dividas": data.tem_dividas,
        "client": updated,
    }
