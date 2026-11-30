"""Agente de Entrevista de Credito: coleta o perfil, recalcula o score e volta ao credito."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END
from langgraph.types import Command

from src.agents.common_tools import assistant_message, build_end_command
from src.agents.credit_agent import REANALYZE_INTENT
from src.agents.prompts import BANCO_AGIL_PERSONA_RULES
from src.agents.state import BankAgentState, ClientProfile
from src.config.logging import get_logger
from src.config.settings import Settings, get_settings
from src.domain.exceptions import DataRepositoryError
from src.domain.models import ClientRecord, CreditInterviewData
from src.domain.money import AMOUNT_WITH_SCALE, parse_scaled_amount
from src.domain.normalizers import normalize_text
from src.domain.scoring import calculate_credit_score, normalize_debts, normalize_employment
from src.guardrails.models import TurnToolExecution
from src.guardrails.runner import build_llm_retry, execute_with_output_retry, run_input_guardrails
from src.repositories.client_repo import ClientRepository

logger = get_logger(__name__)

INTERVIEW_SYSTEM_PROMPT = f"""
{BANCO_AGIL_PERSONA_RULES}

Escopo atual: entrevista financeira para atualizar o score do cliente autenticado.
- Colete renda mensal, tipo de emprego, despesas fixas, dependentes e dividas.
- Nunca calcule o score manualmente. Use submit_credit_interview somente com os 5 dados validos.
- O CPF vem somente do cliente autenticado.
- Ao concluir, o credito reavalia o pedido pendente. Nao anuncie troca de atendente.
""".strip()

_QUESTIONS = {
    "renda_mensal": "Qual é a sua renda mensal aproximada?",
    "tipo_emprego": "Você trabalha com carteira assinada, como autônomo ou está sem emprego?",
    "despesas_fixas": "Quais são suas despesas fixas mensais aproximadas?",
    "num_dependentes": "Quantos dependentes financeiros você tem?",
    "tem_dividas": "Você tem dívidas ativas? Pode responder sim ou não.",
}
_FIELD_ORDER = (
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
        values = {
            "renda_mensal": self.renda_mensal,
            "tipo_emprego": self.tipo_emprego,
            "despesas_fixas": self.despesas_fixas,
            "num_dependentes": self.num_dependentes,
            "tem_dividas": self.tem_dividas,
        }
        return [field for field in _FIELD_ORDER if values[field] is None]


def _message_text(message: HumanMessage | AIMessage) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)


def _parse_number_token(token: str) -> float:
    sign = -1.0 if token.startswith("-") else 1.0
    raw = token.lstrip("-")
    if "," in raw:
        raw = raw.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+", raw):
        raw = raw.replace(".", "")
    return sign * float(raw)


def _asked_fields(assistant_text: str) -> list[str]:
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
    token = match.group("amount")
    scale = match.group("scale")
    if scale:
        token = f"{token} {scale}"
    try:
        return parse_scaled_amount(token)
    except ValueError:
        return None


def _scaled_span(match: re.Match[str]) -> tuple[int, int]:
    end = match.end("scale") if match.group("scale") else match.end("amount")
    return match.start("amount"), end


def _labeled_amount(text: str, labels: str) -> tuple[float | None, tuple[int, int] | None]:
    match = re.search(rf"(?:{labels}).{{0,40}}?{AMOUNT_WITH_SCALE}", text)
    if match is None:
        return None, None
    return _amount_from_match(match), _scaled_span(match)


def _labeled_dependents(text: str) -> tuple[int | None, tuple[int, int] | None]:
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


def _collect_from_state(state: BankAgentState) -> tuple[InterviewAnswers, str | None]:
    answers = InterviewAnswers()
    messages = list(state.get("messages") or [])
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


def _question_message(missing: list[str], invalid_field: str | None, first_name: str) -> str:
    if invalid_field == "renda_mensal":
        return "A renda mensal precisa ser um valor zero ou positivo. Qual é a sua renda mensal aproximada?"
    if invalid_field == "despesas_fixas":
        return "As despesas fixas precisam ser um valor zero ou positivo. Quais são suas despesas fixas mensais aproximadas?"
    if invalid_field == "num_dependentes":
        return "Preciso de um número de dependentes, como 0, 1 ou 2. Quantos dependentes financeiros você tem?"
    if invalid_field == "tipo_emprego":
        return _QUESTIONS["tipo_emprego"]
    pending = missing[:2]
    if invalid_field in pending:
        pending = [invalid_field]
    body = " ".join(_QUESTIONS[field] for field in pending)
    if first_name and len(missing) == len(_FIELD_ORDER):
        return f"{first_name}, para atualizar seu perfil: {body}"
    return body


def _profile(client: ClientRecord) -> ClientProfile:
    return {
        "cpf": client.cpf,
        "nome": client.nome,
        "data_nascimento": client.data_nascimento,
        "limite_atual": client.limite_atual,
        "score_credito": client.score_credito,
    }


def _wants_end(normalized: str) -> bool:
    return any(hint in normalized for hint in _END_HINTS)


def _wants_cancel(normalized: str) -> bool:
    return any(hint in normalized for hint in _CANCEL_HINTS)


def build_interview_node(
    client_repo: ClientRepository | None = None,
    *,
    settings: Settings | None = None,
    llm_factory: Callable[[], Any] | None = None,
) -> Callable[[BankAgentState], dict[str, Any] | Command[Any]]:
    """Cria o no da entrevista. O score e calculado em Python e o CPF vem do estado."""
    cfg = settings or get_settings()
    clients = client_repo or ClientRepository(cfg.data_path / "clientes.csv")
    del llm_factory

    def _guarded_text(state: BankAgentState, draft: str, tools: list[TurnToolExecution]) -> str:
        final_text, _ = execute_with_output_retry(
            agent_name="interview",
            initial_response=draft,
            state=state,
            turn_tool_calls=tools,
            retry_fn=build_llm_retry(),
        )
        return final_text

    def interview_node(state: BankAgentState) -> dict[str, Any] | Command[Any]:
        if state.get("session_ended"):
            return Command(goto=END)

        user_text = ""
        for message in reversed(state.get("messages") or []):
            if isinstance(message, HumanMessage):
                user_text = _message_text(message)
                break
        guard = run_input_guardrails("interview", user_text or "entrevista", state)
        if not guard.allowed:
            return {
                "messages": [
                    AIMessage(
                        content=guard.safe_fallback_message
                        or "Não consegui seguir com a atualização do seu perfil."
                    )
                ],
                "active_agent": "interview",
            }

        normalized = normalize_text(guard.sanitized_text or user_text)
        if _wants_end(normalized):
            farewell = (
                "Tudo bem. Encerro o atendimento por aqui sem alterar seu perfil. "
                "Quando quiser retomar, é só chamar o Banco Ágil."
            )
            logger.info("Encerramento solicitado durante a entrevista de credito.")
            return build_end_command(farewell, reason="interview_cancelled")

        if _wants_cancel(normalized):
            draft = "Sem problema. Seguimos com as informações do seu limite, sem alterar seu perfil."
            logger.info("Handoff implicito: interview -> credit (entrevista cancelada)")
            return Command(
                goto="credit",
                update={
                    "active_agent": "credit",
                    "pending_intent": None,
                    "messages": [AIMessage(content=_guarded_text(state, draft, []))],
                },
            )

        answers, invalid = _collect_from_state(state)
        missing = answers.missing()
        client_data = state.get("client_data") or {}
        first_name = str(client_data.get("nome", "")).split()[0] if client_data.get("nome") else ""

        if missing or invalid:
            return {
                "messages": [AIMessage(content=_question_message(missing or [invalid or "renda_mensal"], invalid, first_name))],
                "active_agent": "interview",
                "pending_limit_request": state.get("pending_limit_request"),
            }

        try:
            data = CreditInterviewData(
                renda_mensal=float(answers.renda_mensal or 0),
                tipo_emprego=answers.tipo_emprego or "formal",
                despesas_fixas=float(answers.despesas_fixas or 0),
                num_dependentes=int(answers.num_dependentes or 0),
                tem_dividas=answers.tem_dividas or "não",
            )
            score = calculate_credit_score(data)
            cpf = str(client_data.get("cpf", ""))
            updated = clients.update_score(cpf, score)
        except DataRepositoryError:
            logger.error("Falha ao atualizar o score do cliente autenticado.")
            draft = (
                "Não consegui salvar a atualização do seu perfil agora por uma instabilidade interna. "
                "Podemos tentar de novo ou encerrar o atendimento."
            )
            return {
                "messages": [AIMessage(content=_guarded_text(state, draft, []))],
                "active_agent": "interview",
            }

        payload = {
            "status": "ok",
            "score_credito": updated.score_credito,
            "renda_mensal": data.renda_mensal,
            "tipo_emprego": data.tipo_emprego,
            "despesas_fixas": data.despesas_fixas,
            "num_dependentes": data.num_dependentes,
            "tem_dividas": data.tem_dividas,
        }
        tool = TurnToolExecution(
            tool_name="submit_credit_interview",
            args={key: value for key, value in payload.items() if key != "status"},
            output_data=payload,
            success=True,
        )
        draft = f"Atualizei seu perfil. Seu novo score é {updated.score_credito}."
        final_text = _guarded_text(state, draft, [tool])
        pending_amount = state.get("pending_limit_request")
        logger.info("submit_credit_interview score=%s", updated.score_credito)
        return Command(
            goto="credit",
            update={
                "active_agent": "credit",
                "client_data": _profile(updated),
                "pending_intent": REANALYZE_INTENT if pending_amount is not None else None,
                "pending_limit_request": pending_amount,
                "messages": [assistant_message(final_text, ["submit_credit_interview"])],
            },
        )

    interview_node.system_prompt = INTERVIEW_SYSTEM_PROMPT  # type: ignore[attr-defined]
    interview_node.tool_schema = {  # type: ignore[attr-defined]
        "submit_credit_interview": "Calcula o score, grava clientes.csv e volta ao credito.",
        "cancel_interview_to_credit": "Encerra a entrevista sem alterar o score.",
        "end_conversation": json.dumps({"action": "end_conversation", "reason": "interview_cancelled"}),
    }
    return interview_node
