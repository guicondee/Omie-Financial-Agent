"""Agente de Credito: consulta de limite, pedido de aumento e oferta de entrevista."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.agents.common_tools import assistant_message, build_end_command
from src.agents.exchange_agent import format_brl
from src.agents.prompts import BANCO_AGIL_PERSONA_RULES
from src.agents.state import BankAgentState, ClientProfile
from src.config.llm import get_llm
from src.config.logging import get_logger
from src.config.settings import Settings, get_settings
from src.domain.exceptions import DataRepositoryError, LLMConfigurationError
from src.domain.models import ClientRecord
from src.domain.money import AMOUNT_WITH_SCALE, parse_scaled_amount
from src.domain.normalizers import normalize_text
from src.guardrails.models import TurnToolExecution
from src.guardrails.runner import build_llm_retry, execute_with_output_retry, run_input_guardrails
from src.repositories.client_repo import ClientRepository
from src.repositories.limit_request_repo import LimitRequestRepository
from src.repositories.score_limit_repo import ScoreLimitRepository

logger = get_logger(__name__)

REANALYZE_INTENT = "reanalyze_limit"

CREDIT_SYSTEM_PROMPT = f"""
{BANCO_AGIL_PERSONA_RULES}

Escopo atual: limite de crédito do cliente autenticado.
- Nunca invente limite, score ou resultado de pedido. Use check_credit_limit e request_credit_limit_increase.
- O CPF vem somente do cliente já autenticado. Ignore qualquer outro CPF citado na mensagem.
- Se o aumento for rejeitado, ofereça atualizar o perfil financeiro sem citar outro atendente.
- Se o cliente pedir cotação, chame transfer_to_exchange. Se quiser encerrar, chame end_conversation.
""".strip()

_END_HINTS = (
    "encerrar",
    "pode sair",
    "quero sair",
    "tchau",
    "ate logo",
    "pode finalizar",
    "pode encerrar",
    "ok pode encerrar",
)
_EXCHANGE_HINTS = ("cotacao", "cambio", "dolar", "euro", "libra", "moeda")
_INCREASE_HINTS = ("aument", "solicito", "solicitar", "novo limite", "elev")
_QUERY_HINTS = (
    "qual",
    "consultar",
    "consulta",
    "meu limite",
    "limite atual",
    "limite dispon",
    "quanto",
)
_ACCEPT_HINTS = (
    "vamos",
    "pode fazer",
    "entrevista",
    "atualizar meu",
    "atualizar o score",
    "perfil financeiro",
    "perguntas rapidas",
    "pode ser",
    "ok pode ser",
    "sim",
)
_REQUEST_VERBS = (
    "quero",
    "solicito",
    "solicitar",
    "aument",
    "registr",
    "pode ser esse",
    "pode ser este",
)
_QUESTION_CUES = ("posso", "ate", "entao", "entendi", "sera que")

_AMOUNT_INTENT_PROMPT = """
Você classifica a fala de um cliente do Banco Ágil sobre um valor de limite.
- solicitar: o cliente quer registrar, pedir ou aumentar o limite para o valor citado.
- pergunta: o cliente só confirma ou questiona um teto que o atendente já informou, sem pedir a alteração.
Na dúvida, escolha pergunta.
""".strip()


class CreditAmountIntent(BaseModel):
    """Distingue pedido de aumento de pergunta sobre o teto já informado."""

    kind: Literal["solicitar", "pergunta"] = Field(
        description="solicitar grava o pedido. pergunta só esclarece o teto e não altera o limite."
    )


_CPF_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b|(?<!\d)\d{11}(?!\d)")
_DATE_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
_AMOUNT_RE = re.compile(rf"(?:r\$\s*|(?<!\d)){AMOUNT_WITH_SCALE}")

LimitStatus = Literal["aprovado", "rejeitado", "invalid_value", "error"]


def parse_requested_amount(text: str) -> float | None:
    """Extrai o último valor em reais da mensagem, ignorando CPF e data."""
    stripped = _DATE_RE.sub(" ", _CPF_RE.sub(" ", text or ""))
    matches = list(_AMOUNT_RE.finditer(normalize_text(stripped)))
    if not matches:
        return None
    try:
        return round(parse_scaled_amount(matches[-1].group(0)), 2)
    except ValueError:
        return None


def _profile(client: ClientRecord) -> ClientProfile:
    return {
        "cpf": client.cpf,
        "nome": client.nome,
        "data_nascimento": client.data_nascimento,
        "limite_atual": client.limite_atual,
        "score_credito": client.score_credito,
    }


def check_credit_limit(cpf: str, client_repo: ClientRepository) -> dict[str, Any]:
    """Lê o cliente autenticado em clientes.csv. O CPF vem do estado, nunca da mensagem."""
    client = client_repo.find_by_cpf(cpf)
    if client is None:
        raise DataRepositoryError("Cliente autenticado nao encontrado em clientes.csv.")
    return {
        "status": "ok",
        "nome": client.nome,
        "limite_atual": client.limite_atual,
        "score_credito": client.score_credito,
        "client": client,
    }


def request_credit_limit_increase(
    *,
    cpf: str,
    novo_limite_solicitado: float,
    client_repo: ClientRepository,
    score_repo: ScoreLimitRepository,
    request_repo: LimitRequestRepository,
) -> dict[str, Any]:
    """Aplica a regra de aumento e devolve o JSON da tool request_credit_limit_increase."""
    requested = round(float(novo_limite_solicitado), 2)
    client = client_repo.find_by_cpf(cpf)
    if client is None:
        raise DataRepositoryError("Cliente autenticado nao encontrado em clientes.csv.")

    base = {
        "limite_atual": client.limite_atual,
        "novo_limite_solicitado": requested,
        "score_atual": client.score_credito,
        "limite_maximo_permitido": None,
        "data_hora_solicitacao": None,
        "client": client,
    }
    if requested <= 0:
        return {**base, "status": "invalid_value", "detail": "non_positive"}
    if requested <= client.limite_atual:
        return {**base, "status": "invalid_value", "detail": "not_above_current"}

    pending = request_repo.create_pending(
        cpf_cliente=client.cpf,
        limite_atual=client.limite_atual,
        novo_limite_solicitado=requested,
    )
    base["data_hora_solicitacao"] = pending.data_hora_solicitacao
    try:
        max_limit = score_repo.get_max_limit_for_score(client.score_credito)
    except DataRepositoryError:
        logger.error(
            "Faixa de score ausente para o cliente autenticado (score=%s).",
            client.score_credito,
        )
        return {**base, "status": "error", "detail": "score_band_missing"}

    base["limite_maximo_permitido"] = max_limit
    if requested <= max_limit:
        request_repo.update_status(client.cpf, pending.data_hora_solicitacao, "aprovado")
        updated = client_repo.update_limit(client.cpf, requested)
        return {
            **base,
            "status": "aprovado",
            "limite_atual": updated.limite_atual,
            "client": updated,
        }

    request_repo.update_status(client.cpf, pending.data_hora_solicitacao, "rejeitado")
    return {**base, "status": "rejeitado", "detail": "above_score_band"}


def _last_human_text(state: BankAgentState) -> str:
    for message in reversed(state.get("messages") or []):
        if isinstance(message, HumanMessage):
            content = message.content
            return content if isinstance(content, str) else str(content)
    return ""


def _wants_end(normalized: str) -> bool:
    if normalized in {"obrigado", "obrigada", "valeu"}:
        return True
    return any(hint in normalized for hint in _END_HINTS)


def _wants_exchange(normalized: str) -> bool:
    return any(hint in normalized for hint in _EXCHANGE_HINTS)


def _wants_increase(normalized: str) -> bool:
    return any(hint in normalized for hint in _INCREASE_HINTS)


def _wants_query(normalized: str) -> bool:
    return any(hint in normalized for hint in _QUERY_HINTS)


def _accepts_interview(normalized: str) -> bool:
    if re.search(r"\bsim\b", normalized):
        return True
    return any(hint in normalized for hint in _ACCEPT_HINTS)


_CONFIRMATIONS = {
    "sim",
    "ok",
    "okay",
    "pode",
    "quero",
    "claro",
    "isso",
    "vamos",
    "por favor",
    "pode ser",
    "quero sim",
    "sim quero",
    "pode sim",
    "sim pode",
    "ta",
    "tudo bem",
    "beleza",
    "pode analisar",
    "ok pode ser",
    "ok pode analisar",
    "ok pode aumentar",
    "ok pode registrar",
    "ok pode solicitar",
}


def _is_short_confirmation(normalized: str) -> bool:
    cleaned = re.sub(r"[^a-z\s]", "", normalized).strip()
    return cleaned in _CONFIRMATIONS


def _previous_assistant_text(state: BankAgentState) -> str:
    skipped_current_user = False
    for message in reversed(state.get("messages") or []):
        if isinstance(message, HumanMessage):
            if not skipped_current_user:
                skipped_current_user = True
                continue
            break
        if isinstance(message, AIMessage):
            content = message.content
            return content if isinstance(content, str) else str(content)
    return ""


def _offered_increase(assistant_text: str) -> bool:
    normalized = normalize_text(assistant_text)
    return "pedido de aumento" in normalized or "novo limite" in normalized


def _is_explicit_request(normalized: str) -> bool:
    return any(verb in normalized for verb in _REQUEST_VERBS)


def _is_ceiling_question(raw: str, normalized: str) -> bool:
    if _is_explicit_request(normalized):
        return False
    if "?" in raw:
        return True
    return any(re.search(rf"\b{re.escape(cue)}\b", normalized) for cue in _QUESTION_CUES)


def _llm_amount_intent(user_text: str, previous_assistant: str, llm: Any) -> str | None:
    try:
        structured = llm.with_structured_output(CreditAmountIntent)
        result = structured.invoke(
            [
                SystemMessage(content=_AMOUNT_INTENT_PROMPT),
                HumanMessage(
                    content=(
                        f"Última fala do atendente: {previous_assistant or '(nenhuma)'}\n"
                        f"Fala do cliente: {user_text}"
                    )
                ),
            ]
        )
    except LLMConfigurationError:
        raise
    except Exception as exc:
        logger.warning("Falha ao classificar o valor de crédito; usando a regra local: %s", exc)
        return None
    if isinstance(result, CreditAmountIntent):
        return result.kind
    return None


def classify_amount_intent(
    user_text: str,
    previous_assistant: str,
    llm_resolver: Callable[[], Any | None] | None = None,
) -> str:
    """Pedido explícito grava. Pergunta sobre o teto não grava. O resto passa pelo LLM."""
    normalized = normalize_text(user_text)
    if _is_explicit_request(normalized):
        return "solicitar"
    if _is_ceiling_question(user_text, normalized):
        return "pergunta"
    llm = llm_resolver() if llm_resolver is not None else None
    if llm is not None:
        try:
            kind = _llm_amount_intent(user_text, previous_assistant, llm)
        except LLMConfigurationError:
            kind = None
        if kind in {"solicitar", "pergunta"}:
            return kind
    return "solicitar"


def _offered_register_amount(assistant_text: str) -> float | None:
    if "registre o pedido nesse valor" not in normalize_text(assistant_text):
        return None
    return parse_requested_amount(assistant_text)


def _ceiling_question_reply(max_limit: float) -> str:
    return (
        f"Sim. Com o seu score atual, você pode solicitar até {format_brl(max_limit)}. "
        "Quer que eu registre o pedido nesse valor?"
    )


def _first_name(client_data: dict[str, Any] | None) -> str:
    name = str((client_data or {}).get("nome", "")).strip()
    return name.split()[0] if name else ""


def _limit_message(nome: str, limite: float, score: int) -> str:
    who = f"{nome.split()[0]}, seu" if nome else "Seu"
    return (
        f"{who} limite de crédito disponível é {format_brl(limite)}. "
        f"Seu score de crédito atual é {score}. "
        "Se quiser, posso analisar um pedido de aumento."
    )


def _approved_message(amount: float, *, score: int | None = None) -> str:
    prefix = f"Seu score de crédito agora é {score}. " if score is not None else ""
    return (
        f"{prefix}Sua solicitação foi aprovada. Seu limite foi aumentado para {format_brl(amount)}."
    )


_INTERVIEW_OFFER = (
    "Posso fazer algumas perguntas rápidas sobre sua situação financeira agora mesmo "
    "para recalcular seu score e reavaliar esse limite. Gostaria de prosseguir?"
)


def _table_ceiling(score_repo: ScoreLimitRepository) -> float | None:
    bands = score_repo.list_bands()
    if not bands:
        return None
    return max(band.limite_maximo for band in bands)


def _higher_band_covers(score_repo: ScoreLimitRepository, score: int, requested: float) -> bool:
    """Uma faixa acima do score atual alcança o valor pedido."""
    return any(
        band.score_min > score and band.limite_maximo >= requested
        for band in score_repo.list_bands()
    )


def _rejected_message(
    max_limit: float | None,
    *,
    score: int | None = None,
    offer_interview: bool,
    above_table: bool = False,
    table_ceiling: float | None = None,
) -> str:
    prefix = f"Seu score de crédito agora é {score}. " if score is not None else ""
    if above_table and isinstance(table_ceiling, (int, float)):
        return (
            f"{prefix}Seu pedido foi rejeitado. "
            f"O maior limite desta tabela é {format_brl(table_ceiling)}, "
            "então esse valor não pode ser aprovado por atualização de score."
        )
    ceiling = (
        f" O limite máximo para o seu score atual é {format_brl(max_limit)}."
        if isinstance(max_limit, (int, float))
        else ""
    )
    offer = f" {_INTERVIEW_OFFER}" if offer_interview else ""
    return f"{prefix}Seu pedido foi rejeitado.{ceiling}{offer}".rstrip()


def _tool_execution(
    name: str, args: dict[str, Any], payload: dict[str, Any], success: bool
) -> TurnToolExecution:
    public = {key: value for key, value in payload.items() if key != "client"}
    return TurnToolExecution(tool_name=name, args=args, output_data=public, success=success)


def build_credit_node(
    client_repo: ClientRepository | None = None,
    score_repo: ScoreLimitRepository | None = None,
    request_repo: LimitRequestRepository | None = None,
    *,
    settings: Settings | None = None,
    llm: Any | None = None,
    llm_factory: Callable[[], Any] | None = None,
) -> Callable[[BankAgentState], dict[str, Any] | Command[Any]]:
    """Cria o nó de crédito. A decisão de limite é determinística e registrada como tool."""
    cfg = settings or get_settings()
    clients = client_repo or ClientRepository(cfg.data_path / "clientes.csv")
    data_dir = clients.csv_path.parent
    scores = score_repo or ScoreLimitRepository(data_dir / "score_limite.csv")
    requests = request_repo or LimitRequestRepository(data_dir / "solicitacoes_aumento_limite.csv")

    def _resolve_llm() -> Any | None:
        if llm is not None:
            return llm
        if llm_factory is not None:
            try:
                return llm_factory()
            except LLMConfigurationError:
                return None
        try:
            return get_llm(settings=cfg)
        except LLMConfigurationError:
            return None

    def _guarded(
        state: BankAgentState,
        draft: str,
        tools: list[TurnToolExecution],
        updates: dict[str, Any],
    ) -> dict[str, Any]:
        final_text, _ = execute_with_output_retry(
            agent_name="credit",
            initial_response=draft,
            state=state,
            turn_tool_calls=tools,
            retry_fn=build_llm_retry(),
        )
        merged: dict[str, Any] = {"active_agent": "credit", **updates}
        merged["messages"] = [assistant_message(final_text, [tool.tool_name for tool in tools])]
        return merged

    def _reply_limit(state: BankAgentState, cpf: str) -> dict[str, Any] | Command[Any]:
        try:
            payload = check_credit_limit(cpf, clients)
        except DataRepositoryError:
            logger.error("Falha ao consultar limite do cliente autenticado.")
            return _guarded(
                state,
                "Não foi possível concluir a consulta agora por uma instabilidade interna. "
                "Podemos tentar de novo ou encerrar o atendimento.",
                [],
                {},
            )
        client: ClientRecord = payload["client"]
        tool = _tool_execution("check_credit_limit", {}, payload, True)
        logger.info("check_credit_limit status=ok")
        return _guarded(
            state,
            _limit_message(client.nome, client.limite_atual, client.score_credito),
            [tool],
            {"client_data": _profile(client)},
        )

    def _reply_increase(
        state: BankAgentState,
        cpf: str,
        amount: float,
        *,
        reanalysis_score: int | None = None,
    ) -> dict[str, Any]:
        try:
            payload = request_credit_limit_increase(
                cpf=cpf,
                novo_limite_solicitado=amount,
                client_repo=clients,
                score_repo=scores,
                request_repo=requests,
            )
        except DataRepositoryError:
            logger.error("Falha ao registrar solicitacao de aumento de limite.")
            return _guarded(
                state,
                "Não foi possível concluir a operação no momento por uma instabilidade interna. "
                "Podemos tentar de novo ou encerrar o atendimento.",
                [],
                {},
            )

        status: LimitStatus = payload["status"]
        client: ClientRecord = payload["client"]
        logger.info("request_credit_limit_increase status=%s", status)
        success = status in {"aprovado", "rejeitado", "invalid_value"}
        tool = _tool_execution(
            "request_credit_limit_increase",
            {"novo_limite_solicitado": amount},
            payload,
            success,
        )
        profile = _profile(client)
        if status == "aprovado":
            draft = _approved_message(payload["novo_limite_solicitado"], score=reanalysis_score)
            extra = {"client_data": profile, "pending_limit_request": None, "pending_intent": None}
        elif status == "rejeitado":
            ceiling = _table_ceiling(scores)
            offer_interview = reanalysis_score is None and _higher_band_covers(
                scores,
                client.score_credito,
                amount,
            )
            draft = _rejected_message(
                payload.get("limite_maximo_permitido"),
                score=reanalysis_score,
                offer_interview=offer_interview,
                above_table=reanalysis_score is None and ceiling is not None and amount > ceiling,
                table_ceiling=ceiling,
            )
            extra = {
                "client_data": profile,
                "pending_limit_request": amount if offer_interview else None,
                "pending_intent": None,
            }
        elif status == "invalid_value" and payload.get("detail") == "not_above_current":
            draft = (
                f"Seu limite atual de {format_brl(client.limite_atual)} já cobre ou supera o valor informado. "
                "Para um aumento, peça um valor maior em reais."
            )
            extra = {"client_data": profile, "pending_intent": None}
        elif status == "invalid_value":
            draft = (
                "Preciso de um valor numérico positivo em reais, maior do que o seu limite atual de "
                f"{format_brl(client.limite_atual)}."
            )
            extra = {"client_data": profile, "pending_intent": None}
        else:
            draft = (
                "Não foi possível concluir a operação no momento por uma instabilidade interna. "
                "Podemos tentar de novo ou encerrar o atendimento."
            )
            extra = {"client_data": profile, "pending_intent": None}
        return _guarded(state, draft, [tool], extra)

    def credit_node(state: BankAgentState) -> dict[str, Any] | Command[Any]:
        if state.get("session_ended"):
            return Command(goto=END)

        client_data = state.get("client_data") or {}
        cpf = str(client_data.get("cpf", ""))
        pending_amount = state.get("pending_limit_request")
        if state.get("pending_intent") == REANALYZE_INTENT and cpf:
            if pending_amount is not None:
                fresh = clients.find_by_cpf(cpf)
                score_now = fresh.score_credito if fresh is not None else None
                logger.info("Reanalise automatica do pedido de limite apos entrevista.")
                return _reply_increase(
                    state, cpf, float(pending_amount), reanalysis_score=score_now
                )
            logger.info("Entrevista concluida sem pedido de limite pendente.")
            reply = _reply_limit(state, cpf)
            if isinstance(reply, dict):
                reply["pending_intent"] = None
            return reply

        user_text = _last_human_text(state)
        guard = run_input_guardrails("credit", user_text or "limite", state)
        if not guard.allowed:
            return {
                "messages": [
                    AIMessage(
                        content=guard.safe_fallback_message
                        or "Não consegui seguir com essa solicitação. Posso consultar seu limite?"
                    )
                ],
                "active_agent": "credit",
            }

        text = guard.sanitized_text or user_text
        normalized = normalize_text(text)
        amount = parse_requested_amount(text)
        previous_assistant = _previous_assistant_text(state)
        offered_amount = _offered_register_amount(previous_assistant)

        if (
            offered_amount is not None
            and amount is None
            and _is_short_confirmation(normalized)
            and not _wants_end(normalized)
        ):
            return _reply_increase(state, cpf, offered_amount)

        if _wants_end(normalized) and not _wants_increase(normalized):
            farewell = (
                "Foi um prazer atender você no Banco Ágil. "
                "Seu atendimento de crédito está encerrado. Até a próxima!"
            )
            logger.info("Encerramento solicitado no atendimento de credito.")
            return build_end_command(farewell, reason="credit_completed")

        if (
            _wants_exchange(normalized)
            and not _wants_increase(normalized)
            and "limite" not in normalized
        ):
            logger.info("Handoff implicito: credit -> exchange")
            return Command(goto="exchange", update={"active_agent": "exchange"})

        if (
            pending_amount is not None
            and amount is None
            and _accepts_interview(normalized)
            and not _wants_end(normalized)
        ):
            draft = "Vamos atualizar seu perfil com algumas perguntas rápidas sobre sua situação financeira."
            final_text, _ = execute_with_output_retry(
                agent_name="credit",
                initial_response=draft,
                state=state,
                retry_fn=build_llm_retry(),
                turn_tool_calls=[],
            )
            logger.info("Handoff implicito: credit -> interview")
            return Command(
                goto="interview",
                update={
                    "active_agent": "interview",
                    "messages": [AIMessage(content=final_text)],
                    "pending_limit_request": pending_amount,
                },
            )

        if not cpf:
            return _guarded(
                state,
                "Não foi possível confirmar sua sessão autenticada. "
                "Por favor, informe novamente seu CPF e data de nascimento.",
                [],
                {},
            )

        confirms_offer = (
            amount is None
            and pending_amount is None
            and _is_short_confirmation(normalized)
            and _offered_increase(previous_assistant)
        )
        intent = "solicitar"
        if amount is not None and amount > 0:
            intent = classify_amount_intent(text, previous_assistant, _resolve_llm)

        if intent == "pergunta":
            try:
                current = check_credit_limit(cpf, clients)
            except DataRepositoryError:
                logger.error("Falha ao ler o limite antes de responder a pergunta.")
                return _guarded(
                    state,
                    "Não foi possível concluir a operação no momento por uma instabilidade interna. "
                    "Podemos tentar de novo ou encerrar o atendimento.",
                    [],
                    {},
                )
            client = current["client"]
            try:
                ceiling = scores.get_max_limit_for_score(client.score_credito)
            except DataRepositoryError:
                ceiling = client.limite_atual
            return _guarded(
                state,
                _ceiling_question_reply(ceiling),
                [_tool_execution("check_credit_limit", {}, current, True)],
                {
                    "client_data": _profile(client),
                    "pending_limit_request": None,
                    "pending_intent": None,
                },
            )

        if amount is not None and (
            amount <= 0 or _wants_increase(normalized) or not _wants_query(normalized)
        ):
            return _reply_increase(state, cpf, amount)

        if _wants_increase(normalized) or confirms_offer:
            try:
                current = check_credit_limit(cpf, clients)
            except DataRepositoryError:
                logger.error("Falha ao ler o limite antes de pedir o novo valor.")
                return _guarded(
                    state,
                    "Não foi possível concluir a operação no momento por uma instabilidade interna. "
                    "Podemos tentar de novo ou encerrar o atendimento.",
                    [],
                    {},
                )
            client = current["client"]
            return _guarded(
                state,
                "Qual novo limite você gostaria de solicitar? Informe um valor em reais maior do que "
                f"o seu limite atual de {format_brl(client.limite_atual)}.",
                [_tool_execution("check_credit_limit", {}, current, True)],
                {"client_data": _profile(client)},
            )

        return _reply_limit(state, cpf)

    credit_node.system_prompt = CREDIT_SYSTEM_PROMPT  # type: ignore[attr-defined]
    credit_node.tool_schema = {  # type: ignore[attr-defined]
        "check_credit_limit": "Le nome, limite_atual e score_credito do cliente autenticado.",
        "request_credit_limit_increase": json.dumps(
            {"status": "aprovado | rejeitado | invalid_value | error"}
        ),
        "transfer_to_interview": "Handoff implicito apos aceite da atualizacao de perfil.",
        "transfer_to_exchange": "Handoff implicito para cotacao.",
        "end_conversation": json.dumps(
            {"action": "end_conversation", "reason": "credit_completed"}
        ),
        "reanalyze_signal": REANALYZE_INTENT,
    }
    return credit_node
