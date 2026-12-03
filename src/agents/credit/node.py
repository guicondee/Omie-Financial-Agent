"""Nó de crédito: o modelo escolhe a tool e este nó executa a chamada."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END
from langgraph.types import Command

from src.agents.common_tools import assistant_message, build_end_command
from src.agents.credit.messages import (
    CREDIT_FAREWELL,
    CREDIT_UNAVAILABLE,
    INTERVIEW_HANDOFF,
    render_tool_reply,
    text_from_executions,
)
from src.agents.credit.prompt import CREDIT_SYSTEM_PROMPT, credit_system_prompt
from src.agents.credit.rules import (
    check_credit_limit,
    client_profile,
    decorate_increase,
    max_for_score,
    request_credit_limit_increase,
)
from src.agents.credit.tools import make_credit_tools
from src.agents.react_support import (
    history_for_model,
    last_human_text,
    message_text,
    parse_tool_output,
    resolve_llm,
    run_tool,
    tool_args,
    tool_calls,
)
from src.agents.state import REANALYZE_INTENT, BankAgentState
from src.config.logging import get_logger
from src.config.settings import LLMProvider, Settings, get_settings
from src.domain.exceptions import DataRepositoryError, LLMConfigurationError
from src.guardrails.models import TurnToolExecution
from src.guardrails.runner import execute_with_output_retry, run_input_guardrails
from src.repositories.client_repo import ClientRepository
from src.repositories.limit_request_repo import LimitRequestRepository
from src.repositories.score_limit_repo import ScoreLimitRepository

logger = get_logger(__name__)

MAX_CREDIT_STEPS = 4
_CALL_PREFIX = "credit-call"


def _execution(name: str, args: dict[str, Any], output: str) -> TurnToolExecution:
    """Registra a tool deste turno. Consulta e pedido só contam como sucesso com o status esperado."""
    data = parse_tool_output(output)
    if name == "check_credit_limit":
        success = data.get("status") == "ok"
    elif name == "request_credit_limit_increase":
        success = data.get("status") in {"aprovado", "rejeitado", "invalid_value"}
    else:
        success = True
    return TurnToolExecution(tool_name=name, args=args, output_data=data, success=success)


def build_credit_node(
    client_repo: ClientRepository | None = None,
    score_repo: ScoreLimitRepository | None = None,
    request_repo: LimitRequestRepository | None = None,
    *,
    settings: Settings | None = None,
    llm: Any | None = None,
    llm_factory: Callable[[], Any] | None = None,
    llm_provider: LLMProvider | None = None,
) -> Callable[[BankAgentState], dict[str, Any] | Command[Any]]:
    """Cria o nó de crédito. O modelo escolhe a tool e este nó executa a chamada."""
    cfg = settings or get_settings()
    clients = client_repo or ClientRepository(cfg.data_path / "clientes.csv")
    data_dir = clients.csv_path.parent
    scores = score_repo or ScoreLimitRepository(data_dir / "score_limite.csv")
    requests = request_repo or LimitRequestRepository(data_dir / "solicitacoes_aumento_limite.csv")

    def _refresh_client(cpf: str, updates: dict[str, Any]) -> None:
        """Relê o cliente no CSV para o estado. Se o CSV falhar, mantém o perfil que já havia."""
        try:
            fresh = clients.find_by_cpf(cpf)
        except DataRepositoryError:
            logger.error("Falha ao reler o perfil do cliente autenticado apos a tool.")
            return
        if fresh is not None:
            updates["client_data"] = client_profile(fresh)

    def _apply_public(public: dict[str, Any], updates: dict[str, Any], cpf: str) -> None:
        """Atualiza perfil, pedido pendente e intenção a partir do JSON público da tool."""
        status = str(public.get("status") or "")
        if status == "ok" and "limite_atual" in public:
            _refresh_client(cpf, updates)
            return
        if status not in {"aprovado", "rejeitado", "invalid_value", "error"}:
            return
        # Com status "error" nada foi gravado: reler o CSV só repetiria a falha da tool.
        if status != "error":
            _refresh_client(cpf, updates)
        updates["pending_intent"] = None
        if status == "aprovado":
            updates["pending_limit_request"] = None
        elif status == "rejeitado":
            amount = public.get("novo_limite_solicitado")
            updates["pending_limit_request"] = float(amount) if public.get("offer_interview") else None

    def _finish(
        state: BankAgentState,
        text: str,
        executions: list[TurnToolExecution],
        updates: dict[str, Any],
        retry_fn: Callable[[str], tuple[str, list[TurnToolExecution]]] | None,
        retry_log: list[TurnToolExecution] | None = None,
    ) -> dict[str, Any]:
        """Grava a frase final. Tools do retry entram no metadata, junto com as do turno."""
        final_text, _check = execute_with_output_retry(
            agent_name="credit",
            initial_response=text,
            state=state,
            turn_tool_calls=executions,
            retry_fn=retry_fn,
        )
        recorded = [*executions, *(retry_log or [])]
        tool_results = [
            {
                "tool_name": item.tool_name,
                "args": item.args,
                "success": item.success,
                "output_data": item.output_data,
            }
            for item in recorded
        ]
        merged = {"active_agent": "credit", **updates}
        merged["messages"] = [
            assistant_message(final_text, [item.tool_name for item in recorded], tool_results)
        ]
        return merged

    def credit_node(state: BankAgentState) -> dict[str, Any] | Command[Any]:
        """Loop ReAct do crédito. A reanálise depois da entrevista não espera o modelo.

        O nó roda do zero a cada turno em que o grafo entra em "credit". Ordem de decisão:
          1. Sessão encerrada: não responde.
          2. Volta da entrevista (pending_intent == "reanalyze_limit"): resolve sozinho, sem modelo.
          3. Qualquer outro turno: guardrail de entrada, modelo, tools e guardrail de saída.
        """
        # Porta 1: a conversa já terminou, então o grafo para aqui.
        if state.get("session_ended"):
            return Command(goto=END)

        # O CPF vem do estado autenticado pela triagem. Nunca da fala do cliente nem do modelo.
        client_data = state.get("client_data") or {}
        cpf = str(client_data.get("cpf") or "")

        # Porta 2: o cliente acabou de voltar da ENTREVISTA, com o score já recalculado.
        # Quem grava pending_intent="reanalyze_limit" é interview/node.py, quando o submit do
        # score dá certo e existe um pedido de limite guardado. Isso acontece no mesmo turno da
        # entrevista, sem nova fala do cliente. Por isso este bloco não chama o modelo: a frase
        # sai dos números das regras. Sem cpf não dá para reler o cliente, então cai no fluxo
        # normal mais abaixo, que trata a falta de sessão autenticada.
        # (A triagem também usa pending_intent, mas com "credit" ou "exchange". Daí o ==.)
        if state.get("pending_intent") == REANALYZE_INTENT and cpf:
            # Valor pedido antes da entrevista e rejeitado (ex.: 5000). None se não havia pedido.
            pending_amount = state.get("pending_limit_request")

            # Caso A: entrevista sem pedido pendente. Só mostra limite e score novos.
            if pending_amount is None:
                try:
                    payload = check_credit_limit(cpf, clients)
                except DataRepositoryError:
                    logger.error("Falha ao consultar limite apos entrevista sem pedido pendente.")
                    return _finish(state, CREDIT_UNAVAILABLE, [], {"pending_intent": None}, None)
                public = {key: value for key, value in payload.items() if key != "client"}
                public["limite_maximo_permitido"] = max_for_score(scores, int(public["score_credito"]))
                execution = _execution("check_credit_limit", {}, json.dumps(public))
                updates: dict[str, Any] = {"pending_intent": None}
                _apply_public(public, updates, cpf)
                text = render_tool_reply(public)
                return _finish(state, text, [execution], updates, None)

            # Caso B: havia um pedido rejeitado. Repete o MESMO valor com o score novo.
            # allow_interview=False evita oferecer outra entrevista logo depois da primeira.
            # announce_score=True faz a frase citar o score novo antes do resultado do pedido.
            # O _finish recebe retry_fn=None: sem frase livre do modelo, não há o que reescrever.
            try:
                raw = request_credit_limit_increase(
                    cpf=cpf,
                    novo_limite_solicitado=float(pending_amount),
                    client_repo=clients,
                    score_repo=scores,
                    request_repo=requests,
                )
            except DataRepositoryError:
                logger.error("Falha na reanalise automatica do pedido de limite.")
                return _finish(state, CREDIT_UNAVAILABLE, [], {"pending_intent": None}, None)
            public, _profile_data = decorate_increase(raw, scores, allow_interview=False)
            execution = _execution(
                "request_credit_limit_increase",
                {"novo_limite_solicitado": float(pending_amount)},
                json.dumps(public, default=str),
            )
            updates = {}
            _apply_public(public, updates, cpf)
            logger.info("Reanalise automatica status=%s", public.get("status"))
            text = render_tool_reply(public, announce_score=True)
            return _finish(state, text, [execution], updates, None)

        # ---- Turno normal: a partir daqui o modelo conversa e escolhe as tools. ----

        # Guardrail de entrada: texto vazio, injeção de prompt, CPF de terceiros etc.
        user_text = last_human_text(state)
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

        # Sem CPF autenticado nenhuma tool pode rodar: pede a identificação de novo.
        if not cpf:
            return _finish(
                state,
                "Não foi possível confirmar sua sessão autenticada. "
                "Por favor, informe novamente seu CPF e data de nascimento.",
                [],
                {},
                None,
            )

        # Modelo: o injetado no teste ou a factory DeepSeek/Gemini. Sem chave, responde instabilidade.
        try:
            model = resolve_llm(
                llm=llm,
                llm_factory=llm_factory,
                llm_provider=llm_provider,
                settings=cfg,
            )
        except LLMConfigurationError:
            logger.error("Modelo indisponivel para o atendimento de credito.")
            return _finish(state, CREDIT_UNAVAILABLE, [], {}, None)

        # As tools nascem neste turno com o CPF fechado dentro delas. O modelo nunca o informa.
        tools = make_credit_tools(cpf, clients=clients, scores=scores, requests=requests)
        tool_map = {item.name: item for item in tools}  # nome -> tool, para executar a escolha
        bound = model.bind_tools(tools)  # só estas tools aparecem para o modelo

        # Conversa enviada ao modelo: prompt do sistema + histórico só com texto.
        conversation: list[BaseMessage] = [
            SystemMessage(content=credit_system_prompt(state)),
            *history_for_model(state),
        ]

        # Estado acumulado durante o loop abaixo:
        executions: list[TurnToolExecution] = []  # tools executadas neste turno (guardrail, evals)
        updates = {}  # mudanças no estado do grafo (client_data, pending_*) vindas das tools
        final_text = ""  # frase do modelo quando ele responde sem pedir tool

        def _consume(name: str, args: dict[str, Any], output: str) -> Command[Any] | None:
            """Aplica o efeito da tool. Transferência e encerramento saem do loop."""
            execution = _execution(name, args, output)
            executions.append(execution)
            logger.info("credit tool=%s status=%s", name, execution.output_data.get("status"))
            # Consulta e pedido mudam o estado (perfil, pedido pendente). O loop continua.
            if name in {"check_credit_limit", "request_credit_limit_increase"}:
                _apply_public(execution.output_data, updates, cpf)
            # Cliente aceitou a entrevista: sai do loop e entrega o turno ao nó "interview".
            if name == "transfer_to_interview":
                # O valor a reanalisar depois: o que acabou de ser guardado neste turno (se o
                # pedido rejeitado veio na mesma volta) ou o que já estava no estado.
                pending = (
                    updates["pending_limit_request"]
                    if "pending_limit_request" in updates
                    else state.get("pending_limit_request")
                )
                handoff = {
                    "active_agent": "interview",
                    "pending_limit_request": pending,
                    "messages": [
                        assistant_message(
                            INTERVIEW_HANDOFF,
                            [item.tool_name for item in executions],
                            [
                                {
                                    "tool_name": item.tool_name,
                                    "args": item.args,
                                    "success": item.success,
                                    "output_data": item.output_data,
                                }
                                for item in executions
                            ],
                        )
                    ],
                }
                if "client_data" in updates:
                    handoff["client_data"] = updates["client_data"]
                logger.info("Handoff implicito: credit -> interview")
                return Command(goto="interview", update=handoff)
            # Cliente pediu cotação: o câmbio assume o turno, sem anunciar troca de atendente.
            if name == "transfer_to_exchange":
                logger.info("Handoff implicito: credit -> exchange")
                return Command(goto="exchange", update={"active_agent": "exchange"})
            # Cliente quer encerrar: marca session_ended e leva o grafo ao fim.
            if name == "end_conversation":
                ended = build_end_command(
                    CREDIT_FAREWELL,
                    reason=str(args.get("reason") or "credit_completed"),
                )
                update = dict(ended.update or {})
                update["active_agent"] = "credit"
                return Command(goto=END, update=update)
            return None

        def _retry_turn(correction_prompt: str) -> tuple[str, list[TurnToolExecution]]:
            """Uma volta extra com as tools ainda ligadas, para o modelo corrigir a frase."""
            local = [*conversation, HumanMessage(content=correction_prompt)]
            extra: list[TurnToolExecution] = []
            response = bound.invoke(local)
            if not isinstance(response, AIMessage):
                response = AIMessage(content=message_text(response))
            calls = tool_calls(response, _CALL_PREFIX)
            if not calls:
                return message_text(response).strip(), extra
            local.append(response)
            for call in calls:
                name = str(call.get("name") or "")
                args = tool_args(call)
                output = run_tool(
                    tool_map,
                    name,
                    args,
                    logger=logger,
                    agent_label="credito",
                    failure_detail="Nao foi possivel executar a operacao.",
                )
                extra.append(_execution(name, args, output))
                local.append(ToolMessage(content=output, tool_call_id=str(call["id"]), name=name))
                if name == "end_conversation":
                    return CREDIT_FAREWELL, extra
                if name == "transfer_to_interview":
                    return INTERVIEW_HANDOFF, extra
                if name == "transfer_to_exchange":
                    return "Posso seguir com a cotação de moedas.", extra
            follow_up = bound.invoke(local)
            if not isinstance(follow_up, AIMessage):
                follow_up = AIMessage(content=message_text(follow_up))
            return message_text(follow_up).strip(), extra

        # Loop ReAct, até MAX_CREDIT_STEPS voltas. Cada volta:
        #   - o modelo responde com texto (fim do loop) ou com tool_calls;
        #   - cada tool é executada e o JSON volta ao modelo como ToolMessage;
        #   - transferência e encerramento saem do loop no mesmo turno via Command.
        for _step in range(MAX_CREDIT_STEPS):
            try:
                response = bound.invoke(conversation)
            except Exception:
                logger.exception("Falha ao consultar o modelo no credito.")
                break
            if not isinstance(response, AIMessage):
                response = AIMessage(content=message_text(response))
            calls = tool_calls(response, _CALL_PREFIX)
            if not calls:
                final_text = message_text(response).strip()
                break
            conversation.append(response)
            for call in calls:
                name = str(call.get("name") or "")
                args = tool_args(call)
                output = run_tool(
                    tool_map,
                    name,
                    args,
                    logger=logger,
                    agent_label="credito",
                    failure_detail="Nao foi possivel executar a operacao.",
                )
                tool_message = ToolMessage(content=output, tool_call_id=str(call["id"]), name=name)
                conversation.append(tool_message)
                command = _consume(name, args, output)
                if command is not None:
                    return command

        # O modelo não escreveu frase final (só chamou tools): monta a frase pelo JSON da tool.
        if not final_text:
            final_text = text_from_executions(executions, user_text)

        # Tools chamadas na volta de correção. O _finish as junta ao metadata da mensagem.
        retry_log: list[TurnToolExecution] = []

        def _retry(correction_prompt: str) -> tuple[str, list[TurnToolExecution]]:
            """Reabre o modelo com as tools ligadas quando o guardrail recusa a frase."""
            text, extra = _retry_turn(correction_prompt)
            retry_log.extend(extra)
            return text, extra

        # Saída única: guardrail de saída (com retry), metadata das tools e mensagem ao cliente.
        return _finish(state, final_text, executions, updates, _retry, retry_log)

    # Expostos para os evals lerem qual prompt e quais tools este nó usa.
    credit_node.system_prompt = CREDIT_SYSTEM_PROMPT  # type: ignore[attr-defined]
    credit_node.tool_schema = {  # type: ignore[attr-defined]
        "check_credit_limit": "Le nome, limite_atual, score_credito e limite_maximo_permitido.",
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
