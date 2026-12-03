"""Nó de câmbio: o modelo escolhe a tool e o Python executa a cotação."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END
from langgraph.types import Command

from src.agents.common_tools import assistant_message, build_end_command
from src.agents.exchange.messages import (
    EXCHANGE_FAREWELL,
    EXCHANGE_UNAVAILABLE,
    text_from_executions,
)
from src.agents.exchange.prompt import EXCHANGE_SYSTEM_PROMPT, exchange_system_prompt
from src.agents.exchange.tools import make_exchange_tools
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
from src.agents.state import BankAgentState
from src.config.logging import get_logger
from src.config.settings import LLMProvider, Settings, get_settings
from src.domain.exceptions import LLMConfigurationError
from src.guardrails.models import TurnToolExecution
from src.guardrails.runner import (
    execute_with_output_retry,
    run_input_guardrails,
    run_output_guardrails,
)
from src.services.awesomeapi import AwesomeApiClient

logger = get_logger(__name__)

MAX_EXCHANGE_STEPS = 4
_CALL_PREFIX = "exchange-call"


def _execution(name: str, args: dict[str, Any], output: str) -> TurnToolExecution:
    """Registra a chamada para o guardrail: nome, argumentos, JSON e sucesso."""
    data = parse_tool_output(output)
    success = data.get("status") == "ok" if name == "get_exchange_rate" else True
    return TurnToolExecution(tool_name=name, args=args, output_data=data, success=success)


def build_exchange_node(
    exchange_client: AwesomeApiClient | None = None,
    *,
    llm: Any | None = None,
    llm_factory: Callable[[], Any] | None = None,
    llm_provider: LLMProvider | None = None,
    settings: Settings | None = None,
) -> Callable[[BankAgentState], dict[str, Any] | Command[Any]]:
    """Cria o no de cambio. O modelo escolhe a tool e este no executa a chamada."""
    cfg = settings or get_settings()
    client = exchange_client or AwesomeApiClient()
    tools = make_exchange_tools(client)
    tool_map = {item.name: item for item in tools}

    def _farewell(response: AIMessage, state: BankAgentState, executions: list[TurnToolExecution]) -> str:
        """Despedida do modelo se passar no guardrail; senão, a frase fixa de encerramento."""
        text = message_text(response).strip()
        if not text:
            return EXCHANGE_FAREWELL
        check = run_output_guardrails("exchange", text, state, executions)
        if check.allowed:
            return text
        return EXCHANGE_FAREWELL

    def _retry_turn(
        bound: Any,
        conversation: list[BaseMessage],
        correction_prompt: str,
        traced: list[BaseMessage],
    ) -> tuple[str, list[TurnToolExecution]]:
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
        traced_call = AIMessage(
            content="",
            tool_calls=calls,
            response_metadata={"tool_names": [str(call.get("name") or "") for call in calls]},
        )
        traced.append(traced_call)
        for call in calls:
            name = str(call.get("name") or "")
            args = tool_args(call)
            output = run_tool(
                tool_map,
                name,
                args,
                logger=logger,
                agent_label="cambio",
                failure_detail="Nao foi possivel executar a consulta.",
            )
            extra.append(_execution(name, args, output))
            tool_message = ToolMessage(content=output, tool_call_id=str(call["id"]), name=name)
            local.append(tool_message)
            traced.append(tool_message)
            if name == "end_conversation":
                return EXCHANGE_FAREWELL, extra
            if name == "transfer_to_credit":
                return "Posso seguir com o seu limite de crédito.", extra

        follow_up = bound.invoke(local)
        if not isinstance(follow_up, AIMessage):
            follow_up = AIMessage(content=message_text(follow_up))
        return message_text(follow_up).strip(), extra

    def exchange_node(state: BankAgentState) -> dict[str, Any] | Command[Any]:
        """Loop ReAct: o modelo escolhe a tool, o Python executa e o guardrail confere a frase.

        O nó roda do zero a cada turno em que o grafo entra em "exchange". Ordem de decisão:
          1. Sessão encerrada: não responde.
          2. Guardrail de entrada e modelo disponível.
          3. Loop: o modelo consulta a cotação, transfere para o crédito ou encerra.
          4. Guardrail de saída confere a frase contra o JSON da cotação.
        """
        # Porta 1: a conversa já terminou, então o grafo para aqui.
        if state.get("session_ended"):
            return Command(goto=END)

        # Guardrail de entrada: texto vazio, injeção de prompt etc.
        user_text = last_human_text(state)
        guard = run_input_guardrails("exchange", user_text or "cotacao", state)
        if not guard.allowed:
            return {
                "messages": [
                    AIMessage(
                        content=guard.safe_fallback_message
                        or "Não consegui seguir com essa solicitação. Posso consultar uma cotação?"
                    )
                ],
                "active_agent": "exchange",
            }

        # Nome do cliente, usado só na frase de fallback da cotação.
        client_name = str((state.get("client_data") or {}).get("nome") or "")
        # Modelo: o injetado no teste ou a factory DeepSeek/Gemini. Sem chave, responde instabilidade.
        try:
            model = resolve_llm(
                llm=llm,
                llm_factory=llm_factory,
                llm_provider=llm_provider,
                settings=cfg,
            )
        except LLMConfigurationError:
            logger.error("Modelo indisponivel para o atendimento de cambio.")
            return {
                "messages": [AIMessage(content=EXCHANGE_UNAVAILABLE)],
                "active_agent": "exchange",
            }

        bound = model.bind_tools(tools)  # só as tools do câmbio aparecem para o modelo

        # Conversa enviada ao modelo: prompt do sistema + histórico só com texto.
        conversation: list[BaseMessage] = [
            SystemMessage(content=exchange_system_prompt(state)),
            *history_for_model(state),
        ]

        # Estado acumulado durante o loop abaixo:
        traced: list[BaseMessage] = []  # chamadas e retornos das tools, para o rastreio
        executions: list[TurnToolExecution] = []  # tools executadas neste turno (guardrail, evals)
        final_text = ""  # frase do modelo quando ele responde sem pedir tool

        # Loop ReAct, até MAX_EXCHANGE_STEPS voltas. Cada volta:
        #   - o modelo responde com texto (fim do loop) ou com tool_calls;
        #   - cada tool é executada e o JSON volta ao modelo como ToolMessage;
        #   - transfer_to_credit e end_conversation saem do loop no mesmo turno via Command.
        for _step in range(MAX_EXCHANGE_STEPS):
            try:
                response = bound.invoke(conversation)
            except Exception:
                logger.exception("Falha ao consultar o modelo no cambio.")
                break
            if not isinstance(response, AIMessage):
                response = AIMessage(content=message_text(response))
            calls = tool_calls(response, _CALL_PREFIX)
            if not calls:
                final_text = message_text(response).strip()
                break

            conversation.append(response)
            traced.append(
                AIMessage(
                    content="",
                    tool_calls=calls,
                    response_metadata={"tool_names": [str(call.get("name") or "") for call in calls]},
                )
            )
            for call in calls:
                name = str(call.get("name") or "")
                args = tool_args(call)
                output = run_tool(
                    tool_map,
                    name,
                    args,
                    logger=logger,
                    agent_label="cambio",
                    failure_detail="Nao foi possivel executar a consulta.",
                )
                execution = _execution(name, args, output)
                executions.append(execution)
                tool_message = ToolMessage(content=output, tool_call_id=str(call["id"]), name=name)
                conversation.append(tool_message)
                traced.append(tool_message)
                logger.info("exchange tool=%s status=%s", name, execution.output_data.get("status"))

                # Cliente pediu limite de crédito: o crédito assume o turno, sem anunciar troca.
                if name == "transfer_to_credit":
                    logger.info("Handoff implicito: exchange -> credit")
                    return Command(
                        goto="credit",
                        update={"active_agent": "credit"},
                    )
                # Cliente quer encerrar: usa a despedida do modelo se passar no guardrail.
                if name == "end_conversation":
                    farewell = _farewell(response, state, executions)
                    ended = build_end_command(
                        farewell,
                        reason=str(args.get("reason") or "exchange_completed"),
                    )
                    update = dict(ended.update or {})
                    update["active_agent"] = "exchange"
                    return Command(goto=END, update=update)

        # O modelo não escreveu frase final (só chamou a tool): monta a frase pelo JSON da cotação.
        if not final_text:
            final_text = text_from_executions(executions, client_name)

        # Tools chamadas na volta de correção. Entram no metadata junto com as do turno.
        retry_log: list[TurnToolExecution] = []

        def _retry(correction_prompt: str) -> tuple[str, list[TurnToolExecution]]:
            """Reabre o modelo com as tools ligadas quando o guardrail recusa a frase."""
            text, extra = _retry_turn(bound, conversation, correction_prompt, traced)
            retry_log.extend(extra)
            return text, extra

        final_text, _check = execute_with_output_retry(
            agent_name="exchange",
            initial_response=final_text,
            state=state,
            turn_tool_calls=executions,
            retry_fn=_retry,
        )
        recorded = [*executions, *retry_log]
        tool_names = [item.tool_name for item in recorded]
        tool_results = [
            {
                "tool_name": item.tool_name,
                "args": item.args,
                "success": item.success,
                "output_data": item.output_data,
            }
            for item in recorded
        ]
        return {
            "messages": [assistant_message(final_text, tool_names, tool_results)],
            "active_agent": "exchange",
        }

    exchange_node.system_prompt = EXCHANGE_SYSTEM_PROMPT  # type: ignore[attr-defined]
    exchange_node.tool_schema = {  # type: ignore[attr-defined]
        "get_exchange_rate": (
            "Consulta AwesomeAPI e devolve JSON com status ok, unsupported_currency ou api_unavailable."
        ),
        "transfer_to_credit": "Handoff implicito para o fluxo de credito.",
        "end_conversation": json.dumps({"action": "end_conversation", "reason": "exchange_completed"}),
    }
    return exchange_node
