"""Nó da entrevista: o modelo coleta os dados e o Python calcula o score."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END
from langgraph.types import Command

from src.agents.common_tools import assistant_message, build_end_command
from src.agents.interview.messages import (
    INTERVIEW_CANCELLED,
    INTERVIEW_FAREWELL,
    INTERVIEW_UNAVAILABLE,
    score_message,
)
from src.agents.interview.prompt import INTERVIEW_SYSTEM_PROMPT, interview_system_prompt
from src.agents.interview.rules import client_profile
from src.agents.interview.tools import make_interview_tools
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

logger = get_logger(__name__)

MAX_INTERVIEW_STEPS = 4
_CALL_PREFIX = "interview-call"


def _execution(name: str, args: dict[str, Any], output: str) -> TurnToolExecution:
    """Registra a tool deste turno. Só o submit com status ok conta como sucesso no guardrail."""
    data = parse_tool_output(output)
    success = data.get("status") == "ok" if name == "submit_credit_interview" else True
    return TurnToolExecution(tool_name=name, args=args, output_data=data, success=success)


def _tool_results(executions: list[TurnToolExecution]) -> list[dict[str, Any]]:
    """Copia nome, argumentos e JSON das tools para o metadata da mensagem ao cliente."""
    return [
        {
            "tool_name": item.tool_name,
            "args": item.args,
            "success": item.success,
            "output_data": item.output_data,
        }
        for item in executions
    ]


def build_interview_node(
    client_repo: ClientRepository | None = None,
    *,
    settings: Settings | None = None,
    llm: Any | None = None,
    llm_factory: Callable[[], Any] | None = None,
    llm_provider: LLMProvider | None = None,
) -> Callable[[BankAgentState], dict[str, Any] | Command[Any]]:
    """Cria o nó da entrevista. O score é calculado em Python e o CPF vem do estado."""
    cfg = settings or get_settings()
    clients = client_repo or ClientRepository(cfg.data_path / "clientes.csv")

    def interview_node(state: BankAgentState) -> dict[str, Any] | Command[Any]:
        """Loop ReAct da entrevista. Submit, retorno e encerramento saem do loop no mesmo turno.

        O nó roda do zero a cada turno em que o grafo entra em "interview". Ordem de decisão:
          1. Sessão encerrada: não responde.
          2. Guardrail de entrada, CPF e modelo disponíveis.
          3. Loop: o modelo pergunta o que falta ou chama uma das três tools.
        O nó de produção não decide a próxima pergunta: quem decide é o modelo.
        """
        # Porta 1: a conversa já terminou, então o grafo para aqui.
        if state.get("session_ended"):
            return Command(goto=END)

        # Guardrail de entrada: texto vazio, injeção de prompt, tentativa de mexer em outro CPF.
        user_text = last_human_text(state)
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

        # O CPF vem do estado autenticado pela triagem. Nunca da fala do cliente nem do modelo.
        # Sem CPF não há como gravar o score, então a entrevista nem começa.
        client_data = state.get("client_data") or {}
        cpf = str(client_data.get("cpf") or "")
        if not cpf:
            return {
                "messages": [AIMessage(content=INTERVIEW_UNAVAILABLE)],
                "active_agent": "interview",
            }
        # Modelo: o injetado no teste ou a factory DeepSeek/Gemini. Sem chave, responde instabilidade.
        try:
            model = resolve_llm(
                llm=llm,
                llm_factory=llm_factory,
                llm_provider=llm_provider,
                settings=cfg,
            )
        except LLMConfigurationError:
            logger.error("Modelo indisponivel para a entrevista de credito.")
            return {
                "messages": [AIMessage(content=INTERVIEW_UNAVAILABLE)],
                "active_agent": "interview",
            }

        # As tools nascem neste turno com o CPF fechado dentro delas. O modelo nunca o informa.
        tools = make_interview_tools(cpf, clients)
        tool_map = {item.name: item for item in tools}  # nome -> tool, para executar a escolha
        bound = model.bind_tools(tools)  # só estas três tools aparecem para o modelo

        # Conversa enviada ao modelo: prompt do sistema + histórico só com texto.
        conversation: list[BaseMessage] = [
            SystemMessage(content=interview_system_prompt(state)),
            *history_for_model(state),
        ]

        # Estado acumulado durante o loop abaixo:
        executions: list[TurnToolExecution] = []  # tools executadas neste turno (guardrail, evals)
        final_text = ""  # pergunta ou frase do modelo quando ele responde sem pedir tool

        def _finish(
            text: str, retry_fn: Callable[[str], tuple[str, list[TurnToolExecution]]] | None
        ) -> dict[str, Any]:
            """Grava a pergunta ou a frase final. O retry reabre o modelo com as tools ligadas."""
            retry_log: list[TurnToolExecution] = []

            def _capture(correction_prompt: str) -> tuple[str, list[TurnToolExecution]]:
                """Guarda as tools do retry para o metadata, junto com as do turno."""
                if retry_fn is None:
                    return text, []
                retried, extra = retry_fn(correction_prompt)
                retry_log.extend(extra)
                return retried, extra

            final, _check = execute_with_output_retry(
                agent_name="interview",
                initial_response=text,
                state=state,
                turn_tool_calls=executions,
                retry_fn=_capture if retry_fn is not None else None,
            )
            recorded = [*executions, *retry_log]
            return {
                "messages": [
                    assistant_message(
                        final, [item.tool_name for item in recorded], _tool_results(recorded)
                    )
                ],
                "active_agent": "interview",
                "pending_limit_request": state.get("pending_limit_request"),
            }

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
                    agent_label="entrevista",
                    failure_detail="Nao foi possivel executar a operacao.",
                )
                extra.append(_execution(name, args, output))
                local.append(ToolMessage(content=output, tool_call_id=str(call["id"]), name=name))
                if name == "end_conversation":
                    return INTERVIEW_FAREWELL, extra
                if name == "return_to_credit":
                    return INTERVIEW_CANCELLED, extra
                if name == "submit_credit_interview":
                    data = parse_tool_output(output)
                    if data.get("status") == "ok":
                        return score_message(int(data["score_credito"])), extra
            follow_up = bound.invoke(local)
            if not isinstance(follow_up, AIMessage):
                follow_up = AIMessage(content=message_text(follow_up))
            return message_text(follow_up).strip(), extra

        def _consume(name: str, args: dict[str, Any], output: str) -> Command[Any] | None:
            """Aplica o efeito da tool. Submit ok volta ao crédito; dado inválido continua no loop."""
            execution = _execution(name, args, output)
            executions.append(execution)
            logger.info("interview tool=%s status=%s", name, execution.output_data.get("status"))

            # Os cinco dados chegaram válidos e o score já foi gravado em clientes.csv.
            # Volta ao crédito no mesmo turno. Se havia pedido de limite guardado, o sinal
            # "reanalyze_limit" faz o crédito reanalisar esse valor sem esperar nova fala.
            # Se o submit veio com invalid_value ou error, nada disto roda: o loop continua e
            # o modelo pede o dado de novo.
            if name == "submit_credit_interview" and execution.output_data.get("status") == "ok":
                # Perfil relido, já com o score novo. O score já foi gravado, então se a
                # releitura falhar o turno continua com o perfil anterior do estado.
                try:
                    fresh = clients.find_by_cpf(cpf)
                except DataRepositoryError:
                    logger.error("Falha ao reler o perfil do cliente apos a entrevista.")
                    fresh = None
                pending_amount = state.get("pending_limit_request")
                text = score_message(int(execution.output_data["score_credito"]))
                final, _check = execute_with_output_retry(
                    agent_name="interview",
                    initial_response=text,
                    state=state,
                    turn_tool_calls=executions,
                    retry_fn=None,
                )
                logger.info(
                    "submit_credit_interview score=%s", execution.output_data.get("score_credito")
                )
                return Command(
                    goto="credit",
                    update={
                        "active_agent": "credit",
                        "client_data": client_profile(fresh) if fresh is not None else client_data,
                        "pending_intent": REANALYZE_INTENT if pending_amount is not None else None,
                        "pending_limit_request": pending_amount,
                        "messages": [
                            assistant_message(
                                final,
                                [item.tool_name for item in executions],
                                _tool_results(executions),
                            )
                        ],
                    },
                )
            # Cliente desistiu da entrevista mas quer seguir no limite. Nada é gravado: o score
            # fica como está, o pedido pendente é preservado e não há sinal de reanálise.
            if name == "return_to_credit":
                logger.info("Handoff implicito: interview -> credit (entrevista cancelada)")
                final, _check = execute_with_output_retry(
                    agent_name="interview",
                    initial_response=INTERVIEW_CANCELLED,
                    state=state,
                    turn_tool_calls=executions,
                    retry_fn=None,
                )
                return Command(
                    goto="credit",
                    update={
                        "active_agent": "credit",
                        "pending_intent": None,
                        "pending_limit_request": state.get("pending_limit_request"),
                        "messages": [
                            assistant_message(
                                final,
                                [item.tool_name for item in executions],
                                _tool_results(executions),
                            )
                        ],
                    },
                )
            # Cliente quer encerrar o atendimento. Marca session_ended e leva o grafo ao fim,
            # sem gravar score.
            if name == "end_conversation":
                logger.info("Encerramento solicitado durante a entrevista de credito.")
                ended = build_end_command(
                    INTERVIEW_FAREWELL,
                    reason=str(args.get("reason") or "interview_cancelled"),
                )
                update = dict(ended.update or {})
                update["active_agent"] = "interview"
                update["messages"] = [
                    assistant_message(
                        INTERVIEW_FAREWELL,
                        [item.tool_name for item in executions],
                        _tool_results(executions),
                    )
                ]
                return Command(goto=END, update=update)
            return None

        # Loop ReAct, até MAX_INTERVIEW_STEPS voltas. Cada volta:
        #   - o modelo responde com texto (a próxima pergunta, fim do loop) ou com tool_calls;
        #   - cada tool é executada e o JSON volta ao modelo como ToolMessage;
        #   - submit ok, return_to_credit e end_conversation saem do loop via Command.
        for _step in range(MAX_INTERVIEW_STEPS):
            try:
                response = bound.invoke(conversation)
            except Exception:
                logger.exception("Falha ao consultar o modelo na entrevista.")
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
                    agent_label="entrevista",
                    failure_detail="Nao foi possivel executar a operacao.",
                )
                conversation.append(
                    ToolMessage(content=output, tool_call_id=str(call["id"]), name=name)
                )
                command = _consume(name, args, output)
                if command is not None:
                    return command

        # O modelo não escreveu nada (falha ou só tools sem efeito): frase de instabilidade.
        if not final_text:
            final_text = INTERVIEW_UNAVAILABLE
        # Saída da pergunta: guardrail de saída (com retry) e mensagem ao cliente.
        return _finish(final_text, _retry_turn)

    # Expostos para os evals lerem qual prompt e quais tools este nó usa.
    interview_node.system_prompt = INTERVIEW_SYSTEM_PROMPT  # type: ignore[attr-defined]
    interview_node.tool_schema = {  # type: ignore[attr-defined]
        "submit_credit_interview": "Calcula o score, grava clientes.csv e volta ao credito.",
        "return_to_credit": "Encerra a entrevista sem alterar o score e volta ao limite.",
        "end_conversation": json.dumps(
            {"action": "end_conversation", "reason": "interview_cancelled"}
        ),
    }
    return interview_node
