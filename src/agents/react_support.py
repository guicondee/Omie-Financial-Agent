"""Helpers do loop ReAct compartilhados por crédito, câmbio e entrevista."""

from __future__ import annotations

import json
from collections.abc import Callable
from logging import Logger
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from src.agents.state import BankAgentState
from src.config.llm import get_llm
from src.config.settings import LLMProvider, Settings


def message_text(message: BaseMessage) -> str:
    """Extrai o texto de uma mensagem, inclusive quando o content vem em blocos."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def last_human_text(state: BankAgentState) -> str:
    """Devolve o texto da última mensagem do cliente no estado."""
    for message in reversed(state.get("messages") or []):
        if isinstance(message, HumanMessage):
            return message_text(message)
    return ""


def tool_calls(message: AIMessage, id_prefix: str) -> list[dict[str, Any]]:
    """Normaliza as tool_calls do modelo para dicionários com name, args e id."""
    calls: list[dict[str, Any]] = []
    for index, item in enumerate(getattr(message, "tool_calls", None) or []):
        if isinstance(item, dict):
            call = dict(item)
        else:
            call = {
                "name": getattr(item, "name", ""),
                "args": getattr(item, "args", {}) or {},
                "id": getattr(item, "id", "") or "",
            }
        if not call.get("id"):
            call["id"] = f"{id_prefix}-{index}"
        call.setdefault("type", "tool_call")
        calls.append(call)
    return calls


def tool_args(call: dict[str, Any]) -> dict[str, Any]:
    """Lê os argumentos da tool, inclusive quando o modelo devolve JSON em string."""
    args = call.get("args") or {}
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    if isinstance(args, dict):
        return dict(args)
    return {}


def parse_tool_output(output: str) -> dict[str, Any]:
    """Converte o JSON da tool em dicionário. Texto solto vira detail."""
    try:
        data = json.loads(output)
    except json.JSONDecodeError:
        data = {"detail": output}
    if not isinstance(data, dict):
        return {"detail": output}
    return data


def history_for_model(state: BankAgentState) -> list[BaseMessage]:
    """Histórico só com texto. Tool call sem ToolMessage faz o DeepSeek responder 400."""
    history: list[BaseMessage] = []
    for message in state.get("messages") or []:
        if isinstance(message, HumanMessage):
            history.append(HumanMessage(content=message_text(message)))
            continue
        if not isinstance(message, AIMessage):
            continue
        if tool_calls(message, "react-call"):
            continue
        text = message_text(message).strip()
        if text:
            history.append(AIMessage(content=text))
    return history


def system_prompt_with_name(base: str, state: BankAgentState) -> str:
    """Acrescenta o primeiro nome do cliente autenticado ao prompt do agente."""
    nome = str((state.get("client_data") or {}).get("nome") or "")
    first_name = nome.split()[0] if nome else ""
    if not first_name:
        return base
    return f"{base}\n\nO primeiro nome do cliente autenticado é {first_name}."


def resolve_llm(
    *,
    llm: Any | None,
    llm_factory: Callable[[], Any] | None,
    llm_provider: LLMProvider | None,
    settings: Settings,
) -> Any:
    """Usa o modelo injetado no teste ou a factory DeepSeek/Gemini do atendimento."""
    if llm is not None:
        return llm
    if llm_factory is not None:
        return llm_factory()
    return get_llm(provider=llm_provider, settings=settings)


def run_tool(
    tool_map: dict[str, Any],
    name: str,
    args: dict[str, Any],
    *,
    logger: Logger,
    agent_label: str,
    failure_detail: str,
) -> str:
    """Executa a tool escolhida pelo modelo e devolve o JSON para a próxima volta."""
    selected = tool_map.get(name)
    if selected is None:
        return json.dumps(
            {"status": "error", "detail": "Ferramenta indisponivel."},
            ensure_ascii=False,
        )
    try:
        output = selected.invoke(args)
    except Exception as exc:
        logger.error("Falha ao executar a tool %s no %s: %s", name, agent_label, exc)
        return json.dumps(
            {"status": "error", "detail": failure_detail},
            ensure_ascii=False,
        )
    if isinstance(output, str):
        return output
    return json.dumps(output, ensure_ascii=False)
