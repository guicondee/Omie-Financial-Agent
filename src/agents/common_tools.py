"""Ferramenta global de encerramento e utilitarios compartilhados entre agentes."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import END
from langgraph.types import Command


@tool
def end_conversation(reason: str = "user_requested") -> str:
    """Encerra o atendimento atual quando o cliente solicita sair ou conclui sua demanda."""
    return json.dumps(
        {
            "action": "end_conversation",
            "session_ended": True,
            "reason": reason,
        },
        ensure_ascii=False,
    )


def assistant_message(
    content: str,
    tool_names: list[str] | None = None,
    tool_results: list[dict[str, Any]] | None = None,
) -> AIMessage:
    """Mensagem ao cliente com o nome e o retorno das tools, para os evals e o juiz."""
    metadata: dict[str, Any] = {}
    if tool_names:
        metadata["tool_names"] = list(tool_names)
    if tool_results:
        metadata["tool_results"] = list(tool_results)
    return AIMessage(content=content, response_metadata=metadata)


def build_end_command(farewell_message: str, reason: str = "user_requested") -> Command[Any]:
    """Cria Command padronizado para encerrar o grafo com mensagem de despedida."""
    return Command(
        goto=END,
        update={
            "messages": [assistant_message(farewell_message, ["end_conversation"])],
            "session_ended": True,
            "end_reason": reason,
        },
    )
