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


def build_end_command(farewell_message: str, reason: str = "user_requested") -> Command[Any]:
    """Cria Command padronizado para encerrar o grafo com mensagem de despedida."""
    return Command(
        goto=END,
        update={
            "messages": [AIMessage(content=farewell_message)],
            "session_ended": True,
            "end_reason": reason,
        },
    )
