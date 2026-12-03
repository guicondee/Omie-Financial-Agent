"""Modelo de teste que devolve as respostas na ordem, sem interpretar o texto."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage


class Scripted:
    """Cada invoke tira a próxima AIMessage da lista."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self.replies = list(replies)

    def bind_tools(self, _tools: list[Any]) -> Scripted:
        return self

    def invoke(self, _messages: list[Any]) -> AIMessage:
        if not self.replies:
            raise AssertionError("O teste não deixou resposta para esta chamada do modelo.")
        return self.replies.pop(0)


def tool_call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    """Mensagem do modelo pedindo uma tool."""
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )
