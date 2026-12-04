"""Modelo de teste que devolve as respostas na ordem, sem interpretar o texto.

Por que existe: os testes de integração rodam o grafo real, mas sem chamar DeepSeek nem Gemini.
Em vez de um modelo de verdade, o teste entrega uma lista de respostas prontas e o grafo as
consome uma por uma, na ordem em que o código chama o modelo.

Exemplo de leitura (consulta de limite no crédito):
    1ª chamada do modelo -> tool_call("check_credit_limit")   (o modelo "decide" consultar)
    2ª chamada do modelo -> AIMessage("Seu limite é R$ ...")  (o modelo "escreve" a resposta)
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage


class Scripted:
    """Cada invoke tira a próxima AIMessage da lista.

    A ordem da lista é a ordem das chamadas ao modelo dentro do grafo. Quando o código chama
    o modelo mais vezes do que o teste previu, falha com AssertionError, o que denuncia um
    laço ReAct ou um retry de guardrail que o teste não esperava.
    """

    def __init__(self, replies: list[AIMessage]) -> None:
        # Copia a lista para o teste poder reaproveitar a original sem efeito colateral.
        self.replies = list(replies)

    def bind_tools(self, _tools: list[Any]) -> Scripted:
        """O nó chama bind_tools para ligar as tools. Aqui devolve o próprio objeto."""
        return self

    def invoke(self, _messages: list[Any]) -> AIMessage:
        """Ignora o prompt recebido e devolve a próxima resposta da fila."""
        if not self.replies:
            raise AssertionError("O teste não deixou resposta para esta chamada do modelo.")
        return self.replies.pop(0)


def tool_call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    """Mensagem do modelo pedindo uma tool.

    `call_id` é só um identificador do pedido. Ele precisa existir porque o LangChain casa
    o pedido com a resposta da tool pelo id, mas o valor em si não importa no teste.
    """
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )
