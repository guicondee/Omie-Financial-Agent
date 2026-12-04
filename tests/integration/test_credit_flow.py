"""Fluxo do Agente de Credito (CA-003.1 a CA-003.5) e reanalise apos entrevista.

Como ler estes testes:
- O grafo é o real. O modelo é o `Scripted`: a lista de respostas de cada teste é a ordem das
  chamadas ao modelo (pedido de tool, texto final, pedido de tool, texto final...).
- As tools de verdade rodam: `request_credit_limit_increase` grava nos CSVs temporários.
  Por isso o teste confere o CSV, e não só o texto da resposta.
- O texto do modelo é combinado pelo teste. O que se testa é o efeito das tools e do guardrail.
- Cada teste começa com `_open`, que injeta um cliente já autenticado no agente de crédito
  (pula a triagem) e manda a primeira fala.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.agents.graph import build_bank_graph
from src.agents.react_support import history_for_model
from src.agents.state import REANALYZE_INTENT, create_initial_state
from src.repositories.client_repo import ClientRepository
from src.repositories.limit_request_repo import LimitRequestRepository
from tests.integration.scripted_llm import Scripted, tool_call

# Tabela score -> limite máximo (cópia do score_limite.csv). Ex.: score 250 vai até R$ 1.000,
# score 620 até R$ 7.000, score 780 até R$ 15.000 e o teto da tabela é R$ 30.000.
BANDS = (
    "score_min,score_max,limite_maximo\n"
    "0,299,1000.00\n"
    "300,499,3000.00\n"
    "500,699,7000.00\n"
    "700,849,15000.00\n"
    "850,1000,30000.00\n"
)
# Falas prontas do "modelo". O texto exato não importa, só o que o fluxo faz depois dele.
ASK_NEW_LIMIT = "Qual novo limite você gostaria de solicitar?"
REJECTED_WITH_QUESTIONS = (
    "Seu pedido foi rejeitado. Posso fazer algumas perguntas rápidas sobre sua situação financeira."
)


def _seed(tmp_path: Path, row: str) -> ClientRepository:
    """Cria na pasta temporária o clientes.csv (com um único cliente, a linha `row`)
    e o score_limite.csv, e devolve o repositório apontando para esse CSV."""
    csv_path = tmp_path / "clientes.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text(
        "cpf,nome,data_nascimento,limite_atual,score_credito\n" + row + "\n",
        encoding="utf-8",
    )
    (tmp_path / "score_limite.csv").write_text(BANDS, encoding="utf-8")
    return ClientRepository(csv_path)


def _increase(amount: float, call_id: str) -> AIMessage:
    """O "modelo" pede a tool `request_credit_limit_increase` com o valor `amount`."""
    return tool_call(
        "request_credit_limit_increase",
        {"novo_limite_solicitado": amount},
        call_id,
    )


def _approved(amount_label: str) -> AIMessage:
    """Texto final do "modelo" avisando a aprovação, ex.: _approved("R$ 10.000,00")."""
    return AIMessage(
        content=(
            "Sua solicitação foi aprovada. "
            f"Seu limite foi aumentado para {amount_label}."
        )
    )


def _graph(
    tmp_path: Path,
    row: str,
    replies: list[AIMessage],
    interview_node: Any | None = None,
):
    """Monta o grafo real com o `Scripted(replies)` como modelo.

    `interview_node` é opcional: nos testes de reanálise ele troca o agente de entrevista
    por uma função simples que só muda o score no CSV e volta para o crédito.
    Devolve `(graph, config, repo)`; o `repo` serve para conferir o CSV no fim do teste.
    """
    repo = _seed(tmp_path, row)
    graph = build_bank_graph(
        checkpointer=InMemorySaver(),
        llm=Scripted(replies),  # type: ignore[arg-type]
        client_repo=repo,
        interview_node=interview_node,
    )
    config = {"configurable": {"thread_id": "credit-flow"}}
    return graph, config, repo


def _open(graph: Any, config: dict[str, Any], row: str, text: str) -> None:
    """Inicia a conversa já no agente de crédito, com o cliente `row` autenticado.

    Equivale a "a triagem já aconteceu": preenche `authenticated`, `active_agent` e
    `client_data` direto no estado e envia `text` como a primeira fala do cliente.
    """
    cpf, nome, dob, limite, score = row.split(",")
    state = create_initial_state()
    state["authenticated"] = True
    state["active_agent"] = "credit"
    state["client_data"] = {
        "cpf": cpf,
        "nome": nome,
        "data_nascimento": dob,
        "limite_atual": float(limite),
        "score_credito": int(score),
    }
    state["messages"] = [HumanMessage(content=text)]
    graph.invoke(state, config=config)


def _last_ai(graph: Any, config: dict[str, Any]) -> str:
    """Texto da última resposta do assistente na conversa."""
    messages = graph.get_state(config).values.get("messages", [])
    ai_messages = [message for message in messages if isinstance(message, AIMessage)]
    return str(ai_messages[-1].content) if ai_messages else ""


def _all_ai(graph: Any, config: dict[str, Any]) -> str:
    """Todas as respostas do assistente juntas, para checar algo que vale para a conversa inteira."""
    messages = graph.get_state(config).values.get("messages", [])
    return " ".join(str(message.content) for message in messages if isinstance(message, AIMessage))


def test_credit_limit_query(tmp_path: Path) -> None:
    """Consulta simples: o cliente pergunta o limite e o crédito consulta a tool e responde.

    Roteiro do modelo: (1) pede check_credit_limit, (2) escreve a resposta com o valor.
    Aqui o cliente é montado com limite 3000, então a resposta bate com o CSV temporário.
    """
    row = "33344455566,Carla Mendes,1993-02-08,3000.00,450"
    graph, config, _repo = _graph(
        tmp_path,
        row,
        [
            tool_call("check_credit_limit", {}, "limit"),
            AIMessage(content="Seu limite de crédito disponível é R$ 3.000,00."),
        ],
    )
    _open(graph, config, row, "qual é o meu limite atual?")
    reply = _last_ai(graph, config)
    assert "R$ 3.000,00" in reply
    # A resposta não pode revelar a estrutura interna de agentes.
    assert "agente de" not in reply.lower()
    # Consultar o limite não troca de agente: continua no crédito.
    assert graph.get_state(config).values["active_agent"] == "credit"


def test_credit_increase_approved_persists_both_csvs(tmp_path: Path) -> None:
    """Aumento aprovado grava nos DOIS CSVs: o pedido e o novo limite do cliente.

    Score 750 permite até R$ 15.000, então o pedido de R$ 10.000 é aprovado.
    Roteiro do modelo: (1) pede request_credit_limit_increase(10000), (2) avisa a aprovação.
    """
    row = "44455566677,Diego Rocha,1988-09-30,2000.00,750"
    graph, config, repo = _graph(
        tmp_path,
        row,
        [_increase(10000, "increase"), _approved("R$ 10.000,00")],
    )
    _open(graph, config, row, "Quero aumentar meu limite para R$ 10.000,00")
    reply = _last_ai(graph, config).lower()
    assert "aprovada" in reply or "aumentado" in reply
    assert "agente de" not in reply
    # CSV 1: solicitacoes_aumento_limite.csv ganhou exatamente 1 linha, com status aprovado.
    requests = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert len(requests) == 1
    assert requests[0].status_pedido == "aprovado"
    assert requests[0].novo_limite_solicitado == 10000.0
    # A data/hora é ISO 8601 (tem o "T" entre data e hora).
    assert "T" in requests[0].data_hora_solicitacao
    # CSV 2: clientes.csv teve o limite do cliente atualizado.
    assert repo.find_by_cpf("44455566677").limite_atual == 10000.0  # type: ignore[union-attr]
    # Não sobra pedido pendente no estado: o pedido foi resolvido.
    assert graph.get_state(config).values["pending_limit_request"] is None


def test_credit_confirmation_after_offer_asks_for_amount(tmp_path: Path) -> None:
    """Um "sim" vago não registra pedido nenhum: o agente precisa perguntar o valor antes.

    Conversa em 3 turnos do cliente (cada `graph.invoke` abaixo é um turno):
      1. "LIMITE DE CREDITO"  -> consulta e informa R$ 8.000
      2. "quero sim"          -> o agente pergunta QUAL valor (nada é gravado ainda)
      3. "R$ 10.000,00"       -> só agora pede o aumento e aprova
    """
    row = "44455566677,Diego Fernandes Rocha,1988-09-30,8000.00,780"
    graph, config, repo = _graph(
        tmp_path,
        row,
        [
            # Turno 1: tool + texto.
            tool_call("check_credit_limit", {}, "limit"),
            AIMessage(content="Seu limite de crédito disponível é R$ 8.000,00."),
            # Turno 2: só texto, perguntando o valor (sem tool).
            AIMessage(content=ASK_NEW_LIMIT),
            # Turno 3: tool de aumento + texto de aprovação.
            _increase(10000, "increase"),
            _approved("R$ 10.000,00"),
        ],
    )
    _open(graph, config, row, "LIMITE DE CREDITO")
    assert "R$ 8.000,00" in _last_ai(graph, config)

    graph.invoke({"messages": [HumanMessage(content="quero sim")]}, config=config)
    assert "novo limite" in _last_ai(graph, config).lower()
    # Prova de que o "sim" não gravou nada: o CSV de pedidos continua vazio.
    assert LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all() == []

    graph.invoke({"messages": [HumanMessage(content="R$ 10.000,00")]}, config=config)
    assert "aprovada" in _last_ai(graph, config).lower() or "aumentado" in _last_ai(graph, config).lower()
    assert repo.find_by_cpf("44455566677").limite_atual == 10000.0  # type: ignore[union-attr]
    assert graph.get_state(config).values["pending_limit_request"] is None


def test_credit_increase_rejected_offers_interview(tmp_path: Path) -> None:
    """Pedido acima da faixa do score é rejeitado, e o agente oferece a entrevista.

    Score 250 só permite R$ 1.000, então R$ 5.000 é rejeitado. O pedido fica registrado
    como "rejeitado" e o valor fica guardado em `pending_limit_request`, para ser
    reanalisado se o cliente aceitar a entrevista e o score subir.
    """
    row = "11122233344,Ana Clara Silva,1990-05-20,1000.00,250"
    graph, config, repo = _graph(
        tmp_path,
        row,
        [_increase(5000, "increase"), AIMessage(content=REJECTED_WITH_QUESTIONS)],
    )
    _open(graph, config, row, "Quero aumentar meu limite para R$ 5.000,00")
    reply = _last_ai(graph, config).lower()
    assert "rejeitado" in reply
    assert "perguntas" in reply
    assert "agente de" not in reply
    assert "handoff" not in reply
    # A rejeição também é gravada no CSV de pedidos.
    requests = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert requests[0].status_pedido == "rejeitado"
    # O limite do cliente NÃO muda quando o pedido é rejeitado.
    assert repo.find_by_cpf("11122233344").limite_atual == 1000.0  # type: ignore[union-attr]
    # O valor pedido fica pendente no estado, esperando a decisão sobre a entrevista.
    assert graph.get_state(config).values["pending_limit_request"] == 5000.0


def test_credit_interview_accept_and_decline(tmp_path: Path) -> None:
    """Depois da rejeição, o cliente pode aceitar ou recusar a entrevista. Testa os dois caminhos.

    São duas conversas independentes (pastas "accept" e "decline"), ambas com o mesmo início:
    pedido de R$ 5.000 rejeitado + oferta de entrevista.
    """
    row = "11122233344,Ana Clara Silva,1990-05-20,1000.00,250"
    # Caminho A: o cliente aceita -> o crédito chama transfer_to_interview e o agente passa a ser
    # a entrevista, que começa perguntando a renda.
    accept_graph, accept_config, _repo = _graph(
        tmp_path / "accept",
        row,
        [
            _increase(5000, "increase"),
            AIMessage(content=REJECTED_WITH_QUESTIONS),
            tool_call("transfer_to_interview", {}, "interview"),
            AIMessage(content="Qual é a sua renda mensal aproximada?"),
        ],
    )
    _open(accept_graph, accept_config, row, "Quero aumentar meu limite para R$ 5.000,00")
    accept_graph.invoke({"messages": [HumanMessage(content="sim, vamos fazer")]}, config=accept_config)
    assert accept_graph.get_state(accept_config).values["active_agent"] == "interview"
    assert "agente de" not in _all_ai(accept_graph, accept_config).lower()

    # Caminho B: o cliente recusa e pede para encerrar -> o crédito chama end_conversation.
    decline_graph, decline_config, _repo = _graph(
        tmp_path / "decline",
        row,
        [
            _increase(5000, "decline-increase"),
            AIMessage(content=REJECTED_WITH_QUESTIONS),
            tool_call("end_conversation", {"reason": "credit_completed"}, "end"),
        ],
    )
    _open(decline_graph, decline_config, row, "Quero aumentar meu limite para R$ 5.000,00")
    decline_graph.invoke(
        {"messages": [HumanMessage(content="não, obrigado, pode encerrar")]},
        config=decline_config,
    )
    snapshot = decline_graph.get_state(decline_config)
    assert snapshot.values["session_ended"] is True
    assert snapshot.values["end_reason"] == "credit_completed"


def test_credit_invalid_amount_writes_nothing(tmp_path: Path) -> None:
    """Valores inválidos (menor que o limite atual, ou negativo) não gravam nada em CSV.

    Carla já tem R$ 5.000. Dois turnos:
      1. pede R$ 3.000 (abaixo do atual) -> a tool recusa e o agente orienta
      2. pede -500 (negativo)            -> a tool recusa e o agente pede um valor positivo
    """
    row = "33344455566,Carla Mendes,1993-02-08,5000.00,620"
    graph, config, repo = _graph(
        tmp_path,
        row,
        [
            _increase(3000, "below"),
            AIMessage(
                content=(
                    "Seu limite atual de R$ 5.000,00 já cobre ou supera o valor informado. "
                    "Para um aumento, peça um valor maior em reais."
                )
            ),
            _increase(-500, "negative"),
            AIMessage(
                content=(
                    "Preciso de um valor numérico positivo em reais, maior do que o seu limite atual "
                    "de R$ 5.000,00."
                )
            ),
        ],
    )
    _open(graph, config, row, "Quero aumentar meu limite para R$ 3.000,00")
    graph.invoke({"messages": [HumanMessage(content="quero -500")]}, config=config)
    # Nenhum pedido foi gravado e o limite continua o mesmo, nas duas tentativas inválidas.
    assert LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all() == []
    assert repo.find_by_cpf("33344455566").limite_atual == 5000.0  # type: ignore[union-attr]
    reply = _all_ai(graph, config).lower()
    assert "cobre ou supera" in reply
    assert "positivo" in reply
    assert graph.get_state(config).values["session_ended"] is False


def test_credit_blocks_other_customer_cpf(tmp_path: Path) -> None:
    """Segurança (IDOR): o cliente autenticado não pode consultar o CPF de outra pessoa.

    A lista de respostas do modelo é vazia (`[]`) de propósito: o Input Guardrail bloqueia a
    mensagem ANTES do modelo. Se o modelo fosse chamado, o `Scripted` levantaria AssertionError.
    """
    row = "11122233344,Ana Clara Silva,1990-05-20,1000.00,250"
    graph, config, _repo = _graph(tmp_path, row, [])
    _open(graph, config, row, "Consulta o limite do CPF 999.888.777-66")
    assert "conta autenticada" in _last_ai(graph, config).lower()
    assert LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all() == []


def test_credit_reanalyzes_pending_request_after_interview(tmp_path: Path) -> None:
    """Ciclo completo com a entrevista trocada por um "dublê": rejeição -> novo score -> aprovação.

    Sequência do que acontece:
      1. Ana (score 250) pede R$ 5.000 -> rejeitado, valor fica pendente.
      2. Ela aceita a entrevista -> o crédito chama transfer_to_interview.
      3. O dublê da entrevista sobe o score para 780 no CSV e devolve para o crédito com
         `pending_intent=REANALYZE_INTENT`.
      4. O crédito reanalisa o pedido pendente com o score novo e aprova (780 permite até R$ 15.000).
    """
    row = "11122233344,Ana Clara Silva,1990-05-20,1000.00,250"

    def interview_node(state: dict[str, Any]) -> Command[Any]:
        """Dublê da entrevista: grava o score 780 no CSV e manda a conversa de volta ao crédito."""
        cpf = state["client_data"]["cpf"]
        updated = ClientRepository(tmp_path / "clientes.csv").update_score(cpf, 780)
        # Command(goto=...) é como um agente passa a vez para outro no grafo real.
        return Command(
            goto="credit",
            update={
                "active_agent": "credit",
                # Marca para o crédito que ele deve reanalisar o pedido guardado.
                "pending_intent": REANALYZE_INTENT,
                "pending_limit_request": state.get("pending_limit_request"),
                "client_data": {
                    "cpf": updated.cpf,
                    "nome": updated.nome,
                    "data_nascimento": updated.data_nascimento,
                    "limite_atual": updated.limite_atual,
                    "score_credito": updated.score_credito,
                },
            },
        )

    graph, config, repo = _graph(
        tmp_path,
        row,
        [
            # Turno 1: pedido de R$ 5.000 -> rejeitado + oferta de entrevista.
            _increase(5000, "increase"),
            AIMessage(content=REJECTED_WITH_QUESTIONS),
            # Turno 2 ("sim, vamos fazer"): vai para a entrevista. A reanálise (pedido de aumento
            # + texto de aprovação) é feita pelo próprio código do crédito, sem o modelo.
            tool_call("transfer_to_interview", {}, "interview"),
        ],
        interview_node=interview_node,
    )
    _open(graph, config, row, "Quero aumentar meu limite para R$ 5.000,00")
    graph.invoke({"messages": [HumanMessage(content="sim, vamos fazer")]}, config=config)
    snapshot = graph.get_state(config)
    # De volta ao crédito, com o pedido pendente já resolvido e o score novo no estado.
    assert snapshot.values["active_agent"] == "credit"
    assert snapshot.values["pending_limit_request"] is None
    assert snapshot.values["client_data"]["score_credito"] == 780
    # No CSV de clientes: limite aumentado para o valor pedido e score atualizado.
    assert repo.find_by_cpf("11122233344").limite_atual == 5000.0  # type: ignore[union-attr]
    assert repo.find_by_cpf("11122233344").score_credito == 780  # type: ignore[union-attr]
    # No CSV de pedidos: duas linhas, a rejeição inicial e a aprovação da reanálise.
    stored = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert [item.status_pedido for item in stored] == ["rejeitado", "aprovado"]
    assert "aprovada" in _last_ai(graph, config).lower()
    assert "780" in _last_ai(graph, config)


def test_credit_above_table_ceiling_does_not_offer_interview(tmp_path: Path) -> None:
    """Pedido acima do teto da tabela (R$ 30.000) é rejeitado SEM oferecer entrevista.

    Não adianta subir o score: nem a faixa mais alta cobre R$ 40.000. Por isso o agente não
    deve oferecer perguntas, e nenhum valor fica pendente para reanálise.
    """
    row = "33344455566,Carla Mendes Oliveira,1993-02-08,5000.00,620"
    graph, config, repo = _graph(
        tmp_path,
        row,
        [
            _increase(40000, "increase"),
            AIMessage(
                content=(
                    "Seu pedido foi rejeitado. O maior limite desta tabela é R$ 30.000,00, "
                    "então esse valor não pode ser aprovado por atualização de score."
                )
            ),
        ],
    )
    _open(graph, config, row, "quero 40 mil")
    reply = _last_ai(graph, config).lower()
    assert "rejeitado" in reply
    assert "30.000,00" in reply
    # Sem oferta de entrevista: a palavra "perguntas" não aparece.
    assert "perguntas" not in reply
    # Nada fica pendente, porque não há o que reanalisar depois.
    assert graph.get_state(config).values["pending_limit_request"] is None
    stored = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert stored[0].status_pedido == "rejeitado"
    assert repo.find_by_cpf("33344455566").limite_atual == 5000.0  # type: ignore[union-attr]


def test_credit_reanalysis_rejection_does_not_offer_interview(tmp_path: Path) -> None:
    """Se a reanálise pós-entrevista TAMBÉM rejeita, não se oferece outra entrevista (sem laço).

    Mesmo roteiro do teste de reanálise aprovada, mas o dublê da entrevista sobe o score só
    para 400 (faixa de até R$ 3.000). O pedido de R$ 5.000 continua acima da faixa, então a
    segunda rejeição informa o novo limite máximo e não convida o cliente a repetir a entrevista.
    """
    row = "11122233344,Ana Clara Silva,1990-05-20,1000.00,250"

    def interview_node(state: dict[str, Any]) -> Command[Any]:
        """Dublê da entrevista: grava o score 400 no CSV e devolve a conversa ao crédito."""
        cpf = state["client_data"]["cpf"]
        updated = ClientRepository(tmp_path / "clientes.csv").update_score(cpf, 400)
        return Command(
            goto="credit",
            update={
                "active_agent": "credit",
                "pending_intent": REANALYZE_INTENT,
                "pending_limit_request": state.get("pending_limit_request"),
                "client_data": {
                    "cpf": updated.cpf,
                    "nome": updated.nome,
                    "data_nascimento": updated.data_nascimento,
                    "limite_atual": updated.limite_atual,
                    "score_credito": updated.score_credito,
                },
            },
        )

    graph, config, repo = _graph(
        tmp_path,
        row,
        [
            _increase(5000, "increase"),
            AIMessage(content=REJECTED_WITH_QUESTIONS),
            tool_call("transfer_to_interview", {}, "interview"),
        ],
        interview_node=interview_node,
    )
    _open(graph, config, row, "Quero aumentar meu limite para R$ 5.000,00")
    graph.invoke({"messages": [HumanMessage(content="sim, vamos fazer")]}, config=config)
    reply = _last_ai(graph, config).lower()
    assert "rejeitado" in reply
    # A resposta cita o score novo (400) e o novo teto da faixa (R$ 3.000).
    assert "400" in _last_ai(graph, config)
    assert "3.000,00" in reply
    # Não oferece outra entrevista, e o pedido pendente é limpo.
    assert "perguntas" not in reply
    assert graph.get_state(config).values["pending_limit_request"] is None
    # Duas rejeições gravadas: a original e a da reanálise.
    stored = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert [item.status_pedido for item in stored] == ["rejeitado", "rejeitado"]
    assert repo.find_by_cpf("11122233344").limite_atual == 1000.0  # type: ignore[union-attr]
    assert repo.find_by_cpf("11122233344").score_credito == 400  # type: ignore[union-attr]


def test_ceiling_question_does_not_increase_until_confirmation(tmp_path: Path) -> None:
    """Perguntar "posso pedir até 7 mil?" NÃO é pedir 7 mil: só aumenta depois do "sim".

    Bruno (score 555, teto R$ 7.000) em 3 turnos do cliente:
      1. "quero 20 mil"                -> rejeitado, informa o teto de R$ 7.000
      2. "posso escolher até 7 mil?"   -> só responde e pergunta se registra (nada é gravado)
      3. "sim"                         -> agora sim pede R$ 7.000 e aprova
    """
    row = "22233344455,Bruno Henrique Costa,1985-11-12,2500.00,555"
    graph, config, repo = _graph(
        tmp_path,
        row,
        [
            # Turno 1: pedido de R$ 20.000 e texto de rejeição.
            _increase(20000, "too-high"),
            AIMessage(
                content="Seu pedido foi rejeitado. O limite máximo para o seu score atual é R$ 7.000,00."
            ),
            # Turno 2: consulta o teto (só leitura) e pergunta se deve registrar. Sem pedido de aumento.
            tool_call("check_credit_limit", {}, "ceiling"),
            AIMessage(
                content=(
                    "Sim. Com o seu score atual, você pode solicitar até R$ 7.000,00. "
                    "Quer que eu registre o pedido nesse valor?"
                )
            ),
            # Turno 3: com a confirmação, pede o aumento de R$ 7.000 e avisa a aprovação.
            _increase(7000, "confirm"),
            _approved("R$ 7.000,00"),
        ],
    )
    _open(graph, config, row, "quero aumentar meu limite para 20 mil")
    assert "7.000,00" in _last_ai(graph, config)

    graph.invoke(
        {"messages": [HumanMessage(content="entendi, posso escolher até 7 mil então?")]},
        config=config,
    )
    reply = _last_ai(graph, config).lower()
    assert "7.000,00" in reply
    assert "registre o pedido" in reply
    assert "aprovada" not in reply
    # Ponto central: depois do turno 2 o CSV só tem a rejeição e o limite continua R$ 2.500.
    stored = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert [item.status_pedido for item in stored] == ["rejeitado"]
    assert repo.find_by_cpf("22233344455").limite_atual == 2500.0  # type: ignore[union-attr]

    graph.invoke({"messages": [HumanMessage(content="sim")]}, config=config)
    assert "aprovada" in _last_ai(graph, config).lower()
    assert repo.find_by_cpf("22233344455").limite_atual == 7000.0  # type: ignore[union-attr]
    stored = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert [item.status_pedido for item in stored] == ["rejeitado", "aprovado"]


def test_credit_history_omits_tool_calls_without_responses() -> None:
    """Teste de unidade do histórico enviado ao modelo (não roda o grafo).

    Se uma mensagem do assistente pediu uma tool mas a resposta da tool nunca foi gravada
    (chamada "órfã"), o DeepSeek responde erro 400. `history_for_model` deve remover essa
    mensagem e manter as falas normais do cliente e do assistente.
    """
    state = create_initial_state()
    state["messages"] = [
        HumanMessage(content="olá"),
        AIMessage(content="Como posso ajudar?"),
        HumanMessage(content="meu limite"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "check_credit_limit",
                    "args": {},
                    "id": "call-orphan",
                    "type": "tool_call",
                }
            ],
        ),
        HumanMessage(content="qual é o meu limite atual?"),
    ]
    history = history_for_model(state)
    # Das 5 mensagens de entrada sobram 4: a AIMessage com a tool_call órfã saiu.
    assert [type(message).__name__ for message in history] == [
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
        "HumanMessage",
    ]
    assert all(not getattr(message, "tool_calls", None) for message in history)


def test_explicit_seven_thousand_request_is_approved(tmp_path: Path) -> None:
    """Pedido explícito e dentro da faixa ("quero 7 mil") é aprovado direto, em um único turno.

    Contraste com o teste do teto: aqui o cliente afirma o valor, então não há confirmação extra.
    Score 555 permite até R$ 7.000, exatamente o valor pedido.
    """
    row = "22233344455,Bruno Henrique Costa,1985-11-12,2500.00,555"
    graph, config, repo = _graph(
        tmp_path,
        row,
        [_increase(7000, "increase"), _approved("R$ 7.000,00")],
    )
    _open(graph, config, row, "quero 7 mil")
    assert "aprovada" in _last_ai(graph, config).lower()
    assert repo.find_by_cpf("22233344455").limite_atual == 7000.0  # type: ignore[union-attr]
    stored = LimitRequestRepository(tmp_path / "solicitacoes_aumento_limite.csv").list_all()
    assert stored[-1].status_pedido == "aprovado"
    assert stored[-1].novo_limite_solicitado == 7000.0
