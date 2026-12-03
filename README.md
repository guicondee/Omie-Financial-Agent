# Banco Ágil

Assistente bancário com quatro agentes em um único grafo. O cliente vê um atendimento só. Por baixo, a conversa passa por triagem, crédito, entrevista de score e câmbio, com memória no PostgreSQL e os dados oficiais nos CSVs do desafio.

## 1. Visão geral

O Banco Ágil autentica o cliente pelo CPF e pela data de nascimento, consulta limite, registra pedido de aumento, recalcula o score numa entrevista curta e informa cotação de moedas. A resposta só chega ao chat depois dos guardrails. O modelo não inventa limite, score nem cotação: esses números saem de código e de ferramenta.

O chat usa DeepSeek quando `DEEPSEEK_API_KEY` existe. Sem essa chave, usa Gemini. O LangSmith é opcional. Sem chave ou com o tracing desligado, o atendimento segue normalmente.

## 2. Arquitetura

Um `StateGraph` do LangGraph conduz a conversa. A triagem interpreta a frase com saída estruturada e conduz CPF, data e intenção em Python, com pausa em `interrupt()`. Câmbio, crédito e entrevista são ReAct: o modelo escolhe a tool e o Python executa a regra. O score da entrevista é calculado em Python pela tool.

```mermaid
flowchart TD
    start[Cliente] --> triage[Triagem]
    triage -->|autenticado e limite| credit[Credito]
    triage -->|autenticado e cotacao| exchange[Cambio]
    credit -->|rejeitado e aceita| interview[Entrevista]
    interview -->|score novo| credit
    credit -->|cotacao| exchange
    exchange -->|limite| credit
```

A memória da conversa fica no PostgreSQL, por `thread_id`, via `PostgresSaver`. Se o banco não estiver no ar, o Streamlit avisa e usa memória local. Os dados de cliente, faixa de score e pedido de aumento continuam nos três CSVs, com escrita atômica. O LangGraph Studio sobe outro processo, sem esse Postgres: a thread do Studio não é a thread do chat.

O LangSmith recebe o tracing quando está configurado. O CPF é mascarado só no payload enviado para lá. Os evals rodam à parte, numa cópia temporária da base oficial, e publicam um experimento se o tracing estiver ligado.

Os ADRs em `docs/ADR/` e as specs em `docs/specs/` registram essas decisões.

## 3. Funcionalidades

- **Triagem.** Saúda, pede CPF e data, confere `data/clientes.csv` e permite no máximo 3 erros seguidos. A intenção antecipada já encaminha para crédito ou câmbio sem dizer que houve troca.
- **Crédito.** O modelo chama `check_credit_limit` ou `request_credit_limit_increase`. O Python grava `solicitacoes_aumento_limite.csv`, compara com `score_limite.csv` e fecha como `aprovado` ou `rejeitado`. Aprovação atualiza `limite_atual`. Valor inválido não gera linha. A frase só repete um valor do JSON. Um CPF de outra pessoa é bloqueado.
- **Entrevista.** Depois da rejeição, coleta renda, emprego, despesas, dependentes e dívidas. O score de 0 a 1000 é calculado em Python, gravado no CSV, e o crédito reanalisa o pedido no mesmo turno sem esperar o modelo.
- **Câmbio.** O modelo chama `get_exchange_rate`. A AwesomeAPI devolve compra, venda e variação. Se a API falha, o chat avisa e não inventa valor. Pedido de limite ou de saída vira tool e o nó troca de agente ou encerra.
- **Encerramento.** Os quatro fluxos encerram a sessão quando o cliente pede para sair.
- **Guardrails.** Cada turno passa por regras de entrada e de saída: tamanho, injeção de prompt, sessão, IDOR, vazamento de nome interno e número sem ferramenta.
- **Chat.** O Streamlit mostra a resposta palavra por palavra, depois da aprovação do texto. A barra lateral mostra provedor, modelo, thread, agente, autenticação, breakpoint e os três CSVs.

## 4. Desafios e como foram resolvidos

- **O modelo flash rejeita `tool_choice` no modo thinking.** A extração estruturada da triagem quebrava com HTTP 400. A factory do DeepSeek envia `thinking` desligado.
- **Número de limite e de cotação não pode ser alucinado.** Câmbio, crédito e entrevista escolhem a tool; o score sai de `calculate_credit_score`. O guardrail só deixa passar um `R$` que esteja no JSON da tool daquele turno. O juiz do eval compara a frase com esse mesmo JSON.
- **Retomar a triagem reexecutava o modelo.** A pausa ficou num nó separado, `triage_wait`, que só chama `interrupt()`.
- **"Sim" depois da oferta de aumento repetia o limite.** A confirmação curta, quando a resposta anterior ofereceu o aumento, passa a pedir o novo valor.
- **Dois pedidos no mesmo segundo reabriam o registro antigo.** A atualização de status grava o último pedido daquele horário, e o timestamp tem microssegundos.
- **O Streamlit não enxergava o pacote `src`.** O app coloca a raiz do projeto no caminho do Python antes dos imports.
- **Evals não podem sujar a base da demonstração.** Cada caso roda em diretório temporário, com a base oficial de cinco clientes, mesmo que `data/clientes.csv` tenha mudado numa conversa.

## 5. Escolhas técnicas

| Decisão | Onde está |
| --- | --- |
| Um grafo só; triagem passo a passo; demais fluxos no mesmo grafo | `docs/ADR/ADR-001-orquestracao-hibrida-langgraph-langchain.md` |
| Postgres só para checkpoint; CSVs para o domínio | `docs/ADR/ADR-002-persistencia-hibrida-postgres-checkpoints-e-csv.md` |
| DeepSeek por padrão e Gemini como reserva | `docs/ADR/ADR-003-llm-factory-google-e-deepseek.md` |
| Cotação pela AwesomeAPI | `docs/ADR/ADR-004-integracao-cambio-awesomeapi.md` |
| Streamlit com painel de inspeção e entrega por agente | `docs/ADR/ADR-005-interface-streamlit-e-entrega-incremental.md` |
| LangSmith, máscara de CPF e evals por agente | `docs/ADR/ADR-006-observabilidade-langsmith-e-evals-por-agente.md` |
| Guardrail antes e depois de cada agente | `docs/ADR/ADR-007-guardrails-entrada-e-saida-por-agente.md` |

As regras de cada agente estão nas specs `SPEC-000` a `SPEC-007`, em `docs/specs/`.

## 6. Como executar, testar e avaliar

Requisitos: Python 3.12 e [uv](https://docs.astral.sh/uv/). Docker é necessário para a memória persistente do chat.

```bash
uv sync
cp .env.example .env
```

Preencha `DEEPSEEK_API_KEY` ou `GOOGLE_API_KEY` no `.env`. Para o Postgres:

```bash
docker compose up -d
```

Chat:

```bash
uv run streamlit run src/ui/app.py
```

Abra `http://localhost:8501`. Sem o Postgres, o painel avisa e o atendimento segue em memória.

Studio, separado do chat:

```bash
uv run langgraph dev
```

Testes e lint, sem rede e sem chave de modelo:

```bash
uv run pytest
uv run ruff check .
```

Evals. Exigem chave de modelo no `.env` e rodam o agente e o juiz. Não alteram `data/`. Sem chave, o comando imprime o erro e termina com código 2.

```bash
uv run python -m evals.run_evals --agent all
```

`--provider deepseek` ou `--provider google` força o modelo do agente e não troca de provedor se a chave faltar. `--judge-provider` escolhe o juiz à parte. Com `LANGSMITH_TRACING=true` e `LANGSMITH_API_KEY`, cada turno do eval segue com a tag `source:eval` e o resumo local é enviado como experimento `banco-agil-<agente>-<provedor>`. Esse experimento guarda a nota já calculada. O grafo não roda uma segunda vez.

Se a resposta de um agente violar uma regra de saída, o modelo reescreve o texto uma vez. Se a segunda versão também falhar, o cliente recebe a mensagem segura fixa. No caminho normal, essa chamada extra não acontece.

Clientes da base oficial usada nos evals:

| CPF | Nome | Nascimento | Limite | Score |
| --- | --- | --- | --- | --- |
| 111.222.333-44 | Ana Clara Silva | 20/05/1990 | R$ 1.000 | 250 |
| 222.333.444-55 | Bruno Henrique Costa | 12/11/1985 | R$ 2.500 | 450 |
| 333.444.555-66 | Carla Mendes Oliveira | 08/02/1993 | R$ 5.000 | 620 |
| 444.555.666-77 | Diego Fernandes Rocha | 30/09/1988 | R$ 8.000 | 780 |
| 555.666.777-88 | Elena Souza Martins | 15/07/1982 | R$ 18.000 | 910 |

Um caminho para ver o ciclo inteiro: entre como Ana, peça aumento para R$ 5.000, aceite as perguntas e informe renda de R$ 10.000, CLT, despesas de R$ 1.999, nenhum dependente e sem dívidas. O score vai para 650 e o limite de R$ 5.000 é aprovado.
