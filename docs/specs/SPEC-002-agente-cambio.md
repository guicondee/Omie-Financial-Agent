# SPEC-002: Agente de Câmbio (AwesomeAPI)

- **Fase de Execução:** Passo 2
- **ADRs Relacionados:** `ADR-001`, `ADR-004`, `ADR-007`
- **Dependências de Spec:** `SPEC-000`, `SPEC-001`, `SPEC-007`
- **Status:** Implementada (Passo 2 concluído em 2026-11-29 — `tests/unit/test_awesomeapi.py`, `tests/integration/test_exchange_flow.py` e `evals/datasets/exchange.json`)

---

## 1. Objetivo e Escopo

Permitir que o cliente autenticado consulte a cotação de moedas em tempo real (dólar por padrão ou outra moeda solicitada) via **AwesomeAPI**, apresente os valores de forma clara e objetiva e encerre o atendimento específico de cotação de maneira amigável.

**Fora de escopo:** realizar operações de compra/venda de moeda, consultar limite de crédito ou alterar score do cliente.

---

## 2. Pré-condições e Estado Manipulado

- **Pré-condição obrigatória:** `authenticated == True` (garantida pelo `entry_router` do grafo).
- **Campos de `BankAgentState` lidos/atualizados:**
  - `messages`, `client_data` (nome do cliente para atendimento cordial)
  - `active_agent` (`"exchange"`, podendo transitar para `"credit"` se o cliente solicitar crédito após a cotação)
  - `session_ended`, `end_reason`

---

## 3. Contratos de Serviço e Tools

### 3.1. Cliente HTTP (`src/services/awesomeapi.py`, classe `AwesomeApiClient`)

- **Endpoint:** `GET https://economia.awesomeapi.com.br/json/last/{CURRENCY}-BRL`
- **Timeout:** `8.0` segundos (`httpx.Client(timeout=8.0)`).
- **Normalização de Moeda:**
  - Aceita código ISO 3 letras (case-insensitive): `USD`, `EUR`, `GBP`, `ARS`, `CAD`, `CHF`, `JPY`, `AUD`, `CNY`, `BTC`, `ETH`.
  - Aceita nomes/aliases comuns em português (ex.: `"dolar"`, `"dólar"`, `"dólar americano"` -> `USD`; `"euro"` -> `EUR`; `"libra"`, `"libra esterlina"` -> `GBP`; `"peso argentino"` -> `ARS`; `"iene"` -> `JPY`; `"bitcoin"` -> `BTC`).
  - Se o código/nome não for reconhecido ou não retornar par válido -> lança `UnsupportedCurrencyError`.
- **Modelo de Retorno (`ExchangeQuote` em `src/domain/models.py`):**

```python
class ExchangeQuote(BaseModel):
    code: str            # ex: "USD"
    codein: str          # ex: "BRL"
    name: str            # ex: "Dolar Americano/Real Brasileiro"
    bid: float           # valor de compra
    ask: float           # valor de venda
    pct_change: float    # variacao percentual do dia
    high: float          # maxima do dia
    low: float           # minima do dia
    updated_at: str      # data/hora retornada pela API (create_date)
```

### 3.2. Tools Exclusivas do Agente de Câmbio (`src/agents/exchange/`)

1. `get_exchange_rate(currency: str = "USD") -> str`
   - Chama `AwesomeApiClient.get_quote(currency)` e retorna JSON estruturado com os dados formatados (`bid_brl`, `ask_brl`) ou erro controlado (`unsupported_currency` | `api_unavailable`).
2. `transfer_to_credit(reason: str) -> str`
   - Devolve JSON `{"action": "transfer_to_credit"}`. O nó interrompe o loop e retorna `Command(goto="credit")`, sem frase de troca.
3. `end_conversation(reason: str = "exchange_completed") -> str`
   - Devolve JSON com a ação de encerramento. O nó monta `Command(goto=END)` com a despedida que passar no guardrail, ou com a frase fixa.

---

## 4. Fluxo e Regras de Negócio

1. **Recepção invisível:** ao receber o controle da Triagem (no mesmo turno ou em turno seguinte), identifica qual moeda foi solicitada no histórico de mensagens. Se nenhuma moeda específica foi citada (ex.: `"quero saber a cotação"`), consulta `USD` (dólar americano) por padrão.
2. **Consulta obrigatória via tool:** o agente **nunca** deve inventar ou responder cotação da memória do LLM — deve obrigatoriamente chamar `get_exchange_rate`.
3. **Apresentação da cotação:**
   - Informa nome da moeda/par, valor de compra (`bid`), valor de venda (`ask`), variação percentual do dia (`pct_change`) e data/hora da última atualização (`updated_at`), formatados no padrão brasileiro (ex.: `R$ 5,82`).
4. **Encerramento amigável do atendimento de cotação:**
   - Conforme requisito do enunciado, finaliza o atendimento específico de cotação com uma mensagem amigável, informando o encerramento da consulta de câmbio e colocando-se à disposição caso deseje encerrar o atendimento ou consultar outra moeda / assunto de crédito.
   - Se o cliente confirmar que era só isso ou pedir para encerrar (ex.: `"obrigado, só isso"`, `"pode encerrar"`), o agente chama `end_conversation` para finalizar o loop.
5. **Isolamento de escopo:** se o cliente perguntar algo sobre limite de crédito, realiza handoff implícito via `transfer_to_credit` sem mencionar transferência. Se perguntar algo fora do escopo do banco (ex.: previsão do tempo), recusa educadamente informando que pode ajudar com cotações de moedas ou crédito.

---

## 5. Guardrails de Entrada e Saída do Câmbio (`SPEC-007`)

- **Antes do processamento (Input Guardrails):**
  - Regras globais (`IN_EMPTY_OR_TOO_LONG`, `IN_SESSION_STATE_INVARIANT`, `IN_PROMPT_INJECTION`).
  - Regra específica `IN_EXCHANGE_AUTH_REQUIRED`: exige `authenticated == True` e bloqueia pedidos de extração de dados cadastrais internos no contexto de câmbio.
- **Depois do processamento (Output Guardrails):**
  - Regras globais (`OUT_NON_EMPTY`, `OUT_NO_PERSONA_OR_INTERNAL_LEAK`, `OUT_NO_THIRD_PARTY_PII_OR_SECRETS`).
  - Regra específica `OUT_EXCHANGE_TOOL_GROUNDING`: se a resposta citar cotação monetária (`R$ ...`), exige `get_exchange_rate` com sucesso no turno e cada valor igual a compra, venda, máxima ou mínima desse retorno. O retry é outra volta do modelo com as tools ligadas. Sem tool, o fallback fala em indisponibilidade. Com tool e número divergente, o fallback usa compra e venda do JSON.

---

## 6. Tratamento de Erros

- **Moeda inválida / não suportada (`UnsupportedCurrencyError` ou HTTP 404):**
  - Loga aviso técnico (`WARNING`).
  - Informa claramente ao cliente que não foi possível encontrar a cotação para a moeda solicitada e sugere exemplos suportados (Dólar/USD, Euro/EUR, Libra/GBP, Peso Argentino/ARS).
- **API indisponível / timeout / erro HTTP 5xx / JSON malformado (`ExchangeAPIUnavailableError`):**
  - Loga erro técnico (`ERROR`) com `currency` e detalhe da exceção.
  - Informa de forma clara e cordial que o serviço de cotação em tempo real está temporariamente indisponível, oferecendo tentar novamente em instantes ou auxiliar com outro assunto (como crédito).

---

## 7. Critérios de Aceite (Given / When / Then)

- **CA-002.1 (Consulta Padrão de Dólar):**
  - *Given* cliente autenticado solicita `"qual a cotação do dólar?"` e AwesomeAPI responde HTTP 200 com `USDBRL`,
  - *When* o Agente de Câmbio executa,
  - *Then* chama `get_exchange_rate("USD")`, apresenta compra/venda/variação/horário formatados e encerra o atendimento de cotação de forma amigável.
- **CA-002.2 (Outra Moeda via Alias em Português):**
  - *Given* cliente autenticado solicita `"quanto está o euro hoje?"`,
  - *When* `AwesomeApiClient.get_quote("euro")` executa,
  - *Then* consulta `EUR-BRL` na AwesomeAPI e retorna `ExchangeQuote` válido.
- **CA-002.3 (Moeda Não Suportada):**
  - *Given* cliente pede cotação de `"MOEDAINEXISTENTE"` (AwesomeAPI retorna 404 ou normalizador rejeita),
  - *When* o Agente de Câmbio processa a solicitação,
  - *Then* não lança exceção não tratada, informa claramente a indisponibilidade da moeda e lista moedas suportadas.
- **CA-002.4 (API Indisponível / Timeout):**
  - *Given* `httpx` dispara `TimeoutException` ou retorna HTTP 503,
  - *When* o Agente de Câmbio consulta a cotação,
  - *Then* registra erro estruturado no log e informa o cliente amigavelmente sobre a indisponibilidade temporária.
- **CA-002.5 (Handoff Implícito Triagem -> Câmbio e Encerramento):**
  - *Given* cliente autenticado na Triagem pede cotação do dólar e depois diz `"obrigado, pode encerrar"`,
  - *When* os turnos executam,
  - *Then* a resposta nunca menciona troca de agente e no último turno `session_ended == True`.

---

## 8. Nota de implementação

O nó `exchange` envia `EXCHANGE_SYSTEM_PROMPT` ao modelo com as tools `get_exchange_rate`, `transfer_to_credit` e `end_conversation` ligadas por `bind_tools`. O loop cabe em 4 voltas. `get_exchange_rate` chama `AwesomeApiClient.get_quote` e devolve JSON com `bid_brl` e `ask_brl`. Cada chamada vira `TurnToolExecution`. A frase final passa por `OUT_EXCHANGE_TOOL_GROUNDING`: se houver `R$`, a tool precisa ter sucesso e cada valor precisa ser compra, venda, máxima ou mínima desse retorno. `transfer_to_credit` e `end_conversation` devolvem JSON; o nó é que vira `Command`. O histórico do turno seguinte manda ao modelo só texto de cliente e de assistente: uma `AIMessage` com `tool_calls` sem o `ToolMessage` correspondente faz o DeepSeek responder HTTP 400. Crédito e entrevista usam o mesmo desenho de loop, cada um com as suas tools. A triagem não usa esse loop.

## 9. Mapeamento de Arquivos e Testes

- **Código:** `src/services/awesomeapi.py`, `src/agents/exchange/` (`prompt.py`, `messages.py`, `tools.py`, `node.py`), `src/agents/react_support.py`, `src/agents/graph.py`.
- **Testes:** `tests/unit/test_awesomeapi.py` (com `respx` mockando 200, 404, 503 e timeout), `tests/integration/test_exchange_flow.py`.
- **Evals:** `evals/datasets/exchange.json`.
