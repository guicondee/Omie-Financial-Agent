# SPEC-002: Agente de Câmbio (AwesomeAPI)

- **Fase de Execução:** Passo 2
- **ADRs Relacionados:** `ADR-001`, `ADR-004`, `ADR-007`
- **Dependências de Spec:** `SPEC-000`, `SPEC-001`, `SPEC-007`
- **Status:** Implementada (Passo 2 concluído em 2026-11-29 — `tests/unit/test_exchange_service.py`, `tests/integration/test_exchange_flow.py` e `evals/datasets/exchange.json`)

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

### 3.1. Serviço HTTP (`src/services/exchange_service.py`)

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

### 3.2. Tools Exclusivas do Agente de Câmbio (`src/agents/exchange_agent.py`)

1. `get_exchange_rate(currency: str = "USD") -> str`
   - Chama `ExchangeService.get_quote(currency)` e retorna JSON estruturado com os dados formatados ou erro controlado (`unsupported_currency` | `api_unavailable`).
2. `transfer_to_credit(reason: str) -> Command`
   - Permite handoff implícito caso o cliente, após consultar o câmbio, pergunte sobre limite de crédito ou aumento de limite.
3. `end_conversation(reason: str = "exchange_completed") -> Command`
   - Tool global de encerramento (quando o cliente encerrar ou confirmar que não precisa de mais nada).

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
  - Regra específica `OUT_EXCHANGE_TOOL_GROUNDING`: se a resposta citar cotação monetária (`R$ ...`), exige execução real de `get_exchange_rate` no turno atual; em violação aplica 1 retry corretivo ou fallback determinístico seguro.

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
  - *When* `ExchangeService.get_quote("euro")` executa,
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

O nó `exchange` identifica a moeda no histórico (padrão USD) e chama `ExchangeService.get_quote` antes de montar a resposta. A execução entra no guardrail de saída como `TurnToolExecution(tool_name="get_exchange_rate")`. Pedidos de encerramento e de crédito são decididos no código e viram `end_conversation` ou `Command(goto="credit")`, sem citar a troca para o cliente. Isso impede cotação inventada mesmo quando o LLM não está no caminho da resposta numérica.

## 9. Mapeamento de Arquivos e Testes

- **Código:** `src/services/exchange_service.py`, `src/agents/exchange_agent.py`, `src/agents/graph.py`.
- **Testes:** `tests/unit/test_exchange_service.py` (com `respx` mockando 200, 404, 503 e timeout), `tests/integration/test_exchange_flow.py`.
- **Evals:** `evals/datasets/exchange.json`.
