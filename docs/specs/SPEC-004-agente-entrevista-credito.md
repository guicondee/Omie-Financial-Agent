# SPEC-004: Agente de Entrevista de Crédito

- **Fase de Execução:** Passo 4
- **ADRs Relacionados:** `ADR-001`, `ADR-002`, `ADR-007`
- **Dependências de Spec:** `SPEC-000`, `SPEC-001`, `SPEC-003`, `SPEC-007`
- **Status:** Implementada (Passo 4 concluído em 2026-11-30 — `tests/unit/test_scoring.py`, `tests/integration/test_credit_interview_loop.py`, `evals/datasets/interview.json` e `evals/datasets/e2e_handoffs.json`)

---

## 1. Objetivo e Escopo

Conduzir uma entrevista conversacional estruturada com o cliente autenticado para coletar 5 dados financeiros, recalcular deterministicamente seu score de crédito (escala `0` a `1000`), atualizar o novo score em `data/clientes.csv` e redirecionar implicitamente o cliente de volta ao **Agente de Crédito** para nova análise.

**Fora de escopo:** aprovar ou rejeitar solicitações de aumento de limite diretamente, consultar cotação de moedas ou realizar autenticação.

---

## 2. Pré-condições e Estado Manipulado

- **Pré-condição obrigatória:** `authenticated == True` e `client_data` preenchido.
- **Campos de `BankAgentState` lidos/atualizados:**
  - `messages`, `client_data` (atualizado com o novo `score_credito`)
  - `pending_limit_request` (preservado intacto para reanálise ao retornar ao Agente de Crédito)
  - `active_agent` (`"interview"` -> retorna para `"credit"` ao finalizar)
  - `session_ended`, `end_reason`

---

## 3. Contratos de Domínio, Fórmula de Score e Tools

### 3.1. Modelo de Entrada (`CreditInterviewData` em `src/domain/models.py`)

```python
class CreditInterviewData(BaseModel):
    renda_mensal: float = Field(ge=0.0)
    tipo_emprego: Literal["formal", "autônomo", "desempregado"]
    despesas_fixas: float = Field(ge=0.0)
    num_dependentes: int = Field(ge=0)
    tem_dividas: Literal["sim", "não"]
```

### 3.2. Fórmula Determinística de Score (`src/domain/scoring.py`)

O cálculo é executado exclusivamente em Python pela função `calculate_credit_score(data: CreditInterviewData) -> int` — o LLM nunca calcula o score manualmente.

- **Pesos oficiais (baseados no enunciado):**
  - `PESO_RENDA = 30`
  - `PESO_EMPREGO = {"formal": 300, "autônomo": 200, "desempregado": 0}`
  - `PESO_DEPENDENTES = {0: 100, 1: 80, 2: 60, "3+": 30}`
  - `PESO_DIVIDAS = {"sim": -100, "não": 100}`
- **Regra de bucket de dependentes:**
  - `0 -> 0`, `1 -> 1`, `2 -> 2`, `>= 3 -> "3+"`
- **Fórmula com clamp obrigatório `0..1000`:**

```python
raw_score = (
    (data.renda_mensal / (data.despesas_fixas + 1.0)) * PESO_RENDA
    + PESO_EMPREGO[data.tipo_emprego]
    + PESO_DEPENDENTES[dep_key]
    + PESO_DIVIDAS[data.tem_dividas]
)
final_score = max(0, min(1000, int(round(raw_score))))
```

- **Normalização de sinônimos antes da validação:**
  - `tipo_emprego`: aceita `"clt"`, `"carteira assinada"`, `"empregado"` -> `"formal"`; `"autonomo"`, `"mei"`, `"freelancer"`, `"conta própria"` -> `"autônomo"`; `"sem emprego"`, `"desempregado"` -> `"desempregado"`.
  - `tem_dividas`: aceita `"s"`, `"sim"`, `"tenho"`, `"possuo"` -> `"sim"`; `"n"`, `"nao"`, `"não"`, `"nenhuma"` -> `"não"`.

### 3.3. Tools Exclusivas do Agente de Entrevista (`src/agents/interview_agent.py`)

1. `submit_credit_interview(renda_mensal: float, tipo_emprego: str, despesas_fixas: float, num_dependentes: int, tem_dividas: str) -> Command`
   - Normaliza e valida os 5 campos via `CreditInterviewData`.
   - Calcula o novo score com `calculate_credit_score`.
   - Persiste o novo score em `data/clientes.csv` via `ClientRepository.update_score(cpf, new_score)`.
   - Retorna `Command(goto="credit", update={"active_agent": "credit", "client_data": updated_profile, "pending_intent": "reanalyze_limit", "pending_limit_request": <valor preservado>, "messages": [...]})` para que o **Agente de Crédito** já assuma no mesmo turno. O sinal `pending_intent="reanalyze_limit"` (definido na `SPEC-003`) faz o Crédito informar o novo score e reanalisar o pedido pendente, sem reinterpretar a última resposta da entrevista como um novo limite.
2. `cancel_interview_to_credit() -> Command`
   - Caso o cliente desista da entrevista no meio, mas queira continuar falando sobre crédito.
3. `end_conversation(reason: str = "interview_cancelled") -> Command`
   - Tool global de encerramento caso o cliente peça para sair durante a entrevista.

---

## 4. Fluxo e Regras de Negócio

1. **Coleta conversacional natural e estruturada:**
   - O agente conduz as 5 perguntas de forma clara, preferencialmente uma ou duas por turno para manter a conversa fluida e objetiva:
     1. Renda mensal aproximada (em reais).
     2. Tipo de emprego (`formal`, `autônomo` ou `desempregado`).
     3. Despesas fixas mensais aproximadas (em reais).
     4. Número de dependentes financeiros.
     5. Existência de dívidas ativas (`sim` ou `não`).
   - Se o cliente responder vários itens em uma única mensagem, o agente aproveita os dados já informados e pergunta apenas os faltantes, evitando repetições.
2. **Validação antes da submissão:**
   - Só chama `submit_credit_interview` quando todos os 5 dados tiverem sido coletados e forem válidos (sem valores negativos para renda, despesas ou dependentes).
3. **Atualização e retorno implícito:**
   - Após atualizar `clientes.csv`, transfere silenciosamente para `credit` via `Command(goto="credit", ...)` sem dizer "vou te redirecionar para o Agente de Crédito".
   - O cliente recebe diretamente a confirmação de que seu perfil/score foi atualizado seguida da nova análise do limite solicitado.

---

## 5. Guardrails de Entrada e Saída da Entrevista (`SPEC-007`)

- **Antes do processamento (Input Guardrails):**
  - Regras globais (`IN_EMPTY_OR_TOO_LONG`, `IN_SESSION_STATE_INVARIANT`, `IN_PROMPT_INJECTION`).
  - Regra específica `IN_INTERVIEW_AUTH_REQUIRED`: exige `authenticated == True` e `client_data` carregado, bloqueando tentativas de alterar score de CPF de terceiros (anti-IDOR; CPF sempre injetado do estado autenticado).
- **Depois do processamento (Output Guardrails):**
  - Regras globais (`OUT_NON_EMPTY`, `OUT_NO_PERSONA_OR_INTERNAL_LEAK`, `OUT_NO_THIRD_PARTY_PII_OR_SECRETS`).
  - Regra específica `OUT_INTERVIEW_TOOL_GROUNDING`: se a resposta informar um novo score calculado, exige execução real de `submit_credit_interview` no turno atual (impedindo cálculo de cabeça pelo LLM); em violação aplica 1 retry corretivo ou fallback seguro.

---

## 6. Tratamento de Erros

- **Valores inválidos informados pelo cliente** (ex.: renda negativa, número de dependentes `"muitos"` ou tipo de emprego ambíguo):
  - A validação Pydantic rejeita a submissão e o agente solicita de forma educada apenas o campo que precisa de esclarecimento.
- **Falha ao atualizar `data/clientes.csv` (`DataRepositoryError`):**
  - Registra log `ERROR`, não altera o `active_agent` indevidamente e informa ao cliente sobre a instabilidade temporária ao salvar os dados, oferecendo tentar novamente ou encerrar.

---

## 7. Critérios de Aceite (Given / When / Then)

- **CA-004.1 (Cálculo Exato da Fórmula de Score):**
  - *Given* `renda_mensal=6000`, `despesas_fixas=2000`, `tipo_emprego="formal"`, `num_dependentes=1`, `tem_dividas="não"`,
  - *When* `calculate_credit_score` é executada,
  - *Then* retorna `round((6000 / 2001) * 30 + 300 + 80 + 100) = 570`.
- **CA-004.2 (Clamp Superior e Inferior `0..1000`):**
  - *Given* `renda_mensal=50000`, `despesas_fixas=0`, `tipo_emprego="formal"`, `num_dependentes=0`, `tem_dividas="não"`,
  - *When* `calculate_credit_score` é executada,
  - *Then* retorna exatamente `1000` (clamped).
  - *Given* `renda_mensal=0`, `despesas_fixas=1000`, `tipo_emprego="desempregado"`, `num_dependentes=4`, `tem_dividas="sim"`,
  - *When* `calculate_credit_score` é executada,
  - *Then* retorna exatamente `0` (clamped, não negativo).
- **CA-004.3 (Persistência em `clientes.csv` + Retorno Implícito para Reanálise):**
  - *Given* cliente com `score_credito = 250` e `pending_limit_request = 5000.0` cuja solicitação anterior foi rejeitada,
  - *When* completa a entrevista com dados que elevam seu score para `650` (faixa até `R$ 7.000,00`),
  - *Then* `clientes.csv` é atualizado para `score_credito = 650`, o grafo transita automaticamente para `credit`, uma nova linha `"aprovado"` é registrada em `solicitacoes_aumento_limite.csv` e `limite_atual` passa para `5000.00`.
- **CA-004.4 (Encerramento Durante a Entrevista):**
  - *Given* entrevista em andamento após 2 respostas,
  - *When* o cliente digita `"desisto, pode encerrar"`,
  - *Then* `clientes.csv` não é alterado, `session_ended == True` e o atendimento encerra educadamente.

---

## 8. Nota de implementação

O nó `interview` reconstrói as respostas a partir das mensagens do cliente e só chama `submit_credit_interview` com os cinco campos válidos. O score sai de `calculate_credit_score`. O CPF vem de `client_data`. Renda e despesas aceitam a mesma escala falada do crédito ("10 mil", "2,5 mil"). Dependentes continuam inteiros, sem essa multiplicação. No retorno, o `Command(goto="credit")` grava `pending_intent="reanalyze_limit"` quando existe `pending_limit_request`, e o Crédito reanalisa no mesmo turno. "Desisto, pode encerrar" encerra com `end_reason="interview_cancelled"` sem gravar score novo.

## 9. Mapeamento de Arquivos e Testes

- **Código:** `src/domain/scoring.py`, `src/domain/money.py`, `src/agents/interview_agent.py`.
- **Testes:** `tests/unit/test_scoring.py` (cobrindo todos os pesos, buckets `0/1/2/3+`, normalização de sinônimos e clamps `0` e `1000`), `tests/unit/test_interview_amounts.py` (renda "10 mil" e dependentes inteiros), `tests/integration/test_credit_interview_loop.py` (ciclo completo rejeição -> entrevista -> reanálise -> aprovação).
- **Evals:** `evals/datasets/interview.json` e `evals/datasets/e2e_handoffs.json`. O runner continua no Passo 5.
