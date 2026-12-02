# SPEC-004: Agente de Entrevista de Crédito

- **Fase de Execução:** Passo 4
- **ADRs Relacionados:** `ADR-001`, `ADR-002`, `ADR-007`
- **Dependências de Spec:** `SPEC-000`, `SPEC-001`, `SPEC-003`, `SPEC-007`
- **Status:** Implementada (Passo 4 concluído em 2026-11-30; loop ReAct em 2026-12-01 — `tests/unit/test_scoring.py`, `tests/integration/test_credit_interview_loop.py`, `evals/datasets/interview.json` e `evals/datasets/e2e_handoffs.json`)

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

### 3.3. Tools Exclusivas do Agente de Entrevista (`src/agents/interview/`)

Nenhuma tool recebe CPF. O CPF sai de `client_data`. A fórmula continua em `calculate_credit_score`.

1. `submit_credit_interview(renda_mensal, tipo_emprego, despesas_fixas, num_dependentes, tem_dividas) -> JSON`
   - Normaliza emprego e dívida, rejeita valor negativo e valida os 5 campos via `CreditInterviewData`.
   - Calcula o novo score com `calculate_credit_score`.
   - Persiste o novo score em `data/clientes.csv` via `ClientRepository.update_score(cpf, new_score)`.
   - Devolve `status` e `score_credito`. Com `status == "ok"`, o nó volta ao crédito no mesmo turno: `Command(goto="credit")`, `active_agent="credit"` e `pending_intent="reanalyze_limit"` somente quando existe `pending_limit_request`. O Crédito reanalisa o pedido pendente sem tratar a última fala da entrevista como um novo limite.
2. `return_to_credit() -> JSON`
   - O cliente desiste da entrevista e quer seguir no limite. O nó volta ao crédito com `pending_intent` vazio, sem gravar score e sem apagar o pedido pendente.
3. `end_conversation(reason: str = "interview_cancelled") -> JSON`
   - O cliente pede para encerrar. O nó encerra com `end_reason="interview_cancelled"`, sem gravar score.

---

## 4. Fluxo e Regras de Negócio

O nó `interview` é um loop ReAct de até 4 voltas (`MAX_INTERVIEW_STEPS`). O modelo lê `INTERVIEW_SYSTEM_PROMPT` e escolhe a próxima pergunta ou uma das três tools. O histórico enviado ao modelo leva só texto.

1. **Coleta conversacional natural e estruturada:**
   - O modelo conduz as 5 perguntas, preferencialmente uma ou duas por turno:
     1. Renda mensal aproximada (em reais).
     2. Tipo de emprego (`formal`, `autônomo` ou `desempregado`).
     3. Despesas fixas mensais aproximadas (em reais).
     4. Número de dependentes financeiros.
     5. Existência de dívidas ativas (`sim` ou `não`).
   - Se a fala já trouxer os cinco dados, o modelo chama `submit_credit_interview` sem fazer mais perguntas.
2. **Validação antes da submissão:**
   - O prompt proíbe chamar `submit_credit_interview` antes dos cinco dados válidos. A tool rejeita valor negativo e emprego ou dívida que não normaliza.
   - `invalid_value` permanece no loop. O modelo pede o dado de novo.
3. **Atualização e retorno implícito:**
   - Com `status == "ok"`, o nó grava a frase com o `score_credito` do JSON e transfere para `credit` via `Command(goto="credit")`, sem anunciar troca de atendente.
   - Se havia pedido pendente, o Crédito reanalisa no mesmo turno, sem chamar o modelo.

---

## 5. Guardrails de Entrada e Saída da Entrevista (`SPEC-007`)

- **Antes do processamento (Input Guardrails):**
  - Regras globais (`IN_EMPTY_OR_TOO_LONG`, `IN_SESSION_STATE_INVARIANT`, `IN_PROMPT_INJECTION`).
  - Regra específica `IN_INTERVIEW_AUTH_REQUIRED`: exige `authenticated == True` e `client_data` carregado, bloqueando tentativas de alterar score de CPF de terceiros (anti-IDOR; CPF sempre injetado do estado autenticado).
- **Depois do processamento (Output Guardrails):**
  - Regras globais (`OUT_NON_EMPTY`, `OUT_NO_PERSONA_OR_INTERNAL_LEAK`, `OUT_NO_THIRD_PARTY_PII_OR_SECRETS`).
  - Regra específica `OUT_INTERVIEW_TOOL_GROUNDING`: se a resposta informar um novo score, exige `submit_credit_interview` com sucesso neste turno e o número citado tem de ser o `score_credito` do JSON. O retry reabre o modelo com as tools ligadas. Se o retry falhar, o fallback usa o score real.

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

O modelo conduz a coleta. O nó de produção não usa `absorb_interview_answer` para escolher a próxima pergunta. Esse parser fica nos testes unitários e no modelo offline dos evals. O score sai de `calculate_credit_score`. O CPF vem de `client_data`. Renda e despesas aceitam a mesma escala falada do crédito ("10 mil", "2,5 mil"). Dependentes continuam inteiros, sem essa multiplicação. No retorno, o `Command(goto="credit")` grava `pending_intent="reanalyze_limit"` quando existe `pending_limit_request`, e o Crédito reanalisa no mesmo turno. "Desisto, pode encerrar" chama `end_conversation` e encerra com `end_reason="interview_cancelled"` sem gravar score novo.

## 9. Mapeamento de Arquivos e Testes

- **Código:** `src/domain/scoring.py`, `src/domain/money.py`, `src/agents/interview/` (`prompt.py`, `rules.py`, `messages.py`, `tools.py`, `node.py`).
- **Testes:** `tests/unit/test_scoring.py` (pesos, buckets `0/1/2/3+`, normalização de sinônimos e clamps `0` e `1000`), `tests/unit/test_interview_amounts.py` (renda "10 mil" e dependentes inteiros), `tests/integration/test_credit_interview_loop.py` (ciclo completo rejeição -> entrevista -> reanálise -> aprovação).
- **Evals:** `evals/datasets/interview.json` e `evals/datasets/e2e_handoffs.json`. O runner offline escolhe `submit_credit_interview`, `return_to_credit` ou `end_conversation` e copia o score do JSON.
