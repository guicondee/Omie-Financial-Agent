# SPEC-006: Observabilidade (LangSmith + PII Masking) e Evals por Agente

- **Fase de Execução:** Setup base no Passo 0 -> Datasets incrementais nos Passos 1 a 4 -> Execução completa e relatório no Passo 5
- **ADRs Relacionados:** `ADR-003`, `ADR-005`, `ADR-006`, `ADR-007`
- **Dependências de Spec:** `SPEC-000` a `SPEC-005`, `SPEC-007`
- **Status:** Implementada (Passo 6 concluído em 2026-11-30 — cada caso de eval usa `build_run_config(..., source="eval")`; o experimento LangSmith registra a nota local e não executa o grafo de novo)

---

## 1. Objetivo e Escopo

Especificar a camada de **observabilidade com LangSmith** (incluindo proteção de PII) e a **suíte de Evals por agente** do **Banco Ágil**, permitindo:

1. Rastrear cada turno, breakpoint (`interrupt()`/`resume`), handoff implícito e chamada de ferramenta no LangSmith agrupados por `thread_id`.
2. Mascarar CPFs antes do envio de traces (LGPD / boas práticas bancárias).
3. Executar avaliações automatizadas (determinísticas + LLM-as-a-Judge) para cada um dos 4 agentes e fluxos ponta a ponta. O padrão segue a factory (DeepSeek, com Gemini só sem a chave DeepSeek). `--provider` compara os dois modelos de forma explícita.

---

## 2. Contrato de Observabilidade (`src/config/observability.py`)

### 2.1. Variáveis de Ambiente (`.env.example`)
- `LANGSMITH_TRACING=false` (`true` | `false`)
- `LANGSMITH_API_KEY=`
- `LANGSMITH_PROJECT=banco-agil`
- `LANGSMITH_ENDPOINT=https://api.smith.langchain.com`
- `LANGSMITH_MASK_PII=true` (`true` | `false`, padrão `true`)

### 2.2. Inicialização e Degradação Graciosa
- Função `configure_observability(settings: Settings) -> ObservabilityStatus`:
  - Verifica se `settings.langsmith_tracing` é `True` e `settings.langsmith_api_key` está preenchida.
  - Caso contrário, retorna `enabled=False` e garante que o tracing remoto permaneça desativado sem lançar exceções.
  - Quando ativo:
    - Exporta as variáveis esperadas pelo runtime LangChain/LangGraph (`LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT`).
    - Instancia o `langsmith.Client` com `anonymizer` quando `LANGSMITH_MASK_PII=true`.

### 2.3. Mascaramento de PII (`create_pii_anonymizer`)
- Regra de anonimização sobre strings e estruturas aninhadas enviadas em traces:
  - CPF formatado (`\b\d{3}\.\d{3}\.\d{3}-\d{2}\b`) -> `***.***.***-**`
  - CPF numérico isolado (`\b\d{11}\b`) -> `***********`
- Aplicado via `langsmith.anonymizer.create_anonymizer` passado ao `LangChainTracer(client=client)` ou ao cliente LangSmith global da execução.
- **Importante:** o mascaramento atua **exclusivamente nos payloads enviados ao LangSmith**; o estado interno em memória/PostgreSQL e a validação contra `data/clientes.csv` continuam recebendo o valor real normalmente.

### 2.4. Helper de `RunnableConfig` (`build_run_config`)
- Assinatura:
  ```python
  def build_run_config(
      thread_id: str,
      provider: str,
      active_agent: str,
      source: Literal["streamlit", "eval", "test"] = "streamlit",
  ) -> dict[str, Any]:
  ```
- Retorna:
  - `configurable`: `{"thread_id": thread_id}`
  - `metadata`: `{"thread_id": thread_id, "llm_provider": provider, "active_agent": active_agent, "source": source}`
  - `tags`: `[f"provider:{provider}", f"agent:{active_agent}", f"source:{source}"]`
  - `callbacks`: `[LangChainTracer(project_name=..., client=anonymized_client)]` quando o tracing com PII masking estiver ativo.

### 2.5. LangGraph Studio

- **Arquivo:** `langgraph.json` na raiz, com `graphs.banco_agil` apontando para `./src/agents/graph.py:graph`.
- **Objeto:** `graph = build_bank_graph()` sem checkpointer. O `langgraph dev` injeta a memória da sessão.
- **Comando:** `uv run langgraph dev` (dependência de desenvolvimento `langgraph-cli[inmem]`). A API local fica em `http://127.0.0.1:2024` e o Studio abre em `https://smith.langchain.com/studio` ligado a essa base.
- **Separação de memória:** uma thread do Studio não é uma thread do Streamlit. O chat da aplicação continua no `PostgresSaver`.
- **Diferença para os evals:** o Studio mostra nós, estado e o `interrupt()` da Triagem. A nota dos datasets sai de `uv run python -m evals.run_evals`.

---

## 3. Contrato da Suíte de Evals (`evals/`)

### 3.1. Estrutura de Arquivos
- `evals/evaluators.py` — evaluators determinísticos e LLM-as-a-Judge.
- `evals/datasets/triage.json` — casos da Triagem (Passo 1).
- `evals/datasets/exchange.json` — casos do Câmbio (Passo 2).
- `evals/datasets/credit.json` — casos do Crédito (Passo 3, entregue).
- `evals/datasets/interview.json` — casos da Entrevista de Crédito (Passo 4, entregue).
- `evals/datasets/e2e_handoffs.json` — jornadas ponta a ponta (Passo 4, entregue).
- `evals/datasets/adversarial_guardrails.json` — casos de *red-teaming* entregues no Passo 5 (prompt injection, IDOR, system prompt e dump de CSV).
- `evals/run_evals.py` — CLI unificada para execução local e/ou sincronizada com LangSmith.

### 3.2. Formato Padrão de Cada Caso de Eval (JSON)

```json
{
  "id": "exchange_eur_alias",
  "agent": "exchange",
  "initial_state": {
    "authenticated": true,
    "active_agent": "exchange",
    "client_data": {
      "cpf": "11122233344",
      "nome": "Ana Silva",
      "data_nascimento": "1990-05-20",
      "limite_atual": 5000.0,
      "score_credito": 720
    }
  },
  "turns": ["Quanto está o euro hoje?"],
  "expected": {
    "required_tools": ["get_exchange_rate"],
    "forbidden_substrings": ["Agente de Câmbio", "Agente de Triagem", "handoff"],
    "expected_active_agent": "exchange",
    "expected_session_ended": false,
    "grounding_reference": "Deve informar valores coerentes com o retorno da tool get_exchange_rate para EUR-BRL."
  }
}
```

### 3.3. Evaluators Obrigatórios (`evals/evaluators.py`)

#### Determinísticos (score `0.0` ou `1.0`)

No LangSmith a coluna usa o nome em português.

1. `no_persona_leakage` (`sem_vazamento_de_persona`):
   - Verifica todas as mensagens de saída ao cliente contra lista padrão de termos proibidos (`"agente de triagem"`, `"agente de crédito"`, `"agente de entrevista"`, `"agente de câmbio"`, `"handoff"`, `"transferir para outro agente"`, `"redirecionando para o agente"`).
   - Retorna `1.0` se zero vazamentos; `0.0` com detalhe do termo vazado caso contrário.
2. `expected_tool_calls` (`ferramentas_esperadas`):
   - Verifica se todas as `required_tools` esperadas foram chamadas durante a execução do caso e se nenhuma tool fora do escopo do agente foi invocada.
3. `expected_state_outcome` (`estado_final`):
   - Compara o estado final (`authenticated`, `active_agent`, `session_ended`, `auth_attempts` quando especificado) com o esperado no caso.

#### LLM-as-a-Judge (usando `get_llm()` + Pydantic `JudgeVerdict`)

```python
class JudgeVerdict(BaseModel):
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str
```

4. `factual_grounding` (`fidelidade_aos_numeros`):
   - Compara os valores numéricos da resposta (cotação, limite, score) com o JSON em `tool_results` (`output_data` de cada tool do turno). A lista de nomes sozinha não basta. Número que não está no JSON recebe score `0`.
5. `tone_and_scope` (`tom_e_escopo`):
   - Avalia se o atendimento manteve tom respeitoso, objetivo, em português, sem repetições desnecessárias e respeitando estritamente o escopo do agente. O raciocínio do juiz é pedido em português.

### 3.4. Execução via CLI (`evals/run_evals.py`)
- Comando:
  - `uv run python -m evals.run_evals --agent all` — usa `resolve_llm_provider()` (DeepSeek se `DEEPSEEK_API_KEY` existir; Gemini caso contrário).
  - `uv run python -m evals.run_evals --agent credit --provider deepseek`
  - `uv run python -m evals.run_evals --agent credit --provider google --judge-provider deepseek` — o `--provider` explícito não faz fallback.
  - Sem chave de modelo, o comando imprime o erro da factory e termina com código 2. O juiz roda em toda execução.
- Comportamento:
  - Se `LANGSMITH_TRACING=true` e `LANGSMITH_API_KEY` configurada: cria/atualiza os datasets no LangSmith e executa via `langsmith.evaluation.evaluate(..., experiment_prefix=f"banco-agil-{agent}-{provider}")`, gerando experimentos comparáveis no dashboard do LangSmith.
  - Sem chave LangSmith: executa os mesmos evaluators localmente e imprime relatório consolidado no terminal (taxa de aprovação por agente e por métrica).
  - Cada turno do caso recebe `RunnableConfig` com `source=eval`, a tag `case:<id>` e o tracer de PII quando o tracing está ligado. O runner cria ou reutiliza o dataset `banco-agil-<agente>` e chama `evaluate` com esse nome. A função alvo devolve a nota já calculada e não percorre o grafo de novo.
- **Isolamento de dados:** cada caso de eval roda com cópia isolada dos CSVs em diretório temporário (`tempfile.TemporaryDirectory`) e `InMemorySaver`, nunca sujando os arquivos em `data/`. O `pytest` usa tracing desligado mesmo que o `.env` local esteja ativo.

---

## 4. Tratamento de Erros

- Falha de rede ou credencial inválida no LangSmith durante execução normal do chat: registra aviso (`WARNING`) no log e nunca bloqueia nem interrompe o atendimento ao cliente.
- Falha no LLM-as-a-Judge durante `run_evals`: registra `score=0.0` com o motivo do erro no relatório sem abortar os demais casos do dataset.

---

## 5. Critérios de Aceite (Given / When / Then)

- **CA-006.1 (Degradação Graciosa sem LangSmith):**
  - *Given* `LANGSMITH_TRACING=false` ou `LANGSMITH_API_KEY=""`,
  - *When* o grafo e a UI Streamlit iniciam e processam uma conversa completa,
  - *Then* o sistema funciona integralmente sem erros de telemetria.
- **CA-006.2 (Mascaramento de CPF no Anonymizer):**
  - *Given* payload contendo `"Meu CPF é 123.456.789-01"` ou `"12345678901"`,
  - *When* processado pelo anonymizer em `src/config/observability.py`,
  - *Then* o CPF é substituído por `"***.***.***-**"` / `"***********"` preservando o restante da mensagem.
- **CA-006.3 (Detecção de Vazamento de Persona):**
  - *Given* uma resposta contendo `"Vou transferir você para o Agente de Crédito"`,
  - *When* avaliada por `no_persona_leakage`,
  - *Then* retorna `score == 0.0` indicando o termo proibido encontrado.
- **CA-006.4 (Execução Isolada de Evals):**
  - *Given* `uv run python -m evals.run_evals --agent triage --provider deepseek`,
  - *When* a execução termina,
  - *Then* os CSVs reais em `data/` permanecem inalterados e o relatório por métrica é exibido (e registrado no LangSmith quando habilitado).

---

## 6. Mapeamento de Arquivos e Testes

- **Código:** `src/config/observability.py`, `src/agents/graph.py` (`graph`), `langgraph.json`, `evals/__init__.py`, `evals/evaluators.py`, `evals/run_evals.py`, `evals/datasets/{triage,exchange,credit,interview,e2e_handoffs,adversarial_guardrails}.json`.
- **Testes unitários, sem rede:** `tests/unit/test_observability.py` (cobrindo `CA-006.1` e `CA-006.2`) e `tests/unit/test_evals.py` (`CA-006.3` e `CA-006.4`, com o LangSmith e os modelos simulados).
