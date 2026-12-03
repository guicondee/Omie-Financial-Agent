# SPEC-000: Arquitetura Core, Estado Compartilhado, Dados, Memória e Dependências

- **Fase de Execução:** Passo 0 (Fundação)
- **ADRs Relacionados:** `ADR-001`, `ADR-002`, `ADR-003`, `ADR-005`, `ADR-006`, `ADR-007`
- **Status:** Implementada (Passo 0 concluído em 2026-11-29 — 32 testes unitários passando)

---

## 1. Objetivo e Escopo

Definir os contratos fundamentais compartilhados por todos os agentes, repositórios, serviços e interface do **Banco Ágil**:

- Estrutura do estado compartilhado do grafo (`BankAgentState`) e regras de roteamento/guardrail.
- Contrato de persistência de memória e breakpoints (`PostgresSaver` + `interrupt()`).
- Schemas exatos e regras de manipulação dos 3 arquivos CSV obrigatórios.
- Contrato da `LLM Factory` (DeepSeek por padrão, Gemini como fallback).
- Contrato da rotina de encerramento (`build_end_command` e a tool `end_conversation` de cada agente ReAct), política de persona única e tratamento transversal de erros.
- Inventário oficial de dependências (`pyproject.toml`).

---

## 2. Contrato de Estado (`BankAgentState`)

Arquivo alvo: `src/agents/state.py`

```python
from typing import Annotated, Literal, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


AgentName = Literal["triage", "credit", "interview", "exchange"]
TriageStep = Literal["greet", "collect_cpf", "collect_dob", "collect_intent"]


class ClientProfile(TypedDict):
    cpf: str                  # 11 digitos normalizados (somente numeros)
    nome: str
    data_nascimento: str      # ISO YYYY-MM-DD
    limite_atual: float
    score_credito: int        # 0..1000


class BankAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    active_agent: AgentName
    authenticated: bool
    auth_attempts: int                    # 0..3
    triage_step: TriageStep
    collected_cpf: str | None
    collected_dob: str | None
    pending_intent: str | None            # intencao mencionada antes da autenticacao
    client_data: ClientProfile | None
    pending_limit_request: float | None   # valor preservado em handoff credit -> interview -> credit
    session_ended: bool
    end_reason: str | None
```

### Estado Inicial Padrão (Nova Sessão)
- `messages = []`
- `active_agent = "triage"`
- `authenticated = False`
- `auth_attempts = 0`
- `triage_step = "greet"`
- `collected_cpf = None`
- `collected_dob = None`
- `pending_intent = None`
- `client_data = None`
- `pending_limit_request = None`
- `session_ended = False`
- `end_reason = None`

---

## 3. Regras de Roteamento e Guardrails Determinísticos

Arquivo alvo: `src/agents/graph.py`

1. **Roteador de Entrada (`route_entry`):**
   - Se `session_ended == True` -> retorna `END` imediatamente (não invoca nenhum agente).
   - Se `authenticated == False` -> força `triage` (mesmo que algum estado anterior aponte outro agente).
   - Se `authenticated == True` -> despacha para `active_agent` (`credit`, `interview`, `exchange` ou `triage` se `triage_step == "collect_intent"`).
2. **Handoff Implícito:**
   - Transições entre agentes utilizam `Command(goto="<destino>", update={"active_agent": "<destino>", ...})`.
   - Nenhuma mensagem enviada ao usuário pode mencionar termos técnicos como "Agente de Triagem", "Agente de Crédito", "Agente de Entrevista", "Agente de Câmbio", "transferência de agente" ou "handoff".
3. **Persona Única (Regra Transversal de Prompts):**
   - Todos os agentes respondem em nome do **Banco Ágil**, em português do Brasil, com tom respeitoso, objetivo e sem repetições desnecessárias.
   - Nenhum agente pode executar ações fora do seu escopo ou responder usando tools de outro agente.

---

## 4. Contrato de Encerramento da Sessão

Arquivo alvo: `src/agents/common_tools.py`

- **Rotina compartilhada:** `build_end_command(farewell_message, reason="user_requested")`, que devolve `Command(goto=END)` com `session_ended = True`, `end_reason = reason` e a despedida do Banco Ágil.
- **Tool por agente ReAct:** `credit`, `interview` e `exchange` expõem cada um a sua tool `end_conversation(reason)`, com motivo padrão próprio (`credit_completed`, `interview_cancelled`, `exchange_completed`). A tool só devolve JSON; o nó do agente chama `build_end_command` e sai do loop.
- **Triagem:** não tem tool. A intenção `end` detectada pelo extrator aciona `build_end_command` com `end_reason = "user_requested"`.

---

## 5. Contrato de Memória e Breakpoints (`PostgresSaver`)

Arquivo alvo: `src/config/checkpointer.py` e `docker-compose.yml`

1. **Serviço PostgreSQL (`docker-compose.yml`):**
   - Imagem: `postgres:16-alpine`
   - Porta padrão: `5432`
   - Banco padrão: `banco_agil` (configurável via `DATABASE_URL`).
2. **Checkpointer:**
   - Modo padrão (`CHECKPOINTER_BACKEND=postgres`): `psycopg_pool.ConnectionPool` + `langgraph.checkpoint.postgres.PostgresSaver`, executando `checkpointer.setup()` na inicialização para criar as tabelas de checkpoints automaticamente.
   - Modo de teste (`CHECKPOINTER_BACKEND=memory`): `langgraph.checkpoint.memory.InMemorySaver`.
3. **Protocolo de Execução com Breakpoints (`interrupt()`):**
   - Toda invocação recebe `config = {"configurable": {"thread_id": thread_id}}`.
   - Para verificar se a thread está pausada em breakpoint, inspeciona-se `graph.get_state(config)`:
     - Se houver `interrupts` pendentes nas tasks do snapshot -> retomar via `graph.invoke(Command(resume=user_text), config=config)`.
     - Caso contrário -> invocar normalmente via `graph.invoke({"messages": [HumanMessage(content=user_text)]}, config=config)`.

---

## 6. Contratos de Dados (CSVs e Repositórios)

Diretório de dados: `data/` | Repositórios: `src/repositories/` | Modelos: `src/domain/models.py`

### 6.1. `data/clientes.csv`
- **Colunas:** `cpf,nome,data_nascimento,limite_atual,score_credito`
- **Tipos e Regras:**
  - `cpf`: string de 11 dígitos numéricos (sem pontuação).
  - `nome`: string não vazia.
  - `data_nascimento`: string ISO `YYYY-MM-DD`.
  - `limite_atual`: float `>= 0.0` (formatado com 2 casas decimais).
  - `score_credito`: int `0..1000`.
- **Seed inicial (perfis variados para teste):** incluir pelo menos 5 clientes cobrindo cenários de score baixo (rejeição de aumento seguida de entrevista), score médio e score alto (aprovação direta).

### 6.2. `data/score_limite.csv`
- **Colunas:** `score_min,score_max,limite_maximo`
- **Tipos e Regras:**
  - `score_min`: int (`0..1000`)
  - `score_max`: int (`0..1000`, `score_max >= score_min`)
  - `limite_maximo`: float (`>= 0.0`)
- **Faixas iniciais sugeridas (contíguas cobrindo `0..1000`):**
  - `0..299` -> `1000.00`
  - `300..499` -> `3000.00`
  - `500..699` -> `7000.00`
  - `700..849` -> `15000.00`
  - `850..1000` -> `30000.00`

### 6.3. `data/solicitacoes_aumento_limite.csv`
- **Colunas obrigatórias (exatas do enunciado):**
  `cpf_cliente,data_hora_solicitacao,limite_atual,novo_limite_solicitado,status_pedido`
- **Tipos e Regras:**
  - `cpf_cliente`: string de 11 dígitos numéricos.
  - `data_hora_solicitacao`: timestamp ISO 8601 com timezone UTC ou local (ex.: `2026-11-29T16:30:00-03:00`).
  - `limite_atual`: float.
  - `novo_limite_solicitado`: float.
  - `status_pedido`: literal `"pendente" | "aprovado" | "rejeitado"`.

### 6.4. Escrita Atômica e Normalizadores
- **Escrita atômica (`src/repositories/base.py`):** toda gravação escreve primeiro em arquivo temporário no mesmo diretório (`tempfile.NamedTemporaryFile(..., dir=path.parent)`) com `encoding="utf-8"` e `newline=""`, aplica `flush()` + `os.fsync()`, e substitui o destino com `os.replace()`.
- **Normalizador de CPF (`src/domain/normalizers.py`):** remove `.`, `-` e espaços; exige exatamente 11 dígitos numéricos (rejeitando entradas com menos/mais dígitos ou letras).
- **Normalizador de Data de Nascimento (`src/domain/normalizers.py`):** aceita `DD/MM/AAAA`, `DD-MM-AAAA` e `YYYY-MM-DD`, convertendo para ISO `YYYY-MM-DD` e validando data real de calendário (não futura).

---

## 7. Contrato da LLM Factory (DeepSeek, fallback Gemini)

Arquivos alvo: `src/config/settings.py` e `src/config/llm.py`

- **Variáveis de ambiente (`.env.example`):**
  - `LLM_PROVIDER=deepseek` — preferência declarada. A resolução do chat usa as chaves, não este valor.
  - `DEEPSEEK_API_KEY=`
  - `DEEPSEEK_MODEL=deepseek-chat`
  - `GOOGLE_API_KEY=` — usada só quando `DEEPSEEK_API_KEY` está vazia. Não há `GOOGLE_MODEL`; o fallback usa `gemini-2.5-flash` definido em `Settings.google_model`.
  - `LLM_TEMPERATURE=0.1`
  - `CHECKPOINTER_BACKEND=postgres` (`postgres` | `memory`)
  - `DATABASE_URL=postgresql://postgres:postgres@localhost:5432/banco_agil`
  - `DATA_DIR=data`
  - `LOG_LEVEL=INFO`
  - `LANGSMITH_TRACING=false` (`true` | `false`)
  - `LANGSMITH_API_KEY=`
  - `LANGSMITH_PROJECT=banco-agil`
  - `LANGSMITH_ENDPOINT=https://api.smith.langchain.com`
  - `LANGSMITH_MASK_PII=true` (`true` | `false`)
- **Resolução (`resolve_llm_provider`):**
  - Chave DeepSeek presente → `"deepseek"`.
  - Sem chave DeepSeek e com chave Google → `"google"`.
  - Nenhuma chave → `LLMConfigurationError` pedindo `DEEPSEEK_API_KEY` ou `GOOGLE_API_KEY`.
- **Assinatura:**
  - `get_llm(provider: Literal["google", "deepseek"] | None = None, model: str | None = None, temperature: float | None = None) -> BaseChatModel`
- **Validação:** sem `provider`, segue `resolve_llm_provider()`. Com `provider` explícito, exige a chave daquele provedor e não faz fallback. A ausência da chave lança `LLMConfigurationError`.

---

## 8. Tratamento Transversal de Erros e Logging

Arquivo alvo: `src/config/logging.py` e `src/domain/exceptions.py`

- **Exceções de domínio tipadas:** `DataRepositoryError`, `ClientNotFoundError`, `InvalidInputError`, `UnsupportedCurrencyError`, `ExchangeAPIUnavailableError`, `LLMConfigurationError`.
- **Regra de resiliência:** exceções esperadas em repositórios ou APIs nunca devem derrubar a conversa com stack trace na UI; devem ser registradas via `logging` estruturado (incluindo `thread_id`, `active_agent`, `error_type`) e convertidas em resposta clara e educada ao cliente, oferecendo alternativa quando aplicável.

---

## 9. Inventário Oficial de Bibliotecas (`pyproject.toml`)

- **Runtime:**
  - `langgraph` — `StateGraph`, `Command`, `interrupt()` e orquestração multiagente.
  - `langchain` — fluxos step-by-step da Triagem, `with_structured_output`, prompts e tools.
  - `langchain-core` — contratos e tipos de mensagens base.
  - `langsmith` — tracing de observabilidade, mascaramento de PII e execução de evals por agente (`SPEC-006`).
  - `langchain-google-genai` — provedor Google Gemini (`ChatGoogleGenerativeAI`).
  - `langchain-deepseek` — provedor DeepSeek (`ChatDeepSeek`).
  - `langgraph-checkpoint-postgres` — checkpointer `PostgresSaver`.
  - `psycopg[binary,pool]` — driver PostgreSQL v3 com pool de conexões.
  - `pydantic` — validação de modelos de domínio e saídas estruturadas.
  - `pydantic-settings` — leitura validada de `.env`.
  - `python-dotenv` — suporte ao carregamento de `.env`.
  - `httpx` — cliente HTTP para a AwesomeAPI.
  - `streamlit` — interface web de chat e inspeção.
- **Desenvolvimento (`[dependency-groups] dev`):**
  - `langgraph-cli[inmem]` — `langgraph dev` e Studio local.
  - `pytest` — execução de testes unitários e de integração.
  - `respx` — mock de requisições `httpx`.
  - `ruff` — lint e formatação de código.

---

## 10. Critérios de Aceite (Given / When / Then)

- **CA-000.1 (Normalização de CPF e Data):**
  - *Given* um CPF `"123.456.789-01"` e data `"15/03/1990"`,
  - *When* passados pelos normalizadores de domínio,
  - *Then* retornam `"12345678901"` e `"1990-03-15"`.
- **CA-000.2 (Escrita Atômica CSV):**
  - *Given* um repositório CSV válido,
  - *When* uma atualização falha antes do replace,
  - *Then* o arquivo original permanece íntegro e `DataRepositoryError` é lançada e logada.
- **CA-000.3 (Guardrail de Autenticação):**
  - *Given* um estado com `authenticated=False` e `active_agent="credit"`,
  - *When* o `entry_router` executa,
  - *Then* o fluxo é forçado para `triage` sem executar o nó `credit`.
- **CA-000.4 (LLM Factory):**
  - *Given* `DEEPSEEK_API_KEY` e `GOOGLE_API_KEY` definidas,
  - *When* `get_llm()` é chamada sem `provider`,
  - *Then* retorna `ChatDeepSeek`.
  - *Given* somente `GOOGLE_API_KEY`,
  - *When* `get_llm()` é chamada sem `provider`,
  - *Then* retorna `ChatGoogleGenerativeAI` com `gemini-2.5-flash`.
  - *Given* nenhuma das duas chaves,
  - *When* `get_llm()` é chamada,
  - *Then* lança `LLMConfigurationError`. Um `provider` explícito sem a chave correspondente também lança `LLMConfigurationError`, sem trocar de provedor.
- **CA-000.5 (Checkpointer Postgres):**
  - *Given* PostgreSQL ativo via `docker-compose.yml`,
  - *When* uma conversa é iniciada com `thread_id="t1"`, pausada e recuperada em uma nova leitura de estado,
  - *Then* o estado completo de `BankAgentState` é recuperado intacto do banco.

---

## 11. Mapeamento de Arquivos e Testes

- **Código:** `pyproject.toml`, `docker-compose.yml`, `.env.example`, `data/*.csv`, `src/config/{settings,llm,logging,checkpointer,observability}.py`, `src/guardrails/{models,input_guardrails,output_guardrails,runner}.py`, `src/domain/{models,normalizers,exceptions}.py`, `src/repositories/{base,client_repo,score_limit_repo,limit_request_repo}.py`, `src/agents/{state,common_tools,prompts,graph}.py`.
- **Testes:** `tests/unit/test_normalizers.py`, `tests/unit/test_repositories.py`, `tests/unit/test_llm_factory.py`, `tests/unit/test_observability.py`, `tests/unit/test_guardrails.py`.
