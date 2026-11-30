---
name: Implementacao Completa Banco Agil
overview: Plano completo de implementacao incremental (Passo 0 ao Passo 7) do sistema multiagente do Banco Agil baseado nos ADRs e Specs SDD em docs/, utilizando uv, Python 3.12, LangGraph, LangChain, LangSmith (tracing + PII masking + evals), Guardrails de entrada/saida por agente, PostgreSQL, CSVs, Google/DeepSeek, AwesomeAPI e Streamlit.
todos:
  - id: step-0-foundation
    content: "Passo 0: Configurar pyproject.toml (uv), docker-compose.yml (Postgres), settings, LLM Factory (Google/DeepSeek), checkpointer, observabilidade LangSmith com PII masking, motor base src/guardrails/, CSVs/repositorios, esqueleto do grafo, UI base Streamlit e testes unitarios base"
    status: completed
  - id: step-1-triage-agent
    content: "Passo 1: Implementar Agente de Triagem (LangChain step-by-step + interrupt() + 3 tentativas + guardrails pre/post + handoff implicito), conectar na UI Streamlit, adicionar dataset evals/datasets/triage.json e validar com test_triage_flow.py"
    status: completed
  - id: step-2-exchange-agent
    content: "Passo 2: Implementar ExchangeService (AwesomeAPI/httpx) e Agente de Cambio com guardrails pre/post (tool grounding), adicionar evals/datasets/exchange.json e validar handoff implicito Triagem -> Cambio com respx e test_exchange_flow.py"
    status: completed
  - id: step-3-credit-agent
    content: "Passo 3: Implementar Agente de Credito (consulta de limite, registro em solicitacoes_aumento_limite.csv, validacao em score_limite.csv, atualizacao de clientes.csv, oferta de entrevista e guardrails anti-IDOR/grounding), adicionar evals/datasets/credit.json e validar com testes"
    status: completed
  - id: step-4-interview-agent
    content: "Passo 4: Implementar scoring.py (formula 0..1000) e Agente de Entrevista de Credito com guardrails pre/post, atualizacao em clientes.csv e retorno implicito para reanalise no Credito, adicionar evals/datasets/interview.json + e2e_handoffs.json e validar ciclo completo"
    status: completed
  - id: step-5-polish-and-readme
    content: "Passo 5: Finalizar runner de evals (evals/evaluators.py + evals/run_evals.py + adversarial_guardrails.json), polir sidebar de inspecao na UI Streamlit, rodar pytest + ruff check + evals e escrever README.md com as 6 secoes obrigatorias do desafio"
    status: completed
  - id: step-6-eval-tracing
    content: "Passo 6: Fechar SPEC-006. Cada caso de eval usa build_run_config com source=eval. O pytest fica com tracing desligado. O experimento LangSmith registra a nota local."
    status: completed
  - id: step-7-output-retry
    content: "Passo 7: Fechar SPEC-007. Os quatro agentes passam build_llm_retry para o guardrail de saida. O modelo so reescreve a resposta quando a primeira versao viola uma regra."
    status: completed
isProject: false
---

# Plano Completo de Implementacao — Banco Agil

Este plano executa, passo a passo (1 agente por vez + UI), toda a arquitetura formalizada em [docs/ADR/](docs/ADR/) e [docs/specs/](docs/specs/), utilizando **Python 3.12**, **uv** (`pyproject.toml`) e **Docker Compose** (PostgreSQL 16).

## Visao Geral do Grafo, Guardrails (Antes e Depois) e Persistencia

```mermaid
flowchart TD
    ui[Streamlit] --> router{entry_router}
    router -->|sessao encerrada| fim[END]
    router -->|sem autenticacao| triage[Triagem]
    router -->|autenticado| ativo{active_agent}
    ativo --> triage
    ativo --> credit[Credito]
    ativo --> interview[Entrevista]
    ativo --> exchange[Cambio]
    triage -->|autenticado e limite| credit
    triage -->|autenticado e cotacao| exchange
    credit -->|rejeitado e aceita| interview
    interview -->|score novo| credit
    credit -->|cotacao| exchange
    exchange -->|limite| credit
    triage --> entrega[Texto conferido e entrega ao cliente]
    credit --> entrega
    interview --> entrega
    exchange --> entrega
    entrega -->|sair ou 3 falhas| fim
```

O guardrail de entrada e o de saída rodam dentro de cada nó. Na violação de saída, a factory reescreve a frase uma vez e a entrega segue para o cliente. A memória da thread fica no PostgresSaver, os dados de cliente e limite ficam nos três CSVs, e o LangSmith recebe o tracing quando está ligado.

### Fluxo de Guardrails por Agente (`SPEC-007` / `ADR-007`)

- **Input Guardrail (antes de cada agente):** executa `run_input_guardrails(agent_name, user_text, state)` bloqueando mensagens vazias/longas, prompt injection, bypass de autenticacao, excesso de tentativas na Triagem (`IN_TRIAGE_MAX_ATTEMPTS`) e consultas a CPF de terceiros (`IN_CREDIT_ANTI_IDOR` / `IN_INTERVIEW_AUTH_REQUIRED`).
- **Output Guardrail (depois de cada agente):** executa `execute_with_output_retry(agent_name, response, state, turn_tool_calls)` validando resposta nao vazia, zero vazamento de persona/CSVs/arquitetura interna, anti-enumeracao na Triagem (`OUT_TRIAGE_NO_ACCOUNT_ENUMERATION`) e tool grounding no Cambio, Credito e Entrevista (`OUT_EXCHANGE_TOOL_GROUNDING`, `OUT_CREDIT_TOOL_GROUNDING`, `OUT_INTERVIEW_TOOL_GROUNDING`). Em violacao, executa **1 retry corretivo** no LLM; persistindo, aplica **fallback seguro deterministico**.

## Passo 0 — Fundacao Core, Dados, Memoria Postgres e UI Base

Baseado em [docs/specs/SPEC-000-arquitetura-core-estado-e-dados.md](docs/specs/SPEC-000-arquitetura-core-estado-e-dados.md), [docs/specs/SPEC-005-interface-streamlit-e-qualidade.md](docs/specs/SPEC-005-interface-streamlit-e-qualidade.md), [docs/specs/SPEC-006-observabilidade-e-evals.md](docs/specs/SPEC-006-observabilidade-e-evals.md) e [docs/specs/SPEC-007-guardrails-por-agente.md](docs/specs/SPEC-007-guardrails-por-agente.md).

- **Infraestrutura e Dependencias**
  - Criar [pyproject.toml](pyproject.toml) gerenciado via `uv` com as bibliotecas aprovadas (`langgraph`, `langchain`, `langsmith`, `langchain-google-genai`, `langchain-deepseek`, `langgraph-checkpoint-postgres`, `psycopg[binary,pool]`, `pydantic`, `pydantic-settings`, `python-dotenv`, `httpx`, `streamlit`, e grupo `dev`: `pytest`, `respx`, `ruff`).
  - Criar [docker-compose.yml](docker-compose.yml) com `postgres:16-alpine` (porta `5432`, banco `banco_agil`, volume persistente e healthcheck).
  - Criar [.env.example](.env.example) (incluindo `LANGSMITH_*` opcionais) e [.gitignore](.gitignore) (protegendo `.env`, `.venv`, caches e temporarios).
- **Configuracao, LLM Factory, Checkpointer e Observabilidade**
  - [src/config/settings.py](src/config/settings.py) — `Settings` via `pydantic-settings` (`LLM_PROVIDER`, `GOOGLE_API_KEY`, `GOOGLE_MODEL`, `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`, `CHECKPOINTER_BACKEND`, `DATABASE_URL`, `DATA_DIR`, `LOG_LEVEL`, `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT`, `LANGSMITH_MASK_PII`).
  - [src/config/llm.py](src/config/llm.py) — `get_llm(provider, model, temperature)` suportando `google` e `deepseek` com validacao antecipada (`LLMConfigurationError`).
  - [src/config/logging.py](src/config/logging.py) — logger estruturado para erros controlados e eventos de handoff.
  - [src/config/checkpointer.py](src/config/checkpointer.py) — factory de checkpointer (`PostgresSaver` com `ConnectionPool` + `setup()`, e `InMemorySaver` para `pytest`).
  - [src/config/observability.py](src/config/observability.py) — `configure_observability`, mascaramento de PII (`create_pii_anonymizer` para CPF) e `build_run_config(thread_id, provider, active_agent, source)` com degradacao graciosa sem API key.
- **Camada de Guardrails (Entrada e Saida)**
  - [src/guardrails/models.py](src/guardrails/models.py), [src/guardrails/input_guardrails.py](src/guardrails/input_guardrails.py), [src/guardrails/output_guardrails.py](src/guardrails/output_guardrails.py) e [src/guardrails/runner.py](src/guardrails/runner.py) — regras globais (limites, prompt injection, invariantes de sessao/auth, anti-vazamento de persona/CSVs, anti-PII de terceiros), politica de 1 retry corretivo + fallback seguro deterministico e spans `@traceable` no LangSmith.
- **Dominio e Repositorios CSV**
  - Seed inicial realista em [data/clientes.csv](data/clientes.csv) (perfis de score baixo, medio e alto), [data/score_limite.csv](data/score_limite.csv) (faixas `0..1000`) e [data/solicitacoes_aumento_limite.csv](data/solicitacoes_aumento_limite.csv) (cabecalho oficial das 5 colunas).
  - [src/domain/exceptions.py](src/domain/exceptions.py), [src/domain/models.py](src/domain/models.py) e [src/domain/normalizers.py](src/domain/normalizers.py) (CPF 11 digitos e data ISO `YYYY-MM-DD`).
  - [src/repositories/base.py](src/repositories/base.py) (leitura e escrita atomica via arquivo temporario + `os.replace`), [src/repositories/client_repo.py](src/repositories/client_repo.py), [src/repositories/score_limit_repo.py](src/repositories/score_limit_repo.py) e [src/repositories/limit_request_repo.py](src/repositories/limit_request_repo.py).
- **Esqueleto do Grafo e UI Streamlit**
  - [src/agents/state.py](src/agents/state.py), [src/agents/common_tools.py](src/agents/common_tools.py) (`end_conversation`), [src/agents/prompts.py](src/agents/prompts.py) e [src/agents/graph.py](src/agents/graph.py) (`entry_router` com guardrail de autenticacao).
  - [src/ui/app.py](src/ui/app.py) — chat Streamlit com `@st.cache_resource` para o pool Postgres, gestao de `thread_id`, suporte a `interrupt()` / `Command(resume=...)` e sidebar inicial (provedor LLM, `thread_id` e estado).
- **Validacao do Passo 0**
  - Criar e rodar [tests/unit/test_normalizers.py](tests/unit/test_normalizers.py), [tests/unit/test_repositories.py](tests/unit/test_repositories.py), [tests/unit/test_llm_factory.py](tests/unit/test_llm_factory.py), [tests/unit/test_observability.py](tests/unit/test_observability.py) e [tests/unit/test_guardrails.py](tests/unit/test_guardrails.py).
  - Validar `docker compose up -d` e inicializacao do `PostgresSaver`.

## Passo 1 — Agente de Triagem (LangChain Step-by-Step + Breakpoints)

Baseado em [docs/specs/SPEC-001-agente-triagem.md](docs/specs/SPEC-001-agente-triagem.md).

- Implementar [src/agents/triage_agent.py](src/agents/triage_agent.py) integrado ao `StateGraph` em [src/agents/graph.py](src/agents/graph.py):
  - Extrator estruturado LangChain (`with_structured_output(TriageExtraction)`) com fallback deterministico por regex para resiliencia.
  - Fluxo passo a passo com `interrupt()` por etapa: saudacao -> CPF -> data de nascimento -> autenticacao contra `ClientRepository` -> identificacao de intencao -> `Command(goto="credit" | "exchange")`.
  - Contador deterministico de **3 tentativas consecutivas** (formato invalido nao consome tentativa; divergencia de cadastro incrementa `auth_attempts`; na 3a falha encerra amigavelmente com `session_ended=True`).
  - Deteccao de pedido de encerramento em qualquer passo e aproveitamento de intencao antecipada (`pending_intent`) para handoff no mesmo turno.
  - Plug dos guardrails pre/post de Triagem (`IN_TRIAGE_MAX_ATTEMPTS`, `IN_PROMPT_INJECTION` e `OUT_TRIAGE_NO_ACCOUNT_ENUMERATION`).
- **Validacao do Passo 1**
  - Criar e rodar [tests/integration/test_triage_flow.py](tests/integration/test_triage_flow.py) cobrindo `CA-001.1` a `CA-001.5` e guardrail `CA-000.3`.
  - Criar dataset inicial [evals/datasets/triage.json](evals/datasets/triage.json).
  - Validar fluxo ponta a ponta na UI Streamlit (incluindo retomada de `thread_id` via Postgres e trace no LangSmith com CPF mascarado quando habilitado).

## Passo 2 — Agente de Cambio (AwesomeAPI)

Baseado em [docs/specs/SPEC-002-agente-cambio.md](docs/specs/SPEC-002-agente-cambio.md).

- Implementar [src/services/exchange_service.py](src/services/exchange_service.py):
  - Cliente `httpx` com timeout `8.0s` para `https://economia.awesomeapi.com.br/json/last/{CURRENCY}-BRL`.
  - Normalizacao de codigos ISO e aliases em portugues (padrao `USD-BRL`) e excecoes `UnsupportedCurrencyError` / `ExchangeAPIUnavailableError`.
- Implementar [src/agents/exchange_agent.py](src/agents/exchange_agent.py) e conectar ao `StateGraph`:
  - No agentico (tool-calling) com acesso exclusivo a `get_exchange_rate`, `transfer_to_credit` e `end_conversation`.
  - Apresentacao clara dos valores em BRL, guardrails pre/post de Cambio (`OUT_EXCHANGE_TOOL_GROUNDING` com retry corretivo + fallback) e encerramento amigavel do atendimento especifico de cotacao.
- **Validacao do Passo 2**
  - Criar e rodar [tests/unit/test_exchange_service.py](tests/unit/test_exchange_service.py) (com `respx` para 200, 404, 503 e timeout) e [tests/integration/test_exchange_flow.py](tests/integration/test_exchange_flow.py) validando o primeiro **handoff implicito** (`triage -> exchange`).
  - Criar dataset [evals/datasets/exchange.json](evals/datasets/exchange.json).

## Passo 3 — Agente de Credito

Baseado em [docs/specs/SPEC-003-agente-credito.md](docs/specs/SPEC-003-agente-credito.md).

- Implementar [src/agents/credit_agent.py](src/agents/credit_agent.py) e conectar ao `StateGraph`:
  - Tools exclusivas: `check_credit_limit`, `request_credit_limit_increase`, `transfer_to_interview`, `transfer_to_exchange` e `end_conversation`.
  - Regras deterministicas na tool de aumento: validacao de valor (`> limite_atual`), criacao em `data/solicitacoes_aumento_limite.csv` (`status_pedido = "pendente"`, ISO 8601), checagem em `data/score_limite.csv`, consolidacao para `"aprovado"` (atualizando `limite_atual` em `data/clientes.csv`) ou `"rejeitado"` (salvando `pending_limit_request`).
  - Oferta natural de entrevista de credito apos rejeicao e encerramento/redirecionamento caso o cliente recuse.
  - Suporte a reanalise automatica quando receber retorno do Agente de Entrevista com `pending_limit_request`.
  - Guardrails pre/post de Credito (`IN_CREDIT_ANTI_IDOR`, `OUT_CREDIT_TOOL_GROUNDING` + CPF sempre injetado do estado autenticado).
- **Validacao do Passo 3**
  - Criar e rodar [tests/unit/test_credit_rules.py](tests/unit/test_credit_rules.py) e [tests/integration/test_credit_flow.py](tests/integration/test_credit_flow.py) cobrindo `CA-003.1` a `CA-003.5`.
  - Criar dataset [evals/datasets/credit.json](evals/datasets/credit.json).

## Passo 4 — Agente de Entrevista de Credito e Ciclo de Reanalise

Baseado em [docs/specs/SPEC-004-agente-entrevista-credito.md](docs/specs/SPEC-004-agente-entrevista-credito.md).

- Implementar [src/domain/scoring.py](src/domain/scoring.py):
  - Normalizacao de sinonimos (`tipo_emprego` e `tem_dividas`), bucket de dependentes (`0`, `1`, `2`, `"3+"`), formula ponderada oficial e clamp obrigatorio `0..1000`.
- Implementar [src/agents/interview_agent.py](src/agents/interview_agent.py) e conectar ao `StateGraph`:
  - Coleta conversacional dos 5 atributos sem repeticoes desnecessarias.
  - Tools exclusivas: `submit_credit_interview` (calcula score, persiste em `data/clientes.csv` e executa handoff implicito `Command(goto="credit")` no mesmo turno), `cancel_interview_to_credit` e `end_conversation`, protegidas pelos guardrails pre/post (`IN_INTERVIEW_AUTH_REQUIRED` e `OUT_INTERVIEW_TOOL_GROUNDING`).
- **Validacao do Passo 4**
  - Criar e rodar [tests/unit/test_scoring.py](tests/unit/test_scoring.py) e [tests/integration/test_credit_interview_loop.py](tests/integration/test_credit_interview_loop.py) cobrindo o fluxo completo rejeicao -> entrevista -> atualizacao de score -> reanalise -> aprovacao (`CA-004.1` a `CA-004.4`).
  - Criar datasets [evals/datasets/interview.json](evals/datasets/interview.json) e [evals/datasets/e2e_handoffs.json](evals/datasets/e2e_handoffs.json).

## Passo 5 — Evals por Agente, Polimento da UI, Qualidade Final e README.md

Baseado em [docs/specs/SPEC-005-interface-streamlit-e-qualidade.md](docs/specs/SPEC-005-interface-streamlit-e-qualidade.md), [docs/specs/SPEC-006-observabilidade-e-evals.md](docs/specs/SPEC-006-observabilidade-e-evals.md) e [docs/specs/SPEC-007-guardrails-por-agente.md](docs/specs/SPEC-007-guardrails-por-agente.md).

- Implementar suite de Evals em [evals/evaluators.py](evals/evaluators.py) (evaluators deterministicos `no_persona_leakage`, `expected_tool_calls`, `expected_state_outcome` + LLM-as-a-Judge `factual_grounding` e `tone_and_scope` via `LLM Factory`), dataset adversarial [evals/datasets/adversarial_guardrails.json](evals/datasets/adversarial_guardrails.json) e CLI [evals/run_evals.py](evals/run_evals.py) (`uv run python -m evals.run_evals --agent all --provider google|deepseek`) com suporte a execucao local e registro de experimentos no LangSmith.
- Finalizar [src/ui/app.py](src/ui/app.py) com sidebar colapsavel completa de inspecao: exibicao do provedor/modelo resolvido (`resolve_llm_provider()`), status de observabilidade LangSmith + PII masking, retomada por `thread_id`, telemetria de estado/breakpoint e visualizacao ao vivo dos 3 CSVs.
- Rodar verificacao completa de qualidade (`uv run pytest`, `uv run ruff check .` e validacao do runner de evals) garantindo 100% dos testes passando e zero erros de lint.
- Escrever [README.md](README.md) completo com todas as 6 secoes obrigatorias do desafio (Visao Geral, Arquitetura com diagrama + LangSmith + Guardrails, Funcionalidades, Desafios e Solucoes, Escolhas Tecnicas referenciando `docs/ADR/` e `docs/specs/`, e Tutorial de Execucao, Testes e Evals).
