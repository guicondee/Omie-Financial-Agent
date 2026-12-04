# ADR-006: Observabilidade com LangSmith, Mascaramento de PII e Evals por Agente

- **Status:** Aceito
- **Data:** 2026-11-29
- **Atualização:** 2026-11-30 — O runner `uv run python -m evals.run_evals` executa os datasets em CSV temporário e marca cada turno com `source:eval`. O experimento no LangSmith registra a nota dessa execução. O Studio continua separado, via `uv run langgraph dev`, sem o Postgres do chat.
- **Atualização:** 2026-12-01 — Todos os datasets têm `titulo` em português. `descricao` existe em crédito, câmbio e entrevista (nos demais, o runner usa `grounding_reference`). Esses campos vão para o LangSmith junto com `grupo` (em português). Ao publicar, os exemplos que já existem no dataset recebem `titulo`, `descricao` e `grupo` novos com `update_example`, sem criar duplicatas. O runner exige chave de modelo e roda o juiz em toda execução. Sem chave, o comando termina com código 2.
- **Atualização:** 2026-12-03 — A publicação dos datasets passou a mascarar CPF. O `Client` vem de `build_langsmith_client` e seu anonymizer cobre as runs do experimento. Esse anonymizer não age em exemplos de dataset nem em comentários de feedback, então o runner aplica `mask_cpf_in_text` a esses textos quando `LANGSMITH_MASK_PII=true`. O escopo de tools da entrevista nos evals passou a usar `return_to_credit`, o nome real da tool.
- **Decisores:** Equipe Banco Ágil

---

## Contexto

Sistemas multiagente com LLMs possuem comportamentos não determinísticos que não são totalmente cobertos por testes unitários com mocks (`pytest`). Para operar e evoluir o **Banco Ágil** com qualidade de produção, precisamos de duas capacidades complementares:

1. **Observabilidade fim a fim (Tracing):** inspecionar a execução completa de cada turno no `StateGraph` (roteamento, breakpoints `interrupt()`/`resume`, handoffs implícitos, chamadas de tools, latência, tokens e erros) agrupada por conversa (`thread_id`), sem expor dados sensíveis do cliente (CPF) em ferramentas externas.
2. **Avaliação contínua (Evals por agente):** medir objetivamente o comportamento real de cada agente. O chat usa **DeepSeek** e cai para **Google Gemini** apenas sem `DEEPSEEK_API_KEY`. Os evals ainda podem forçar um provedor com `--provider` para comparar regressões de prompt, vazamento de persona, alucinações numéricas e chamadas incorretas de ferramentas.

---

## Decisão

Adotaremos **LangSmith** como plataforma de observabilidade e avaliação, combinado com **evaluators próprios** construídos sobre o SDK `langsmith` e a nossa `LLM Factory`:

1. **Tracing nativo e opcional (degradação graciosa):**
   - Ativado declarativamente via `.env` (`LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT=banco-agil`).
   - Se `LANGSMITH_TRACING=false` ou `LANGSMITH_API_KEY` estiver ausente, o sistema opera 100% normalmente sem erros nem bloqueios (essencial para avaliadores rodando localmente sem conta LangSmith).
   - Toda invocação do grafo recebe `RunnableConfig` enriquecido via `src/config/observability.py` contendo `metadata={"thread_id": ..., "llm_provider": ..., "active_agent": ...}` e `tags=[f"provider:{provider}", f"agent:{active_agent}", ...]` para agrupamento automático na aba **Threads** do LangSmith.
2. **Proteção de PII nos traces (boas práticas bancárias / LGPD):**
   - Configuraremos um `anonymizer` no cliente LangSmith (`langsmith.anonymizer.create_anonymizer`) aplicando regex para mascarar CPFs (formatados ou 11 dígitos) como `***.***.***-**` antes do envio dos payloads de trace.
3. **Evals híbridos por agente em `evals/` (zero biblioteca externa extra):**
   - **Evaluators determinísticos (Python puro, custo zero).** No LangSmith a coluna sai em português:
     - `no_persona_leakage` → `sem_vazamento_de_persona` — nenhuma resposta cita nomes internos de agentes ou termos de handoff.
     - `expected_tool_calls` → `ferramentas_esperadas` — as tools esperadas foram invocadas dentro do escopo.
     - `expected_state_outcome` → `estado_final` — `authenticated`, `active_agent`, `session_ended`, `end_reason`, `score`, `limit`, `pending_limit_request`, `request_status` e `auth_attempts`, quando o caso os especifica.
   - **Evaluators qualitativos (LLM-as-a-Judge via `LLM Factory` + Pydantic `with_structured_output`):**
     - `factual_grounding` → `fidelidade_aos_numeros` — compara cotação, limite e score da frase com o JSON em `tool_results` (não só com a lista de nomes).
     - `tone_and_scope` → `tom_e_escopo` — tom respeitoso/objetivo, português e aderência ao escopo do agente. O raciocínio do juiz sai em português.
   - **Datasets versionados no repositório (`evals/datasets/`):** um dataset por agente (`triage.json`, `exchange.json`, `credit.json`, `interview.json`) mais cenários multiagente (`e2e_handoffs.json`) e casos de ataque (`adversarial_guardrails.json`), executáveis via `uv run python -m evals.run_evals --agent <nome|all>`. Sem `--provider`, a factory resolve DeepSeek e, na ausência da chave, Gemini. `--provider deepseek|google` força o provedor e exige a chave correspondente.
4. **LangGraph Studio para inspeção local do grafo:**
   - `langgraph.json` aponta para `src/agents/graph.py:graph`.
   - `uv run langgraph dev` sobe a API em `http://127.0.0.1:2024` e abre o Studio.
   - Essa instância não usa o PostgreSQL do atendimento. O Streamlit segue com `PostgresSaver`. O runner de evals (`evals/run_evals.py`) publica a nota local e não substitui o Studio.

---

## Alternativas Consideradas

### Alternativa A: Langfuse ou Arize Phoenix (self-hosted)
- **Prós:** Open-source e executáveis localmente via Docker.
- **Contras:** Adicionam múltiplos containers extras ao `docker-compose.yml` (UI, worker, banco/ClickHouse) e instrumentação manual via OpenTelemetry, aumentando o peso do ambiente local frente à integração zero-boilerplate do LangSmith com LangGraph.

### Alternativa B: Bibliotecas adicionais de avaliação (`openevals` / `agentevals`)
- **Prós:** Templates prontos de evaluators.
- **Contras:** Adicionam dependências extras frequentemente acopladas a provedores específicos (ex.: OpenAI), enquanto evaluators próprios sobre o SDK `langsmith` + nossa `LLM Factory` funcionam nativamente com **Google Gemini** e **DeepSeek** e refletem exatamente as regras de negócio do Banco Ágil.

---

## Consequências

### Positivas
- **Zero nova dependência pesada:** apenas declaramos explicitamente `langsmith` no `pyproject.toml`.
- **Comparabilidade direta entre modelos:** permite rodar o mesmo dataset com `--provider google` e `--provider deepseek` e comparar acurácia, latência e custo no LangSmith.
- **Privacidade por padrão:** CPFs são mascarados antes de sair do ambiente local para a telemetria.
- **Evolução incremental:** cada agente entregue nos Passos 1 a 4 já nasce acompanhado do seu dataset de evals.
- **Leitura no LangSmith em português:** cada caso aparece com o título e a descrição escritos para o time do Banco Ágil, o que facilita localizar um caso ao comparar execuções.

### Negativas / Trade-offs
- Evals com LLM-as-a-Judge consomem tokens reais da API (Google/DeepSeek) e, portanto, são executados sob demanda (`evals.run_evals`), separados da suíte rápida e offline `pytest`.

---

## Referências

- `docs/specs/SPEC-006-observabilidade-e-evals.md`
- `docs/specs/SPEC-000-arquitetura-core-estado-e-dados.md`
- `docs/ADR/ADR-003-llm-factory-google-e-deepseek.md`
