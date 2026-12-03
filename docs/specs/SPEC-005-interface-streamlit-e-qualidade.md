# SPEC-005: Interface Streamlit, Estratégia de Testes e Checklist de Entrega

- **Fase de Execução:** Passo 0 (esqueleto) -> evoluída a cada passo -> polida no Passo 5
- **ADRs Relacionados:** `ADR-002`, `ADR-003`, `ADR-005`, `ADR-006`, `ADR-007`
- **Dependências de Spec:** `SPEC-000` a `SPEC-004`, `SPEC-006`, `SPEC-007`
- **Status:** Implementada (Passo 5 concluído em 2026-11-30 — painel de inspeção, `README.md` e suíte `pytest` + `ruff`)

---

## 1. Objetivo e Escopo

Especificar:

1. O comportamento funcional e técnico da interface de testes em **Streamlit** (`src/ui/app.py`).
2. A matriz de testes automatizados (`pytest`) cobrindo as SPECs `000` a `004`.
3. O checklist de conformidade final do repositório e do `README.md` frente a todos os requisitos do desafio.

---

## 2. Contrato da Interface Streamlit (`src/ui/app.py`)

### 2.1. Gerenciamento de Recursos e Sessão
- **Cache de infraestrutura (`@st.cache_resource`):** o pool de conexões PostgreSQL (`ConnectionPool`) e o `PostgresSaver` são inicializados uma única vez por processo Streamlit, evitando vazamento de conexões a cada rerun.
- **Compilação do grafo:** vinculada ao checkpointer em cache e ao provedor resolvido por `resolve_llm_provider()` (DeepSeek se houver chave; Gemini somente no fallback).
- **Identificação da sessão (`thread_id`):**
  - Gerado automaticamente como UUID v4 ao abrir o app pela primeira vez.
  - Pode ser copiado ou reinserido manualmente na sidebar ("Carregar Sessão por Thread ID") para demonstrar recuperação real de histórico e breakpoints diretamente do PostgreSQL após recarregar o navegador.

### 2.2. Ciclo de Execução de Turnos (Chat Principal)
1. **Abertura de nova sessão:**
   - Ao iniciar um `thread_id` novo, dispara a invocação inicial do grafo para que a Triagem apresente a saudação inicial do Banco Ágil e pause no primeiro breakpoint (`interrupt()`).
2. **Envio de mensagem pelo usuário (`st.chat_input`):**
   - Exibe imediatamente a mensagem do usuário no chat.
   - Não há indicador de carregamento. O Streamlit não oferece reticências animadas no chat, então a espera fica silenciosa até a resposta.
   - Consulta `snapshot = graph.get_state(config)`:
     - Se houver `interrupt` pendente -> executa `graph.invoke(Command(resume=prompt), config=config)`.
     - Caso contrário -> executa `graph.invoke({"messages": [HumanMessage(content=prompt)]}, config=config)`.
   - A execução continua síncrona com `graph.invoke`. Não se usa `graph.stream()` nem tokens do LLM: a frase do cliente só existe depois dos guardrails de saída.
   - As `AIMessage` novas (já persistidas no estado) são exibidas com `st.write_stream` do **Streamlit**, palavra por palavra. Em seguida a página faz `st.rerun()` para alinhar histórico, sidebar e breakpoint sem duplicar a bolha.
   - O mesmo efeito vale para a saudação da sessão nova e para qualquer agente, porque o texto sai do estado do grafo.
   - O histórico estável renderiza apenas mensagens voltadas ao cliente (`HumanMessage` e `AIMessage` com texto visível, mais payloads de `interrupt` quando aplicável), **nunca** exibindo `ToolMessage` ou nomes internos de agentes no chat principal.
3. **Encerramento da sessão:**
   - Quando `snapshot.values.get("session_ended") == True`, desabilita o `st.chat_input`, exibe aviso visual discreto de atendimento encerrado e destaca o botão **"Iniciar Novo Atendimento"** (que gera um novo `thread_id`).
4. **Tratamento visual de erros:**
   - Se ocorrer `LLMConfigurationError` (chave de API não configurada) ou falha de conexão com PostgreSQL, exibe `st.error` claro explicando qual variável/serviço verificar, sem expor traceback bruto.

### 2.3. Sidebar Colapsável — Painel de Inspeção (Modo Avaliação)
- **Provedor LLM (somente leitura):** mostra o provedor resolvido (`deepseek` ou `google`) e o modelo ativo (`DEEPSEEK_MODEL` ou `gemini-2.5-flash`). Não há seletor.
- **Controles de Sessão:**
  - Exibição do `thread_id` atual + botão **"Iniciar Novo Atendimento"**.
  - Campo **"Retomar Thread ID"** para demonstrar persistência no PostgreSQL.
- **Telemetria da Sessão (somente leitura):**
  - Status do Checkpointer (`PostgreSQL` ou `Memory`).
  - Status de Observabilidade LangSmith (`Ativo` com nome do projeto e indicação de PII Masking, ou `Desativado`).
  - Agente interno ativo (`triage`, `credit`, `interview`, `exchange`) e etapa atual da Triagem (`triage_step`).
  - Status de autenticação (`Sim` / `Não`) e contador `auth_attempts` (`0/3` a `3/3`).
  - Status de Breakpoint (`Pausado aguardando entrada` / `Livre`).
  - Resumo do cliente autenticado (Nome, Limite Atual, Score Atual).
- **Visualizador dos CSVs (expanders):**
  - Leitura ao vivo de `data/clientes.csv`, `data/score_limite.csv` e `data/solicitacoes_aumento_limite.csv` para comprovar atualizações em tempo real durante a demonstração.

---

## 3. Matriz de Testes Automatizados (`pytest`)

Todos os testes devem rodar sem chamadas externas reais (usando `InMemorySaver`, CSVs em `tmp_path` e `respx` para AwesomeAPI). Os nós ReAct (câmbio, crédito e entrevista) recebem o modelo roteirizado `Scripted` de `tests/integration/scripted_llm.py`, com `tool_call(...)` para simular a escolha de tool. A triagem usa `_FakeTriageLLM` para a extração estruturada.

### 3.1. Testes Unitários (`tests/unit/`)
- [x] `tests/unit/test_normalizers.py` — CPF com/sem máscara, CPFs inválidos, datas `DD/MM/AAAA`, `YYYY-MM-DD`, datas inválidas/futuras (`CA-000.1`).
- [x] `tests/unit/test_repositories.py` — leitura/busca em `clientes.csv`, atualização atômica de score e limite, consulta de faixas em `score_limite.csv`, criação e atualização de status em `solicitacoes_aumento_limite.csv` (`CA-000.2`).
- [x] `tests/unit/test_llm_factory.py` — DeepSeek quando as duas chaves existem, Gemini quando só `GOOGLE_API_KEY` existe, erro sem chaves e erro quando o `provider` explícito não tem chave (`CA-000.4`).
- [x] `tests/unit/test_observability.py` — degradação graciosa do LangSmith e mascaramento de CPF no anonymizer (`CA-006.1`, `CA-006.2`).
- [x] `tests/unit/test_guardrails.py` — prompt injection, anti-IDOR, retry corretivo, fallback seguro, tool grounding e anti-enumeração (`CA-000.3`, `CA-007.1` a `CA-007.7`).
- [x] `tests/unit/test_awesomeapi.py` — `respx` simulando HTTP 200 (`USD`, `EUR`, aliases em português), HTTP 404 (moeda inválida), HTTP 503 e timeout (`CA-002.1` a `CA-002.4`).
- [x] `tests/unit/test_credit_rules.py` — aprovação e rejeição contra `score_limite.csv`, valor inválido sem gravar pedido e faixa de score ausente (`CA-003.2`, `CA-003.3`, `CA-003.5`).
- [x] `tests/unit/test_evals.py` — `no_persona_leakage`, publicação no LangSmith com nome de dataset e atualização de exemplo, `factual_grounding` recebendo o JSON das tools e `run_suite` sem alterar os CSVs oficiais (`CA-006.3`, `CA-006.4`).
- [x] `tests/unit/test_scoring.py` — fórmula exata com todos os pesos (`formal`/`autônomo`/`desempregado`, dependentes `0/1/2/3+`, dívidas `sim`/`não`), normalização de sinônimos e clamp `[0, 1000]` (`CA-004.1`, `CA-004.2`).

### 3.2. Testes de Integração (`tests/integration/`)
- [x] `tests/integration/test_triage_flow.py` — fluxo feliz, 2 erros + 1 acerto, bloqueio na 3ª falha, pedido de saída no meio, intenção antecipada + handoff implícito (`CA-001.1` a `CA-001.5`, `CA-000.3`).
- [x] `tests/integration/test_exchange_flow.py` — handoff Triagem -> Câmbio, resposta com cotação, erro de API tratado e encerramento (`CA-002.5`).
- [x] `tests/integration/test_credit_flow.py` — consulta de limite, aumento aprovado atualizando ambos os CSVs, aumento rejeitado oferecendo entrevista, aceite e recusa, valor inválido, anti-IDOR e reanálise após o sinal `reanalyze_limit` (`CA-003.1` a `CA-003.5`).
- [x] `tests/integration/test_retry_tool_metadata.py` — tool chamada na volta de correção do guardrail entra no metadata da mensagem final, em crédito e câmbio (`CA-003.10`).
- [x] `tests/integration/test_credit_repository_failure.py` — CSV de clientes ilegível no crédito: instabilidade sem exceção e `client_data` preservado (`CA-003.12`).
- [x] `tests/integration/test_credit_interview_loop.py` — pedido rejeitado, entrevista, score 650 em `clientes.csv`, retorno ao Crédito e aprovação; encerramento no meio da entrevista sem alterar o score (`CA-004.3`, `CA-004.4`).

---

## 4. Checklist de Entrega e `README.md` (Requisitos do PDF)

Antes de encerrar o Passo 5, validar obrigatoriamente:

- [x] **Código organizado por módulos** (`config`, `domain`, `repositories`, `services`, `agents`, `ui`, `tests`).
- [x] **Arquivos CSV oficiais presentes e funcionais** (`clientes.csv`, `score_limite.csv`, `solicitacoes_aumento_limite.csv` com as 5 colunas exatas).
- [x] **Handoffs implícitos verificados** em todos os fluxos (nenhuma menção a nomes internos de agentes nas respostas ao cliente).
- [x] **Encerramento de sessão funcional** em todos os 4 agentes (`build_end_command`).
- [x] **PostgreSQL + Checkpoints/Breakpoints** via `docker compose up -d`, com fallback para memória se o banco não estiver no ar.
- [x] **Observabilidade LangSmith + PII Masking + Evals por agente** configurados conforme `SPEC-006` (com degradação graciosa sem API key).
- [x] **Guardrails de entrada e saída por agente** (`src/guardrails/`) implementados e validados conforme `SPEC-007` (prompt injection, anti-IDOR, anti-enumeração, anti-vazamento de persona e grounding de tools).
- [x] **Suíte `pytest` 100% passando** e `ruff check` sem erros.
- [x] **`README.md` contendo as 6 seções obrigatórias do desafio:**
  1. Visão Geral do projeto.
  2. Arquitetura do sistema (diagrama, agentes, fluxos, breakpoints no Postgres, observabilidade LangSmith e manipulação dos CSVs).
  3. Funcionalidades implementadas.
  4. Desafios enfrentados e como foram resolvidos.
  5. Escolhas técnicas e justificativas (referenciando os ADRs em `docs/ADR/`).
  6. Tutorial de execução, testes (`pytest`) e evals (`evals.run_evals`).
