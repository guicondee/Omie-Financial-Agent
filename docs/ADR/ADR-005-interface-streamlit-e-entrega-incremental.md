# ADR-005: Interface Streamlit com Painel de Inspeção e Entrega Incremental por Agente

- **Status:** Aceito
- **Data:** 2026-11-29
- **Atualização:** 2026-11-29 — A resposta visível ao cliente é escrita com `st.write_stream` (Streamlit), palavra por palavra, somente depois que a `AIMessage` já passou pelos guardrails e foi gravada no estado. Tokens do LLM não são transmitidos. `graph.invoke` permanece síncrono; `graph.stream` não é usado para o chat.
- **Atualização:** 2026-12-01 — Câmbio, Crédito (Passo 3) e Entrevista (Passo 4) viraram loop ReAct. A interface não muda: o chat continua recebendo só a frase final aprovada pelos guardrails, e o painel segue lendo `clientes.csv` e `solicitacoes_aumento_limite.csv`.
- **Decisores:** Equipe Banco Ágil

---

## Contexto

O enunciado exige uma interface de usuário simples para testes (sugerindo explicitamente **Streamlit**) que permita simular um atendimento bancário completo. Ao mesmo tempo, o time decidiu construir o sistema de forma incremental — **um agente por vez, já integrado à UI desde o início** — para validar memória no Postgres, breakpoints e handoffs implícitos a cada etapa.

---

## Decisão

Adotaremos **Streamlit** (`src/ui/app.py`) como interface única integrada diretamente ao grafo LangGraph (sem camada HTTP intermediária desnecessária), com duas áreas bem separadas:

1. **Área principal — Chat do Banco Ágil (experiência do cliente):**
   - Simula um atendimento bancário limpo com um único assistente (preservando a ilusão de handoff implícito).
   - Cada fala nova do assistente aparece com `st.write_stream` (Streamlit) sobre o texto já aprovado, não sobre tokens do modelo.
   - Mantém `thread_id` (persistido em `st.session_state` e opcionalmente selecionável/recarregável) conectado ao `PostgresSaver`.
   - Detecta automaticamente se o grafo está aguardando retomada de breakpoint (`snapshot.next` / `snapshot.tasks` com `interrupts`) para enviar `Command(resume=user_input)`, ou se deve iniciar/continuar um turno normal com `{"messages": [HumanMessage(...)]}`.
   - Bloqueia o campo de entrada quando `session_ended == True` e oferece botão **"Iniciar Novo Atendimento"** (gerando novo `thread_id`).
2. **Sidebar colapsável — Painel de Inspeção / Avaliação (modo técnico):**
   - Exibe o provedor de LLM resolvido e o modelo ativo (DeepSeek quando `DEEPSEEK_API_KEY` existe; Gemini `gemini-2.5-flash` somente como fallback). Não há seletor manual.
   - Exibe o `thread_id` atual, agente interno ativo (`active_agent`), status de autenticação, tentativas usadas (`auth_attempts/3`), dados do cliente autenticado (limite e score atuais) e visualização em tempo real das linhas de `clientes.csv` e `solicitacoes_aumento_limite.csv`.
   - Permite a quem avalia o projeto verificar facilmente que os handoffs implícitos e as escritas nos CSVs estão ocorrendo corretamente, sem poluir a conversa do cliente.
3. **Estratégia de entrega incremental (fatias verticais):**
   - **Passo 0 (concluído em 2026-11-29):** Fundação (`pyproject.toml`, Docker Compose Postgres, LLM Factory, CSVs + Repositories, esqueleto do grafo, observabilidade, guardrails e UI Streamlit). Ver `SPEC-000`.
   - **Passo 1 (concluído em 2026-11-29):** Agente de Triagem ponta a ponta na UI, com nós `triage` + `triage_wait`. Ver `SPEC-001`.
   - **Passo 2 (concluído em 2026-11-29):** Agente de Câmbio ponta a ponta, com AwesomeAPI e handoff implícito da Triagem. Ver `SPEC-002`.
   - **Passo 3 (concluído em 2026-11-29; loop ReAct em 2026-12-01):** Agente de Crédito ponta a ponta, com consulta de limite, pedido em `solicitacoes_aumento_limite.csv`, oferta de entrevista e reanálise após a entrevista. Ver `SPEC-003`.
   - **Passo 4 (concluído em 2026-11-30):** Agente de Entrevista de Crédito ponta a ponta, com fórmula de score e retorno ao Crédito. Ver `SPEC-004`.
   - **Passo 5 (concluído em 2026-11-30):** Painel de inspeção, evals, `pytest`, `ruff` e `README.md`. Ver `SPEC-005` e `SPEC-006`.

---

## Alternativas Consideradas

### Alternativa A: Backend FastAPI separado + Frontend Streamlit
- **Prós:** Separação física entre API e UI.
- **Contras:** Adiciona sobrecarga de serialização de eventos/breakpoints, dois processos para gerenciar na execução local e maior complexidade sem benefício proporcional ao escopo do desafio.

### Alternativa B: Streamlit minimalista sem painel de inspeção
- **Prós:** Menos código de UI.
- **Contras:** Dificulta para o avaliador comprovar visualmente o agente ativo, o funcionamento dos breakpoints no Postgres e a atualização em tempo real dos CSVs.

---

## Consequências

### Positivas
- **Feedback rápido desde o Passo 0:** cada agente é validado manualmente na UI assim que implementado.
- **Experiência de demonstração superior:** combina chat natural (sem vazamento de arquitetura) com transparência total na sidebar técnica.
- **Execução local simples:** apenas `docker compose up -d` e `streamlit run src/ui/app.py`.

### Negativas / Trade-offs
- O modelo de reexecução completa de script do Streamlit exige cuidado para manter o pool de conexões do `PostgresSaver` em cache (`@st.cache_resource`) e evitar duplicação de mensagens no histórico visual.

---

## Referências

- `docs/specs/SPEC-005-interface-streamlit-e-qualidade.md`
- `docs/ADR/ADR-001-orquestracao-hibrida-langgraph-langchain.md`
- `docs/ADR/ADR-002-persistencia-hibrida-postgres-checkpoints-e-csv.md`
