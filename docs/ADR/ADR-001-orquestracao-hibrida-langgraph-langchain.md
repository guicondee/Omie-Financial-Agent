# ADR-001: Orquestração Híbrida com LangGraph Único e Triagem Step-by-Step em LangChain

- **Status:** Aceito
- **Data:** 2026-11-29
- **Atualização:** 2026-11-30 — Passos 1 a 4. A Triagem usa `triage` + `triage_wait`. Câmbio, Crédito e Entrevista executam as regras de negócio em Python e registram `TurnToolExecution`. O score da entrevista não é calculado pelo modelo. O retorno ao Crédito usa `pending_intent="reanalyze_limit"`.
- **Decisores:** Equipe Banco Ágil

---

## Contexto

O sistema de atendimento do **Banco Ágil** exige quatro agentes especializados com responsabilidades estritamente isoladas:

1. **Agente de Triagem** — fluxo altamente determinístico e sequencial (saudação, coleta de CPF, coleta de data de nascimento, autenticação contra `clientes.csv`, limite rigoroso de 3 tentativas consecutivas e roteamento por intenção).
2. **Agente de Crédito** — interação conversacional mais aberta para consulta de limite e solicitação de aumento de limite.
3. **Agente de Entrevista de Crédito** — entrevista conversacional estruturada para coleta de 5 variáveis financeiras, recálculo determinístico de score e retorno ao Agente de Crédito.
4. **Agente de Câmbio** — consulta em tempo real de cotação de moedas via API externa.

Além disso, o desafio impõe três restrições arquiteturais críticas:

- **Handoff implícito:** transições entre agentes devem ser invisíveis ao cliente (percepção de um único atendente do Banco Ágil).
- **Segurança de acesso:** nenhum agente de negócio pode responder antes da autenticação bem-sucedida.
- **Encerramento global:** qualquer agente deve poder finalizar a sessão imediatamente quando o cliente solicitar o fim da conversa.

---

## Decisão

Adotaremos **um único `StateGraph` em LangGraph** como orquestrador central de toda a conversa, combinando dois estilos de implementação de nós conforme a natureza de cada agente:

1. **Agente de Triagem como fluxo step-by-step com LangChain dentro do grafo LangGraph:**
   - Utiliza chains LangChain com saída estruturada (`with_structured_output` + Pydantic) apenas para interpretar linguagem natural (extração de CPF, data de nascimento, intenção ou pedido de encerramento).
   - O avanço de etapas (`greet` -> `cpf` -> `dob` -> `intent`), a validação contra `clientes.csv`, a contagem exata de falhas (`auth_attempts`, máximo 3) e as pausas entre perguntas (`interrupt()`) são controlados deterministicamente em Python.
2. **Agentes de Câmbio, Crédito e Entrevista como nós agênticos (ReAct / tool-calling) no mesmo `StateGraph`:**
   - Cada nó recebe apenas o seu `system prompt` específico (com a mesma persona unificada do Banco Ágil) e apenas as `tools` pertencentes ao seu escopo, somadas à tool global `end_conversation`.
3. **Roteamento e Handoff Implícito via `Command(goto=..., update=...)`:**
   - Um roteador de entrada determinístico verifica `session_ended`, `authenticated` e `active_agent`, impedindo tecnicamente (por código, não apenas por prompt) qualquer acesso a `credit`, `interview` ou `exchange` enquanto `authenticated == False`.
   - Quando ocorre transferência (ex.: `triage -> exchange`, `triage -> credit`, `credit -> interview`, `interview -> credit`), o nó retorna `Command(goto=target_agent, update={...})` no mesmo ciclo de execução sempre que já houver contexto suficiente, evitando turnos artificiais ou exposição da troca interna.
4. **Guardrails de Entrada e Saída por Agente (Padrão Sandwich — `ADR-007` / `SPEC-007`):**
   - Cada agente é envolvido por `run_input_guardrails` (antes do processamento: limites, prompt injection, invariantes de sessão/auth e anti-IDOR) e `execute_with_output_retry` (depois do processamento: zero vazamento de persona/CSVs, anti-enumeração na Triagem e *tool grounding* nos agentes de negócio, com 1 retry corretivo + fallback determinístico seguro), compatível inclusive com os `interrupt()` da Triagem.

---

## Alternativas Consideradas

### Alternativa A: Triagem em LangChain separada (fora do grafo) chamando LangGraph apenas após autenticação
- **Prós:** Isolamento físico simples entre pré-autenticação e pós-autenticação.
- **Contras:** Quebra a memória unificada por `thread_id` no `PostgresSaver`; dificulta o handoff implícito no mesmo turno quando o cliente já informa o assunto junto da autenticação; duplica lógica de histórico de mensagens e encerramento global.

### Alternativa B: Todos os 4 agentes como nós ReAct livres no LangGraph
- **Prós:** Uniformidade de implementação.
- **Contras:** Deixa a contagem de 3 tentativas e a ordem de coleta da Triagem vulneráveis a alucinações ou desvios do LLM, além de consumir mais tokens em etapas que são essencialmente determinísticas.

### Alternativa C: CrewAI ou Google ADK
- **Prós:** Abstrações prontas para papéis e transferências multiagente.
- **Contras:** Menor controle granular sobre checkpoints persistidos em PostgreSQL e breakpoints dinâmicos (`interrupt()`), além de menor flexibilidade para misturar fluxos determinísticos step-by-step e nós agênticos no mesmo grafo.

---

## Consequências

### Positivas
- **Confiabilidade na segurança:** o bloqueio pré-autenticação e o limite de 3 tentativas são garantidos por código determinístico e testáveis sem depender da variabilidade do LLM.
- **Memória única ponta a ponta:** todas as mensagens e o estado da sessão compartilham o mesmo `thread_id` no PostgreSQL desde a primeira saudação.
- **Handoff verdadeiramente invisível:** transições acontecem internamente via `Command(goto=...)` mantendo o histórico contínuo.
- **Isolamento de escopo verificável:** cada agente enxerga apenas suas próprias tools.

### Negativas / Trade-offs
- Exige atenção ao ciclo de retomada de `interrupt()` versus invocação padrão na camada de interface (Streamlit), mitigado pela especificação explícita em `SPEC-000` e `SPEC-005`.
- Maior disciplina na modelagem do `BankAgentState` para evitar acoplamento excessivo entre nós.

---

## Referências

- `docs/specs/SPEC-000-arquitetura-core-estado-e-dados.md`
- `docs/specs/SPEC-001-agente-triagem.md`
- `docs/specs/SPEC-007-guardrails-por-agente.md`
- `docs/ADR/ADR-002-persistencia-hibrida-postgres-checkpoints-e-csv.md`
- `docs/ADR/ADR-007-guardrails-entrada-e-saida-por-agente.md`
