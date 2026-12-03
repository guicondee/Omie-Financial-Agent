# ADR-007: Guardrails de Entrada e Saída por Agente (Padrão Sandwich)

- **Status:** Aceito
- **Data:** 2026-11-29
- **Atualização:** 2026-11-30 — Triagem, Crédito, Entrevista e Câmbio entregam a resposta por `execute_with_output_retry` com um retry da factory. Sem violação, o modelo não é chamado de novo.
- **Atualização:** 2026-12-01 — No câmbio, no crédito e na entrevista, o retry de saída é outra volta do mesmo modelo com as tools ainda ligadas. Só a triagem segue com a reescrita pela factory (`build_llm_retry`). O guardrail recusa `R$` que não esteja no JSON da tool do turno. As tools chamadas no retry entram no metadata da mensagem final, para que evals e juiz vejam a consulta.
- **Decisores:** Equipe Banco Ágil

---

## Contexto

Em um sistema bancário multiagente, confiar apenas em instruções de *system prompt* não é suficiente para impedir falhas críticas de segurança e conformidade, tais como:

1. **Prompt Injection / Jailbreak:** tentativas de sobrescrever instruções, extrair o *system prompt* ou listar dados internos (`clientes.csv`).
2. **IDOR (acesso a dados de terceiros):** cliente autenticado tentando consultar limite ou alterar score informando o CPF de outro cliente na mensagem.
3. **Enumeração de contas:** respostas na Triagem que revelem separadamente se um CPF existe na base antes da autenticação completa.
4. **Vazamento de persona / arquitetura interna:** exposição de nomes internos de agentes ("Agente de Crédito", "Agente de Triagem"), nomes de arquivos CSV, tracebacks ou menções a handoff.
5. **Alucinação sem execução de tool:** agente informando cotação de moeda, aprovação de aumento de limite ou novo score sem ter chamado a respectiva ferramenta obrigatória.

---

## Decisão

Adotaremos o padrão **Guardrail Sandwich (Input Guardrail → Agente → Output Guardrail)** implementado em uma camada modular dedicada (`src/guardrails/`), com regras **globais** e **específicas por agente**:

1. **Camada determinística primeiro (baixa latência, custo zero em tokens):**
   - Todas as verificações de entrada e saída executam em Python puro (Pydantic, regex, inspeção de estado e histórico de `ToolMessage` do turno), evitando chamadas extras de LLM em caminhos normais.
   - Zero bibliotecas externas adicionais necessárias.
2. **Integração limpa via middleware/wrapper (`src/guardrails/`) compatível com `interrupt()`:**
   - Cada agente (`triage`, `exchange`, `credit`, `interview`) utiliza `run_input_guardrails(agent_name, user_text, state)` antes do processamento e `run_output_guardrails(agent_name, response_text, state, turn_tool_calls)` antes de entregar a resposta final ao cliente.
   - Mantém o `StateGraph` enxuto e cobre os loops ReAct do câmbio, do crédito e da entrevista e os passos com `interrupt()` da triagem.
3. **Política de ação em violações:**
   - **Input Guardrail violado:** bloqueia imediatamente antes de invocar o LLM, registra evento de segurança no log estruturado + trace LangSmith (`guardrail:input_blocked`) e retorna uma resposta educada mantendo o cliente dentro do escopo do Banco Ágil.
   - **Output Guardrail violado:** realiza **1 retry corretivo** no LLM passando o motivo específico da violação como instrução interna corretiva (ex.: reescrever sem mencionar nomes internos de agentes ou executar a tool obrigatória); caso a violação persista após o retry, aplica um **fallback seguro determinístico** e registra o evento (`guardrail:output_fallback`).
4. **Defesa anti-IDOR estrutural:**
   - Além da detecção no Input Guardrail de tentativas de consultar CPF de terceiros, nenhuma tool pós-autenticação (`check_credit_limit`, `request_credit_limit_increase`, `submit_credit_interview`) aceita `cpf` como argumento do LLM — o CPF é sempre injetado exclusivamente a partir do estado autenticado (`client_data["cpf"]`).
5. **Instrumentação no LangSmith:**
   - Os executores de guardrail são decorados com `@traceable(name="guardrail:input")` e `@traceable(name="guardrail:output")`, dando visibilidade total de bloqueios, retries e fallbacks no dashboard de observabilidade.

---

## Alternativas Consideradas

### Alternativa A: Guardrails baseados em chamadas de LLM dedicadas (Input LLM + Output LLM)
- **Prós:** Alta flexibilidade semântica para textos abertos.
- **Contras:** Triplica a latência e o consumo de tokens em cada turno de atendimento, quando quase todas as invariantes bancárias do desafio são verificáveis de forma determinística.

### Alternativa B: Apenas sanitização determinística na saída (sem retry corretivo)
- **Prós:** Latência mínima mesmo em violações.
- **Contras:** Pode entregar respostas genéricas de fallback quando um único retry corretivo teria preservado uma resposta natural e útil ao cliente.

### Alternativa C: Criar 8 nós explícitos extras no `StateGraph` (pre/post para cada agente)
- **Prós:** Nós visíveis individualmente no grafo.
- **Contras:** Aumenta boilerplate, dificulta o ciclo interno de `interrupt()`/`resume` da Triagem e duplica lógica de roteamento; o wrapper com `@traceable` já expõe cada guardrail como span próprio no LangSmith.

---

## Consequências

### Positivas
- **Segurança em profundidade:** proteção determinística contra prompt injection, bypass de autenticação, IDOR, enumeração de conta, vazamento de persona e alucinação sem tool.
- **Sem aumento de latência quando a primeira frase passa:** guardrails rodam em poucos milissegundos sem tokens extras; o retry ocorre apenas em violação real.
- **Alta testabilidade:** todas as regras de entrada e saída são funções puras testáveis via `pytest` e validadas por casos adversariais (*red-teaming*) nos Evals (`SPEC-006`).

### Negativas / Trade-offs
- Regras baseadas em regex para prompt injection exigem curadoria cuidadosa para evitar falsos positivos em mensagens legítimas (mitigado com padrões precisos e cobertura de testes unitários de falsos positivos).
- **Latência no retry de `R$`:** no câmbio e no crédito, a primeira frase que cita um valor sem tool é recusada e exige outra volta do modelo. Em um trace real, o primeiro rascunho foi recusado, o retry com tools passou e o turno ficou mais lento. A alternativa de reduzir isso é o prompt pedir a tool antes de citar valor, o que ainda não foi feito.

---

## Referências

- `docs/specs/SPEC-007-guardrails-por-agente.md`
- `docs/specs/SPEC-006-observabilidade-e-evals.md`
- `docs/ADR/ADR-001-orquestracao-hibrida-langgraph-langchain.md`
- `docs/ADR/ADR-006-observabilidade-langsmith-e-evals-por-agente.md`
