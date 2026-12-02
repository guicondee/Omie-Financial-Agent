# ADR-003: LLM Factory Multi-Provedor para Google Gemini e DeepSeek

- **Status:** Aceito
- **Data:** 2026-11-29
- **Atualização:** 2026-11-29 — DeepSeek é o provedor padrão do chat. Gemini entra somente quando `DEEPSEEK_API_KEY` está ausente. O seletor da sidebar foi removido e `GOOGLE_MODEL` deixou de ser variável de ambiente.
- **Atualização:** 2026-12-01 — Tool calling fica no câmbio, no crédito e na entrevista. A triagem é o único fluxo determinístico. O histórico enviado aos nós ReAct leva só texto, porque o DeepSeek responde HTTP 400 quando há `tool_calls` sem `ToolMessage` correspondente. Os testes de integração usam modelos falsos com `bind_tools` (`_CreditChatLLM`, `_OfflineInterviewModel`, `_FakeTriageLLM`).
- **Decisores:** Equipe Banco Ágil

---

## Contexto

O sistema depende de modelos de linguagem para duas capacidades essenciais:

1. **Extração estruturada confiável (`with_structured_output`)** no Agente de Triagem (CPF, data de nascimento, intenção, pedido de saída).
2. **Tool calling / ReAct no Câmbio, no Crédito e na Entrevista**, com `bind_tools`. A triagem não escolhe tool: ela extrai campos e avança a etapa em Python. O score da entrevista continua em `calculate_credit_score`.

Depender de um único provedor de LLM gera risco operacional durante desenvolvimento e avaliação (limites de cota no free tier, instabilidades regionais ou preferência de chave de API do avaliador).

---

## Decisão

Implementaremos uma **LLM Factory centralizada** em `src/config/llm.py` com **DeepSeek como provedor padrão** e **Google Gemini como fallback**, com a seguinte estratégia:

1. **Dependências oficiais da família LangChain:**
   - `langchain-deepseek` (`ChatDeepSeek`) para o provedor padrão `deepseek`.
   - `langchain-google-genai` (`ChatGoogleGenerativeAI`) para o fallback `google`.
2. **Configuração declarativa via `.env` (`pydantic-settings`):**
   - `LLM_PROVIDER=deepseek` registra a preferência. A escolha efetiva do chat não segue essa variável: `resolve_llm_provider()` olha as chaves.
   - `DEEPSEEK_API_KEY` e `DEEPSEEK_MODEL` (ex.: `deepseek-chat`; no ambiente local, `deepseek-flash`). O cliente envia `extra_body={"thinking": {"type": "disabled"}}`, porque o flash em thinking mode rejeita o `tool_choice` nomeado da extração estruturada.
   - `GOOGLE_API_KEY` apenas. O modelo de chat do fallback fica no código (`google_model="gemini-2.5-flash"` em `src/config/settings.py`). Não há `GOOGLE_MODEL` no `.env`.
   - `LLM_TEMPERATURE`: padrão baixo (`0.1`) para priorizar precisão em extração estruturada e chamadas de ferramentas.
3. **Resolução automática (`resolve_llm_provider`):**
   - `DEEPSEEK_API_KEY` preenchida → DeepSeek, mesmo que `GOOGLE_API_KEY` também exista.
   - Sem a chave DeepSeek e com `GOOGLE_API_KEY` → Gemini `gemini-2.5-flash`.
   - Nenhuma das duas chaves → `LLMConfigurationError`.
4. **Contrato da Factory:**
   - `get_llm(provider: Literal["google", "deepseek"] | None = None, model: str | None = None, temperature: float | None = None) -> BaseChatModel`
   - Sem `provider`, usa `resolve_llm_provider()`. Com `provider` explícito (testes e evals), exige a chave daquele provedor e não troca em silêncio.
   - Os agentes consomem `BaseChatModel`. A sidebar do Streamlit apenas exibe o provedor e o modelo resolvidos.
5. **Validação antecipada de credenciais:**
   - A factory valida a chave do provedor escolhido e lança `LLMConfigurationError`, tratada na UI com `st.error`.

---

## Alternativas Consideradas

### Alternativa A: Acoplar diretamente `ChatGoogleGenerativeAI` nos agentes
- **Prós:** Menos código inicial.
- **Contras:** Dificulta alternar para DeepSeek em caso de rate limit ou avaliação com outra chave; espalha detalhes de provedor pelos módulos de agentes.

### Alternativa B: Usar OpenRouter como gateway único
- **Prós:** Um único endpoint OpenAI-compatible para vários modelos.
- **Contras:** Adiciona dependência de um intermediário extra quando o objetivo explícito é operar diretamente com Google e DeepSeek.

---

## Consequências

### Positivas
- **DeepSeek como caminho padrão do atendimento**, com Gemini disponível quando a chave do DeepSeek não está configurada.
- **Resiliência a cotas/rate limits** durante testes e demonstração, sem seletor manual na UI.
- **Facilidade de mocking em testes:** os agentes recebem `BaseChatModel` por injeção/factory, permitindo substituir o LLM por fakes determinísticos na suíte `pytest`.

### Negativas / Trade-offs
- Necessidade de testar prompts e `with_structured_output` em ambos os provedores para garantir paridade de comportamento (especialmente schemas Pydantic com campos opcionais e enums).
- **Paridade de `bind_tools`:** o loop do câmbio e do crédito depende de chamadas de tool estáveis. Essa paridade precisa ser verificada no DeepSeek e no Gemini. Os testes automatizados usam fakes e não exercitam os provedores reais; a checagem real fica com os evals (`ADR-006`).
- **Restrição do histórico no DeepSeek:** `AIMessage` com `tool_calls` sem o `ToolMessage` seguinte gera HTTP 400. Por isso o histórico dos nós ReAct é montado só com texto.

---

## Referências

- `docs/specs/SPEC-000-arquitetura-core-estado-e-dados.md`
- `docs/specs/SPEC-005-interface-streamlit-e-qualidade.md`
