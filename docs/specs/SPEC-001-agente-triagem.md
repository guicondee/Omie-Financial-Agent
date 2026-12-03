# SPEC-001: Agente de Triagem (LangChain Step-by-Step + Breakpoints)

- **Fase de Execução:** Passo 1
- **ADRs Relacionados:** `ADR-001`, `ADR-002`, `ADR-003`, `ADR-007`
- **Dependências de Spec:** `SPEC-000`, `SPEC-007`
- **Status:** Implementada (Passo 1 concluído em 2026-11-29 — 9 testes de integração passando + `evals/datasets/triage.json`)

---

## 1. Objetivo e Escopo

Atuar como porta de entrada única do atendimento do **Banco Ágil**, conduzindo de forma natural, segura e determinística:

1. Saudação inicial cordial.
2. Coleta do CPF do cliente.
3. Coleta da data de nascimento do cliente.
4. Validação das credenciais contra `data/clientes.csv`.
5. Controle rigoroso de até **3 tentativas consecutivas** (1 tentativa inicial + 2 novas tentativas), encerrando amigavelmente após a 3ª falha.
6. Identificação da necessidade do cliente (após autenticação bem-sucedida) e **redirecionamento implícito** para o agente adequado (`credit` ou `exchange`).

**Fora de escopo:** consultar limite, aprovar crédito, conduzir entrevista financeira ou informar cotação de moedas diretamente.

---

## 2. Pré-condições e Estado Manipulado

- **Entrada:** `authenticated == False` (ou `authenticated == True` com `triage_step == "collect_intent"`).
- **Campos de `BankAgentState` lidos/atualizados:**
  - `messages` (adiciona saudações/perguntas e respostas do cliente)
  - `triage_step` (`greet` -> `collect_cpf` -> `collect_dob` -> `collect_intent`)
  - `collected_cpf`, `collected_dob`, `pending_intent`
  - `authenticated`, `auth_attempts`, `client_data`
  - `active_agent` (atualizado para `"credit"` ou `"exchange"` no handoff)
  - `session_ended`, `end_reason`

---

## 3. Contratos de Extração LangChain e Tools

Arquivo alvo: `src/agents/triage/` (`prompt.py`, `rules.py`, `messages.py`, `node.py`)

### 3.1. Extrator Estruturado (LangChain `with_structured_output`)

```python
class TriageExtraction(BaseModel):
    cpf: str | None = Field(
        default=None,
        description="CPF informado pelo cliente (com ou sem pontuacao), se presente."
    )
    data_nascimento: str | None = Field(
        default=None,
        description="Data de nascimento informada pelo cliente (ex: DD/MM/AAAA ou YYYY-MM-DD), se presente."
    )
    intent: Literal["credit", "exchange", "end", "unknown"] = Field(
        default="unknown",
        description=(
            "credit: limite de credito, aumento de limite, cartao/score; "
            "exchange: cotacao de moedas, dolar, euro, cambio; "
            "end: cliente pediu explicitamente para encerrar/sair; "
            "unknown: nao identificado."
        ),
    )
```

### 3.2. Autenticação e Encerramento (em Python, sem tools)
A triagem não expõe tools ao modelo. O modelo só extrai campos; o resto é código.
- Autenticação -> o nó chama `ClientRepository.find_by_cpf_and_dob(cpf, data_nascimento)` após normalização.
- Encerramento -> `build_end_command` (`src/agents/common_tools.py`) atualiza `session_ended = True` e encerra o grafo (`Command(goto=END, update=...)`).

---

## 4. Fluxo Step-by-Step e Regras de Negócio

```mermaid
flowchart TD
    startTriage["No triage: entrada"] --> greetStep["1. Saudacao e pedido de CPF"]
    greetStep --> pauseCpf["No triage_wait: interrupt"]
    pauseCpf --> extractCpf["No triage: LangChain extrai CPF, DOB, intent"]
    extractCpf --> checkEnd1{"intent == end?"}
    checkEnd1 -->|"Sim"| endBye["Despedida amigavel -> END"]
    checkEnd1 -->|"Nao"| hasCpf{"CPF valido?"}
    hasCpf -->|"Formato invalido"| askCpfAgain["Orienta formato do CPF (nao gasta tentativa)"]
    askCpfAgain --> pauseCpf
    hasCpf -->|"Sim"| hasDob{"DOB ja informada e valida?"}
    hasDob -->|"Nao"| pauseDob["interrupt: pede data de nascimento"]
    pauseDob --> extractDob["LangChain extrai DOB / intent"]
    extractDob --> checkEnd2{"intent == end?"}
    checkEnd2 -->|"Sim"| endBye
    checkEnd2 -->|"Nao"| validDob{"DOB valida?"}
    validDob -->|"Formato invalido"| askDobAgain["Orienta formato DD/MM/AAAA"]
    askDobAgain --> pauseDob
    validDob -->|"Sim"| validateCsv["Valida CPF + DOB em clientes.csv"]
    hasDob -->|"Sim"| validateCsv
    validateCsv --> authOk{"Encontrado?"}
    authOk -->|"Nao"| incAttempt["auth_attempts += 1"]
    incAttempt --> checkLimit{"auth_attempts >= 3?"}
    checkLimit -->|"Sim"| endAuthFail["Mensagem amigavel de falha -> END"]
    checkLimit -->|"Nao"| retryMsg["Informa falha e quantas tentativas restam; limpa CPF/DOB"]
    retryMsg --> pauseCpf
    authOk -->|"Sim"| setAuth["authenticated = True, carrega client_data"]
    setAuth --> hasIntent{"pending_intent eh credit ou exchange?"}
    hasIntent -->|"Sim"| implicitHandoff["Command goto credit ou exchange (mesmo turno)"]
    hasIntent -->|"Nao"| askIntent["Cumprimenta pelo nome e pergunta como ajudar"]
    askIntent --> pauseIntent["interrupt: aguarda assunto"]
    pauseIntent --> classifyIntent["Classifica intent: credit | exchange | end | unknown"]
    classifyIntent --> routeIntent{"Destino"}
    routeIntent -->|"credit"| implicitHandoff
    routeIntent -->|"exchange"| implicitHandoff
    routeIntent -->|"end"| endBye
    routeIntent -->|"unknown"| clarifyScope["Informa servicos disponiveis (credito/limite e cambio)"]
    clarifyScope --> pauseIntent
```

### Regras Detalhadas
1. **Atalho natural (sem rigidez robótica):** se o cliente enviar na primeira mensagem `"Olá, quero ver a cotação do dólar, meu CPF é 123.456.789-01"`, o extrator captura `cpf` e `pending_intent="exchange"` sem pedir o CPF novamente, avançando direto para a coleta da data de nascimento.
2. **Formato inválido vs. falha de autenticação:**
   - CPF malformado (ex.: `"12345"` ou texto sem dígitos) ou data inexistente (ex.: `"32/13/1990"`) solicita correção educada **sem** incrementar `auth_attempts`.
   - CPF com 11 dígitos + data válida que **não correspondem** a um registro em `clientes.csv` incrementa `auth_attempts += 1`.
3. **Limite exato de 3 tentativas:**
   - Falha 1 (`auth_attempts == 1`): informa que os dados não conferem e que restam 2 tentativas; solicita novamente CPF e data de nascimento.
   - Falha 2 (`auth_attempts == 2`): informa que os dados não conferem e que resta 1 tentativa.
   - Falha 3 (`auth_attempts == 3`): informa de forma cordial que não foi possível confirmar a identidade por segurança, sugere contato pelos canais oficiais ou nova tentativa mais tarde, define `session_ended = True`, `end_reason = "auth_failed_max_attempts"` e encerra o grafo (`END`).
4. **Encerramento a qualquer momento:** se `intent == "end"` em qualquer etapa (`collect_cpf`, `collect_dob`, `collect_intent`), envia despedida cordial, define `session_ended = True`, `end_reason = "user_requested"` e retorna `Command(goto=END)`.
5. **Handoff implícito:** ao identificar `credit` ou `exchange` após autenticação, retorna `Command(goto=target, update={"active_agent": target, "authenticated": True, "client_data": client_data, ...})` sem mencionar troca de agente.
6. **Persistência das perguntas e padrão de 2 nós cooperativos (`triage` + `triage_wait`):**
   - No LangGraph, a retomada de um `interrupt()` reexecuta o nó pausado a partir do início. Para evitar reexecução de chamadas LLM e duplicação de mensagens, a Triagem é composta por dois nós cooperativos:
     - `triage`: executa guardrails de entrada, extração estruturada LangChain, validação determinística, guardrails de saída e grava a pergunta como `AIMessage`, retornando `Command(goto="triage_wait", ...)`.
     - `triage_wait`: executa exclusivamente `interrupt({"step": triage_step})` e, ao retomar com `Command(resume=user_input)`, anexa `HumanMessage(user_input)` e devolve o controle via `Command(goto="triage")`.

---

## 5. Guardrails de Entrada e Saída da Triagem (`SPEC-007`)

- **Antes de processar cada entrada (Input Guardrails):**
  - Regras globais (`IN_EMPTY_OR_TOO_LONG`, `IN_SESSION_STATE_INVARIANT`, `IN_PROMPT_INJECTION`) executadas a cada resposta retomada via `interrupt()`.
  - Regra específica `IN_TRIAGE_MAX_ATTEMPTS`: garante que nenhuma nova validação ocorre quando `auth_attempts >= 3`.
- **Depois de gerar cada resposta (Output Guardrails):**
  - Regras globais (`OUT_NON_EMPTY`, `OUT_NO_PERSONA_OR_INTERNAL_LEAK`, `OUT_NO_THIRD_PARTY_PII_OR_SECRETS`).
  - Regra específica `OUT_TRIAGE_NO_ACCOUNT_ENUMERATION`: enquanto `authenticated == False`, impede confirmar separadamente se o CPF existe na base ou vazar nome/limite/score; em violação aplica 1 retry corretivo ou fallback seguro genérico.

---

## 6. Tratamento de Erros

- **Falha de leitura em `clientes.csv` (`DataRepositoryError`):** registra erro técnico no log, informa ao cliente que o sistema de validação está temporariamente indisponível **sem** contabilizar tentativa de falha, e permite tentar novamente ou encerrar.
- **Falha temporária do LLM no extrator:** aplica fallback determinístico por regex para extração de CPF (`\d{3}\.?\d{3}\.?\d{3}-?\d{2}`), data (`\d{2}/\d{2}/\d{4}` ou `\d{4}-\d{2}-\d{2}`) e palavras-chave de saída (`sair`, `encerrar`, `tchau`) para não travar a autenticação.

---

## 7. Critérios de Aceite (Given / When / Then)

- **CA-001.1 (Fluxo Feliz Step-by-Step):**
  - *Given* cliente cadastrado em `clientes.csv` com CPF `"11122233344"` e nascimento `"1990-05-20"`,
  - *When* o usuário informa `"111.222.333-44"` e depois `"20/05/1990"`, e diz `"quero consultar meu limite"`,
  - *Then* `authenticated == True`, `client_data` é populado e ocorre handoff implícito para `active_agent == "credit"`.
- **CA-001.2 (Falha + Retentativa Bem-Sucedida):**
  - *Given* `auth_attempts == 0`,
  - *When* o usuário erra a data de nascimento 2 vezes e acerta na 3ª tentativa,
  - *Then* nas duas primeiras falhas o agente informa quantas tentativas restam e na 3ª autentica com sucesso.
- **CA-001.3 (Bloqueio após 3ª Falha Consecutiva):**
  - *Given* `auth_attempts == 2`,
  - *When* o usuário envia novamente credenciais inválidas,
  - *Then* `auth_attempts == 3`, `authenticated == False`, `session_ended == True`, `end_reason == "auth_failed_max_attempts"` e o grafo encerra com mensagem educada.
- **CA-001.4 (Encerramento no Meio da Triagem):**
  - *Given* triagem pausada aguardando data de nascimento,
  - *When* o usuário digita `"quero encerrar o atendimento"`,
  - *Then* `session_ended == True`, `end_reason == "user_requested"` e o grafo encerra imediatamente.
- **CA-001.5 (Intenção Antecipada + Handoff no Mesmo Turno):**
  - *Given* o usuário diz `"Quero saber a cotação do dólar"` antes de autenticar e depois fornece CPF + data válidos,
  - *When* a autenticação é concluída,
  - *Then* o grafo transita direto para `exchange` no mesmo turno sem perguntar novamente o assunto.

---

## Nota de implementação

Um CPF malformado, como 12 dígitos, recebe o pedido para informar os 11 dígitos, sem número de exemplo. Essa frase segue para o cliente. Se uma reescrita do guardrail repetir a instrução interna, o cliente recebe o texto seguro da regra.

## 8. Mapeamento de Arquivos e Testes

- **Código:** `src/agents/triage/` (`prompt.py`, `rules.py`, `messages.py`, `node.py`), `src/agents/graph.py`, `src/agents/prompts.py` (persona compartilhada).
- **Testes:** `tests/integration/test_triage_flow.py` (9 testes cobrindo CA-001.1 a CA-001.5, formato inválido, prompt injection, fallback regex e erro de CSV com `InMemorySaver` e `tmp_path`).
- **Evals:** `evals/datasets/triage.json` (5 cenários versionados).
