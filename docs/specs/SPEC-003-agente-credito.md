# SPEC-003: Agente de Crédito

- **Fase de Execução:** Passo 3
- **ADRs Relacionados:** `ADR-001`, `ADR-002`, `ADR-007`
- **Dependências de Spec:** `SPEC-000`, `SPEC-001`, `SPEC-007`
- **Status:** Implementada (Passo 3 concluído em 2026-11-29 — `tests/unit/test_credit_rules.py`, `tests/integration/test_credit_flow.py` e `evals/datasets/credit.json`)

---

## 1. Objetivo e Escopo

Atender o cliente autenticado em demandas de crédito do **Banco Ágil**:

1. Consultar e informar o limite de crédito disponível atual.
2. Processar solicitações de aumento de limite de crédito:
   - Registrar formalmente o pedido em `data/solicitacoes_aumento_limite.csv`.
   - Avaliar o pedido contra a tabela de faixas `data/score_limite.csv` usando o score atual do cliente.
   - Aprovar (atualizando o status para `aprovado` e atualizando `limite_atual` em `data/clientes.csv`) ou rejeitar (atualizando o status para `rejeitado`).
3. Em caso de rejeição, oferecer a atualização do perfil financeiro (redirecionamento implícito para o **Agente de Entrevista de Crédito**) para tentar recalcular o score e reavaliar o pedido.
4. Reanalisar automaticamente um pedido pendente quando o cliente retornar da Entrevista de Crédito com o score atualizado.

**Fora de escopo:** realizar a entrevista financeira diretamente, consultar cotações de moedas ou autenticar clientes.

---

## 2. Pré-condições e Estado Manipulado

- **Pré-condição obrigatória:** `authenticated == True` e `client_data` preenchido (garantido pelo `entry_router`).
- **Campos de `BankAgentState` lidos/atualizados:**
  - `messages`, `client_data` (recarregado de `clientes.csv` sempre que necessário para evitar dados obsoletos)
  - `pending_limit_request` (armazenado quando um pedido é rejeitado; consumido e limpo na reanálise pós-entrevista ou em aprovação)
  - `active_agent` (`"credit"`, podendo transitar implicitamente para `"interview"` ou `"exchange"`)
  - `session_ended`, `end_reason`

---

## 3. Contratos de Dados e Tools Exclusivas

Arquivo alvo: `src/agents/credit_agent.py` | Repositórios: `src/repositories/{client_repo,score_limit_repo,limit_request_repo}.py`

### 3.1. Tools Exclusivas do Agente de Crédito

1. `check_credit_limit() -> str`
   - Lê os dados atualizados do cliente autenticado em `data/clientes.csv` (usando `cpf` do estado, nunca exigindo que o cliente informe o CPF novamente).
   - Retorna JSON estruturado com `nome`, `limite_atual` e `score_credito`.
2. `request_credit_limit_increase(novo_limite_solicitado: float) -> str`
   - Executa atomicamente a regra de negócio determinística de solicitação de aumento:
     1. Valida `novo_limite_solicitado > 0` e `novo_limite_solicitado > limite_atual`.
     2. Cria registro em `data/solicitacoes_aumento_limite.csv` com `status_pedido = "pendente"` e `data_hora_solicitacao` em ISO 8601.
     3. Consulta `ScoreLimitRepository.get_max_limit_for_score(score_credito)` em `data/score_limite.csv`.
     4. Se `novo_limite_solicitado <= limite_maximo`:
        - Atualiza `status_pedido` da solicitação para `"aprovado"` em `solicitacoes_aumento_limite.csv`.
        - Atualiza `limite_atual = novo_limite_solicitado` em `data/clientes.csv` e sincroniza `client_data` no estado.
        - Limpa `pending_limit_request = None`.
     5. Caso contrário:
        - Atualiza `status_pedido` da solicitação para `"rejeitado"` em `solicitacoes_aumento_limite.csv`.
        - Salva `pending_limit_request = novo_limite_solicitado` no estado.
   - Retorna JSON estruturado contendo: `status` (`"aprovado"` | `"rejeitado"` | `"invalid_value"`), `limite_atual`, `novo_limite_solicitado`, `score_atual`, `limite_maximo_permitido`, `data_hora_solicitacao`.
3. `transfer_to_interview() -> Command`
   - Executada somente quando o cliente aceitar fazer a atualização financeira / entrevista de crédito após uma rejeição (ou pedir explicitamente para atualizar seu score).
   - Retorna `Command(goto="interview", update={"active_agent": "interview"})` mantendo `pending_limit_request`.
4. `transfer_to_exchange(reason: str) -> Command`
   - Permite handoff implícito caso o cliente decida consultar cotação de moedas.
5. `end_conversation(reason: str = "credit_completed") -> Command`
   - Tool global de encerramento.

---

## 4. Fluxo e Regras de Negócio

```mermaid
flowchart TD
    enterCredit["Entrada no Agente de Credito"] --> checkReturn{"Retornou da Entrevista com pending_limit_request?"}
    checkReturn -->|"Sim"| reanalyze["Chama request_credit_limit_increase com novo score"]
    reanalyze --> resultMsg["Informa novo resultado ao cliente"]
    checkReturn -->|"Nao"| handleIntent{"Demanda do cliente"}
    handleIntent -->|"Consultar limite"| toolLimit["check_credit_limit"]
    toolLimit --> showLimit["Informa limite disponivel e pergunta se deseja aumento"]
    handleIntent -->|"Aumento de limite"| askVal{"Valor informado?"}
    askVal -->|"Nao"| promptVal["Pergunta novo limite desejado"]
    askVal -->|"Sim"| toolReq["request_credit_limit_increase"]
    toolReq --> statusCheck{"status_pedido"}
    statusCheck -->|"aprovado"| msgApproved["Confirma aprovacao e novo limite"]
    statusCheck -->|"rejeitado"| msgRejected["Informa rejeicao e oferece entrevista para atualizar score"]
    msgRejected --> clientChoice{"Cliente aceita entrevista?"}
    clientChoice -->|"Sim"| toInterview["Handoff implicito -> interview"]
    clientChoice -->|"Nao"| offerEnd["Oferece outro servico ou encerra via end_conversation"]
```

### Regras Detalhadas
1. **Registro obrigatório em CSV:** toda solicitação válida de aumento de limite deve gerar entrada em `data/solicitacoes_aumento_limite.csv` com as 5 colunas exatas:
   `cpf_cliente,data_hora_solicitacao,limite_atual,novo_limite_solicitado,status_pedido`.
2. **Transição de status:** o registro inicia logicamente como `"pendente"` e, após a validação contra `data/score_limite.csv`, é consolidado no CSV como `"aprovado"` ou `"rejeitado"`.
3. **Validação de entrada numérica:**
   - Se o cliente solicitar valor menor ou igual ao limite atual (ex.: limite atual `R$ 5.000` e pede `R$ 4.000`), o agente explica que o limite atual já cobre ou supera esse valor e não grava solicitação inválida.
   - Se o cliente informar valor negativo, zero ou não numérico, pede educadamente um valor numérico positivo em reais.
4. **Reanálise automática pós-entrevista:**
   - Ao receber handoff implícito vindo do Agente de Entrevista com `pending_limit_request` preenchido e `pending_intent="reanalyze_limit"`, o Agente de Crédito executa automaticamente uma nova análise (`request_credit_limit_increase(pending_limit_request)`) usando o novo score gravado em `clientes.csv`, informa ao cliente o novo score e se o aumento foi aprovado ou novamente rejeitado.
   - O sinal `reanalyze_limit` existe para não tratar a última resposta da entrevista como um novo valor de limite. A Entrevista (Passo 4) deve gravar esse `pending_intent` no `Command(goto="credit")`.
5. **Transição invisível:** ao oferecer a entrevista após rejeição, o texto ao cliente deve soar natural (ex.: *"Posso fazer algumas perguntas rápidas sobre sua situação financeira agora mesmo para recalcular seu score e reavaliar esse limite. Gostaria de prosseguir?"*) — nunca mencionar "transferir para o Agente de Entrevista".

---

## 5. Guardrails de Entrada e Saída do Crédito (`SPEC-007`)

- **Antes do processamento (Input Guardrails):**
  - Regras globais (`IN_EMPTY_OR_TOO_LONG`, `IN_SESSION_STATE_INVARIANT`, `IN_PROMPT_INJECTION`).
  - Regra específica `IN_CREDIT_ANTI_IDOR`: exige `client_data` carregado e bloqueia mensagens contendo CPF diferente do cliente autenticado; estruturalmente, `check_credit_limit` e `request_credit_limit_increase` nunca aceitam `cpf` do LLM (injetado exclusivamente do estado autenticado).
- **Depois do processamento (Output Guardrails):**
  - Regras globais (`OUT_NON_EMPTY`, `OUT_NO_PERSONA_OR_INTERNAL_LEAK`, `OUT_NO_THIRD_PARTY_PII_OR_SECRETS`).
  - Regra específica `OUT_CREDIT_TOOL_GROUNDING`: se a resposta afirmar aprovação ou rejeição de aumento de limite, exige que `request_credit_limit_increase` tenha sido executada no turno atual com o mesmo status retornado; em violação aplica 1 retry corretivo ou fallback determinístico com o resultado real da tool.

---

## 6. Tratamento de Erros

- **Falha de leitura/escrita em `clientes.csv`, `score_limite.csv` ou `solicitacoes_aumento_limite.csv` (`DataRepositoryError`):**
  - Registra erro técnico detalhado no log (`ERROR`).
  - Informa ao cliente que não foi possível concluir a operação no momento devido a uma instabilidade interna, sem corromper os CSVs, oferecendo tentar novamente ou encerrar.
- **Score fora das faixas cadastradas em `score_limite.csv`:**
  - Loga erro de configuração de tabela (`ERROR`) e retorna erro controlado ao agente sem derrubar a conversa.

---

## 7. Critérios de Aceite (Given / When / Then)

- **CA-003.1 (Consulta de Limite):**
  - *Given* cliente autenticado com `limite_atual = 3000.00` em `clientes.csv`,
  - *When* o cliente pergunta `"qual é o meu limite atual?"`,
  - *Then* o agente chama `check_credit_limit` e informa `R$ 3.000,00`.
- **CA-003.2 (Aumento Aprovado + Persistência em 2 CSVs):**
  - *Given* cliente autenticado com `limite_atual = 2000.00`, `score_credito = 750` e faixa `700..849 -> 15000.00` em `score_limite.csv`,
  - *When* o cliente solicita aumento para `R$ 10.000,00`,
  - *Then* uma nova linha com `status_pedido = "aprovado"` e timestamp ISO 8601 é gravada em `solicitacoes_aumento_limite.csv`, `limite_atual` em `clientes.csv` é atualizado para `10000.00` e o agente confirma a aprovação.
- **CA-003.3 (Aumento Rejeitado + Oferta de Entrevista):**
  - *Given* cliente autenticado com `limite_atual = 1000.00`, `score_credito = 250` e faixa `0..299 -> 1000.00`,
  - *When* o cliente solicita aumento para `R$ 5.000,00`,
  - *Then* uma linha com `status_pedido = "rejeitado"` é gravada em `solicitacoes_aumento_limite.csv`, `clientes.csv` permanece com `1000.00`, `pending_limit_request = 5000.0`, e o agente oferece a atualização de score sem mencionar troca de agente.
- **CA-003.4 (Aceite vs. Recusa da Entrevista):**
  - *Given* solicitação rejeitada e entrevista oferecida,
  - *When* o cliente responde `"sim, vamos fazer"`,
  - *Then* ocorre handoff implícito para `active_agent == "interview"`;
  - *When* o cliente responde `"não, obrigado, pode encerrar"`,
  - *Then* o agente chama `end_conversation` e encerra a sessão (`session_ended == True`).
- **CA-003.5 (Valor Inválido ou Menor que Limite Atual):**
  - *Given* cliente com `limite_atual = 5000.00`,
  - *When* solicita novo limite de `R$ 3.000,00` ou `-500`,
  - *Then* nenhum registro é gravado em `solicitacoes_aumento_limite.csv` e o agente orienta o cliente educadamente.

---

## 8. Nota de implementação

O nó `credit` decide a intenção no código e executa `check_credit_limit` e `request_credit_limit_increase` em Python, registrando cada chamada como `TurnToolExecution` antes do guardrail de saída. O CPF sai só de `client_data`. Se a resposta anterior ofereceu analisar um aumento e o cliente confirma com "sim", "quero sim" ou "ok", o nó pede o novo valor em vez de repetir a consulta. Valores falados como "10 mil", "2,5 mil", "1 milhão" e "10k" valem 10000, 2500, 1000000 e 10000. A oferta da entrevista só entra na primeira recusa quando alguma faixa acima do score atual cobre o valor pedido. Acima do maior limite da tabela, e também na recusa que volta da entrevista, o texto informa o teto e não repete o convite. Uma pergunta sobre esse teto, como "posso escolher até 7 mil então?", não grava aumento. O aumento só entra com um pedido explícito ou com o "sim" depois da oferta de registrar aquele valor. Frases ambíguas passam pela factory de LLM; se a chamada falhar, a regra local decide. Aprovação, rejeição e valor inválido não dependem do texto livre do modelo, então o número ao cliente não consegue divergir do CSV. O retorno da entrevista ainda não existe como agente; o contrato de reanálise já está no nó e é coberto por um nó de entrevista substituto no teste de integração.

## 9. Mapeamento de Arquivos e Testes

- **Código:** `src/agents/credit_agent.py`, `src/domain/money.py`, `src/repositories/score_limit_repo.py`, `src/repositories/limit_request_repo.py`.
- **Testes:** `tests/unit/test_credit_rules.py`, `tests/integration/test_credit_flow.py`.
- **Evals:** `evals/datasets/credit.json`. O runner continua no Passo 5.
