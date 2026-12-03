# SPEC-003: Agente de Crédito

- **Fase de Execução:** Passo 3
- **ADRs Relacionados:** `ADR-001`, `ADR-002`, `ADR-003`, `ADR-006`, `ADR-007`
- **Dependências de Spec:** `SPEC-000`, `SPEC-001`, `SPEC-002`, `SPEC-004`, `SPEC-006`, `SPEC-007`
- **Status:** Implementada. Passo 3 concluído em 2026-11-29 e convertido para loop ReAct em 2026-12-01 (`tests/unit/test_credit_rules.py`, `tests/integration/test_credit_flow.py`, `tests/integration/test_credit_interview_loop.py`, `tests/integration/test_retry_tool_metadata.py` e `evals/datasets/credit.json`).

---

## 1. Objetivo e Escopo

Atender o cliente autenticado em demandas de crédito do **Banco Ágil**. O modelo escolhe a ferramenta em um loop ReAct; as regras de limite e de pedido ficam em Python.

1. Consultar e informar o limite de crédito disponível atual, o score e o teto da faixa do score.
2. Processar solicitações de aumento de limite de crédito:
   - Registrar o pedido em `data/solicitacoes_aumento_limite.csv`.
   - Avaliar o pedido contra a tabela de faixas `data/score_limite.csv` usando o score atual do cliente.
   - Aprovar (atualizando `status_pedido` para `aprovado` e `limite_atual` em `data/clientes.csv`) ou rejeitar (atualizando `status_pedido` para `rejeitado`).
3. Responder perguntas sobre o teto do score (ex.: "posso pedir até 7 mil?") sem registrar pedido até o cliente confirmar um valor.
4. Em rejeição em que uma faixa superior alcança o valor pedido, oferecer a atualização do perfil financeiro (redirecionamento implícito para o **Agente de Entrevista de Crédito**) para recalcular o score.
5. Reanalisar automaticamente um pedido pendente quando o cliente voltar da Entrevista de Crédito com o score atualizado.

**Fora de escopo:** realizar a entrevista financeira diretamente, consultar cotações de moedas ou autenticar clientes.

---

## 2. Pré-condições e Estado Manipulado

- **Pré-condição obrigatória:** `authenticated == True` e `client_data` preenchido (garantido pelo `entry_router`).
- **Campos de `BankAgentState` lidos/atualizados:**
  - `messages`.
  - `client_data`: recarregado de `clientes.csv` após cada tool que altera ou consulta o cliente.
  - `pending_limit_request`: guardado só quando a rejeição traz `offer_interview = true`. Limpo em aprovação, em rejeição sem oferta e após a reanálise. Fica como está em erro.
  - `pending_intent`: vem da Entrevista como `"reanalyze_limit"`. O Crédito o limpa ao concluir a reanálise ou ao registrar um resultado de aumento (`aprovado`, `rejeitado`, `invalid_value` ou `error`).
  - `active_agent` (`"credit"`, podendo transitar para `"interview"` ou `"exchange"`).
  - `session_ended`, `end_reason`.

---

## 3. Contratos de Dados e Tools Exclusivas

Pacote: `src/agents/credit/` (`prompt.py`, `rules.py`, `messages.py`, `tools.py`, `node.py`) | Repositórios: `src/repositories/{client_repo,score_limit_repo,limit_request_repo}.py`

### 3.1. Tools Exclusivas do Agente de Crédito

Nenhuma tool recebe CPF. O CPF sai sempre de `client_data["cpf"]` do estado autenticado. O modelo só escolhe a tool e os argumentos de valor ou motivo.

1. `check_credit_limit() -> str`
   - Lê `clientes.csv` para o cliente autenticado.
   - Retorna JSON com `status` (`"ok"` | `"error"`), `nome`, `limite_atual`, `score_credito` e `limite_maximo_permitido` (teto da faixa do score; `null` se a faixa não existir).
   - Em erro: `status = "error"` com `detail` (`"unauthenticated"` ou `"repository"`).
2. `request_credit_limit_increase(novo_limite_solicitado: float) -> str`
   - A regra fica em `request_credit_limit_increase()` (função de módulo). A tool só injeta o CPF do estado e repassa o valor.
   - Ordem da regra:
     1. `novo_limite_solicitado <= 0`: devolve `invalid_value` com `detail = "non_positive"`. Nada é gravado.
     2. `novo_limite_solicitado <= limite_atual`: devolve `invalid_value` com `detail = "not_above_current"`. Nada é gravado.
     3. Cria o registro `pendente` em `data/solicitacoes_aumento_limite.csv` com `data_hora_solicitacao` em ISO 8601.
     4. Consulta `ScoreLimitRepository.get_max_limit_for_score(score_credito)`. Se a faixa não existir, devolve `status = "error"` com `detail = "score_band_missing"` (ver seção 6).
     5. Se `novo_limite_solicitado <= limite_maximo_permitido`: `status_pedido = "aprovado"` no CSV, `limite_atual` atualizado em `clientes.csv` e `client_data` sincronizado.
     6. Caso contrário: `status_pedido = "rejeitado"` no CSV, com `detail = "above_score_band"`.
   - O wrapper da tool acrescenta, em rejeições:
     - `above_table` (bool): o valor passa do maior teto da tabela (`table_ceiling`).
     - `offer_interview` (bool): não está acima da tabela e uma faixa de score superior alcança o valor pedido.
     - `table_ceiling`: maior `limite_maximo` de `score_limite.csv`.
   - Campos do JSON: `status` (`"aprovado"` | `"rejeitado"` | `"invalid_value"` | `"error"`), `limite_atual`, `novo_limite_solicitado`, `score_atual`, `limite_maximo_permitido`, `data_hora_solicitacao`, `detail` (quando houver), `offer_interview`, `above_table` e `table_ceiling`.
   - Na reanálise pós-entrevista, `offer_interview` e `above_table` ficam sempre `false`. Ninguém oferece nova entrevista nessa volta.
3. `transfer_to_interview() -> str`
   - Devolve JSON `{"action": "transfer_to_interview"}`. O nó monta `Command(goto="interview")` com `pending_limit_request` preservado.
   - Só deve ser chamada depois de uma rejeição com oferta, e o cliente aceitar. Essa regra está no prompt; o nó não verifica pedido pendente (ver seção 10).
4. `transfer_to_exchange(reason: str)`
   - Devolve JSON com a ação. O nó monta `Command(goto="exchange")` quando o cliente pede cotação e não pede limite.
5. `end_conversation(reason: str = "credit_completed")`
   - Devolve JSON com a ação. O nó monta `Command(goto=END)` com `session_ended = True` e uma despedida curta do Banco Ágil.

---

## 4. Fluxo e Regras de Negócio

```mermaid
flowchart TD
    enterCredit["Entrada no Agente de Credito"] --> reanalyzeCheck{"pending_intent == reanalyze_limit?"}
    reanalyzeCheck -->|"Sim, com pending_limit_request"| reanalyze["request_credit_limit_increase com o valor guardado, sem modelo"]
    reanalyze --> reanalyzeMsg["Informa novo score e resultado, sem nova oferta"]
    reanalyzeCheck -->|"Sim, sem pedido guardado"| readOnly["check_credit_limit, sem modelo"]
    reanalyzeCheck -->|"Nao"| inputGuard["Input guardrails"]
    inputGuard --> loop["Loop ReAct: o modelo escolhe a tool (ate 4 voltas)"]
    loop --> limitTool["check_credit_limit"]
    loop --> reqTool["request_credit_limit_increase"]
    loop --> handoffTools["transfer_to_interview / transfer_to_exchange / end_conversation"]
    loop --> ceilingQ["Pergunta sobre o teto: explica limite_maximo_permitido e nao grava"]
    reqTool --> statusCheck{"Status do JSON"}
    statusCheck -->|"aprovado"| msgApproved["Confirma aprovacao e novo limite"]
    statusCheck -->|"rejeitado + offer_interview"| offer["Informa o teto e oferece perguntas de perfil"]
    statusCheck -->|"rejeitado + above_table"| tableMsg["Informa table_ceiling, sem oferta"]
    statusCheck -->|"invalid_value"| invalidMsg["Pede valor positivo ou diz que o limite atual ja cobre"]
    offer --> clientChoice{"Cliente aceita?"}
    clientChoice -->|"Sim"| toInterview["transfer_to_interview -> interview"]
    clientChoice -->|"Nao"| endOrOther["Oferece outro servico ou end_conversation"]
    loop --> outputGuard["Output guardrails; se recusar, retry com tools ligadas"]
```

### Regras Detalhadas

1. **Registro obrigatório em CSV:** toda solicitação válida de aumento de limite gera uma linha em `data/solicitacoes_aumento_limite.csv` com as 5 colunas exatas: `cpf_cliente,data_hora_solicitacao,limite_atual,novo_limite_solicitado,status_pedido`.
2. **Transição de status:** a linha nasce `pendente` e é consolidada como `aprovado` ou `rejeitado` após a comparação com `data/score_limite.csv`.
3. **Validação de entrada numérica:**
   - Valor igual ou menor que o limite atual (ex.: limite `R$ 5.000` e pedido de `R$ 4.000`): `invalid_value` com `not_above_current`. O agente explica que o limite atual já cobre ou supera o valor. Não grava pedido.
   - Valor zero, negativo ou não numérico: `invalid_value`. O agente pede um valor numérico positivo em reais. Não grava pedido.
4. **Oferta de entrevista após rejeição:**
   - A oferta acontece só quando `offer_interview = true`, ou seja, quando uma faixa de score superior alcança o valor pedido.
   - Se o valor passa do maior teto da tabela (`above_table = true`), o agente informa `table_ceiling` e não oferece entrevista.
   - A mensagem de rejeição informa `limite_maximo_permitido` para o score atual.
5. **Pergunta sobre o teto não é pedido:** "posso escolher até 7 mil?" dispara `check_credit_limit`. O agente explica o teto e pergunta se registra o pedido. Só o "sim" seguinte chama `request_credit_limit_increase`, com o valor já citado. Renda, emprego, despesas, dependentes ou dívidas também não são pedido de limite.
6. **Reanálise automática pós-entrevista:**
   - Com `pending_intent = "reanalyze_limit"` e `pending_limit_request` preenchido, o nó chama `request_credit_limit_increase` com o valor guardado. A chamada acontece fora do loop do modelo.
   - Com `pending_intent = "reanalyze_limit"` e sem valor guardado, o nó só consulta o limite e informa o resultado.
   - A resposta da reanálise informa o novo score (`announce_score`) e se o aumento foi aprovado ou rejeitado de novo, sem oferta de nova entrevista.
   - O sinal `reanalyze_limit` existe para não tratar a última resposta da entrevista como um novo valor de limite.
7. **Limpeza de pendências:** aprovado limpa `pending_limit_request`. Rejeição com oferta guarda o valor. Rejeição sem oferta limpa. Em erro, a pendência não muda.
8. **Transição invisível:** ao oferecer a entrevista, o texto soa natural (ex.: *"Posso fazer algumas perguntas rápidas sobre sua situação financeira agora mesmo para recalcular seu score e reavaliar esse limite. Gostaria de prosseguir?"*). Nunca menciona "transferir para o Agente de Entrevista".
9. **Reação depois da aprovação não é nova consulta:** uma fala como "oba", "que legal", "obrigado", "show" ou "perfeito" logo após uma aprovação (direta ou da reanálise pós-entrevista) não chama `check_credit_limit`, não repete limite, score nem teto e não oferece outro aumento. O agente agradece e pergunta se pode ajudar em mais alguma coisa. A oferta de aumento continua só na consulta de limite cujo turno anterior não foi uma aprovação.

---

## 5. Guardrails de Entrada e Saída do Crédito (`SPEC-007`)

- **Antes do processamento (Input Guardrails):**
  - Regras globais (`IN_EMPTY_OR_TOO_LONG`, `IN_SESSION_STATE_INVARIANT`, `IN_PROMPT_INJECTION`).
  - Regra específica `IN_CREDIT_ANTI_IDOR`: exige `client_data` carregado e bloqueia mensagens com CPF diferente do cliente autenticado.
  - Anti-IDOR estrutural: nenhuma tool de crédito aceita CPF do modelo.
- **Depois do processamento (Output Guardrails):**
  - Regras globais (`OUT_NON_EMPTY`, `OUT_NO_PERSONA_OR_INTERNAL_LEAK`, `OUT_NO_THIRD_PARTY_PII_OR_SECRETS`).
  - Regra específica `OUT_CREDIT_TOOL_GROUNDING`:
    - Se a frase afirma aprovação ou rejeição de aumento, exige `request_credit_limit_increase` no turno com status compatível. Aprovação com status diferente de `aprovado`, ou rejeição com `aprovado`, é violação.
    - Se a frase cita `R$`, cada valor precisa ser `limite_atual`, `novo_limite_solicitado`, `limite_maximo_permitido` ou `table_ceiling` de uma tool de crédito deste turno. Sem tool de crédito no turno, a violação também acontece.
    - Violação gera retry: outra volta do modelo com as tools ainda ligadas. Se persistir, o fallback determinístico usa os números do JSON deste turno.

---

## 6. Tratamento de Erros

- **Falha de leitura/escrita nos CSVs (`DataRepositoryError`):**
  - A tool devolve `status = "error"` com `detail = "repository"`, e o log registra `ERROR`.
  - O cliente recebe a mensagem de instabilidade interna, com a opção de tentar de novo ou encerrar.
- **Faixa de score ausente em `score_limite.csv`:**
  - A tool devolve `status = "error"` com `detail = "score_band_missing"`, e o log registra `ERROR`.
  - A linha `pendente` criada antes da consulta permanece no CSV. Ver pendências na seção 10.
- **Modelo indisponível ou falha na chamada:**
  - Sem chave ou erro de `LLMConfigurationError`, ou exceção ao chamar o modelo: o nó responde a mensagem de instabilidade e não derruba a sessão.
- **Limite do loop (4 voltas) sem frase final:** o nó usa o texto determinístico do último resultado de tool de crédito. Sem resultado, usa a mensagem de instabilidade.
- **Cliente sem `cpf` no estado:** o nó pede para confirmar a sessão autenticada novamente, sem chamar o modelo.

---

## 7. Critérios de Aceite (Given / When / Then)

- **CA-003.1 (Consulta de Limite):**
  - *Given* cliente autenticado com `limite_atual = 3000.00` em `clientes.csv`,
  - *When* o cliente pergunta `"qual é o meu limite atual?"`,
  - *Then* o agente chama `check_credit_limit` e informa `R$ 3.000,00`, e pergunta se deseja analisar um aumento.
- **CA-003.2 (Aumento Aprovado + Persistência em 2 CSVs):**
  - *Given* cliente autenticado com `limite_atual = 2000.00`, `score_credito = 750` e faixa `700..849 -> 15000.00` em `score_limite.csv`,
  - *When* o cliente solicita aumento para `R$ 10.000,00`,
  - *Then* uma nova linha com `status_pedido = "aprovado"` e timestamp ISO 8601 é gravada em `solicitacoes_aumento_limite.csv`, `limite_atual` em `clientes.csv` vira `10000.00`, `pending_limit_request` fica vazio e o agente confirma a aprovação.
- **CA-003.3 (Aumento Rejeitado + Oferta de Entrevista):**
  - *Given* cliente autenticado com `limite_atual = 1000.00`, `score_credito = 250` (faixa `0..299 -> 1000.00`) e a faixa `500..699 -> 7000.00` na tabela,
  - *When* o cliente solicita aumento para `R$ 5.000,00`,
  - *Then* uma linha com `status_pedido = "rejeitado"` é gravada, `clientes.csv` permanece com `1000.00`, `pending_limit_request = 5000.0` e o agente informa o teto de `R$ 1.000,00` e oferece a atualização de score sem mencionar troca de agente.
- **CA-003.4 (Aceite vs. Recusa da Entrevista):**
  - *Given* solicitação rejeitada com oferta de entrevista,
  - *When* o cliente responde `"sim, vamos fazer"`,
  - *Then* ocorre handoff implícito para `active_agent == "interview"` e `pending_limit_request` é preservado;
  - *When* o cliente responde `"não, obrigado, pode encerrar"`,
  - *Then* o agente chama `end_conversation` e encerra a sessão (`session_ended == True`).
- **CA-003.5 (Valor Inválido ou Menor que Limite Atual):**
  - *Given* cliente com `limite_atual = 5000.00`,
  - *When* solicita novo limite de `R$ 3.000,00` ou `-500`,
  - *Then* nenhum registro é gravado em `solicitacoes_aumento_limite.csv` e o agente orienta o cliente educadamente.
- **CA-003.6 (Pergunta sobre o teto não grava pedido):**
  - *Given* cliente com `limite_atual = 3000.00` e `score_credito = 600` (teto da faixa `7000.00`),
  - *When* pergunta `"posso pedir até 7 mil?"`,
  - *Then* nenhuma linha é gravada, o agente informa o teto de `R$ 7.000,00` e pergunta se deve registrar o pedido;
  - *When* o cliente responde `"sim, registra"`,
  - *Then* `request_credit_limit_increase` é chamada com `7000` e o pedido é aprovado.
- **CA-003.7 (Acima da tabela não oferece entrevista):**
  - *Given* cliente com `score_credito = 250`,
  - *When* solicita `R$ 40.000,00` (maior que o teto da tabela `30000.00`),
  - *Then* a linha é gravada como `rejeitado`, `pending_limit_request` fica vazio e o agente informa o maior limite da tabela sem oferecer entrevista.
- **CA-003.8 (Reanálise automática após entrevista):**
  - *Given* `pending_intent = "reanalyze_limit"`, `pending_limit_request = 5000.0` e o score de `clientes.csv` atualizado para `600` (faixa `500..699 -> 7000.00`),
  - *When* o agente de crédito assume o turno,
  - *Then* a reanálise roda sem chamar o modelo, `limite_atual` vira `5000.00`, `pending_limit_request` e `pending_intent` são limpos, e o agente informa o novo score e a aprovação.
- **CA-003.9 (Histórico sem tool_calls órfãs):**
  - *Given* um turno anterior com `tool_calls` gravadas no `AIMessage`,
  - *When* o próximo turno é enviado ao modelo,
  - *Then* o histórico leva só o texto das mensagens, sem `tool_calls` sem `ToolMessage` correspondente (evita HTTP 400 no DeepSeek).
- **CA-003.10 (Retry de guardrail registra a tool):**
  - *Given* o modelo cita `R$ 9.000,00` sem consultar tool no turno,
  - *When* `OUT_CREDIT_TOOL_GROUNDING` recusa a primeira frase e a volta de correção chama `check_credit_limit`,
  - *Then* a frase final é gravada com `tool_names = ["check_credit_limit"]` no metadata da `AIMessage`, para que evals e juiz vejam a consulta.
- **CA-003.11 (Reação após aprovação não oferece outro aumento):**
  - *Given* o turno anterior confirmou a aprovação de um aumento,
  - *When* o cliente responde `"oba, que legal"`,
  - *Then* o agente não chama `check_credit_limit`, não repete o teto e não oferece outro aumento. Agradece e pergunta se pode ajudar em mais alguma coisa.
- **CA-003.12 (CSV de clientes ilegível):**
  - *Given* `clientes.csv` ausente ou corrompido, de modo que `find_by_cpf` lança `DataRepositoryError`,
  - *When* o cliente consulta o limite ou pede um aumento,
  - *Then* a tool devolve `status = "error"` com `detail = "repository"`, o nó não relê o CSV nem lança exceção, o estado mantém o `client_data` anterior e o `pending_limit_request` intacto, o metadata registra a tool com `success = False` e o cliente recebe a mensagem de instabilidade (o texto do modelo ou, sem texto, `CREDIT_UNAVAILABLE`).

---

## 8. Nota de implementação

O nó `credit` envia `CREDIT_SYSTEM_PROMPT` ao modelo com as cinco tools ligadas por `bind_tools`. O loop cabe em 4 voltas (`MAX_CREDIT_STEPS`). O prompt tem as obrigações de cada tool e as regras de teto, oferta e entrevista; as regras de valor e de CSV ficam no código.

- `check_credit_limit` e `request_credit_limit_increase` não recebem CPF. A tool de aumento continua dona da regra do CSV.
- `transfer_to_interview`, `transfer_to_exchange` e `end_conversation` devolvem JSON; o nó transforma o retorno em `Command`.
- A frase final passa por `OUT_CREDIT_TOOL_GROUNDING`. Se for recusada, o retry mantém as tools ligadas. As tools chamadas no retry são somadas às do turno no metadata da `AIMessage`.
- O histórico do turno seguinte manda só texto, para não reenviar `tool_calls` sem `ToolMessage`.
- A reanálise pós-entrevista (`pending_intent = "reanalyze_limit"`) fica fora do loop e chama a mesma função de aumento com o valor já guardado.

---

## 9. Mapeamento de Arquivos e Testes

- **Código:** `src/agents/credit/` (`prompt.py`, `rules.py`, `messages.py`, `tools.py`, `node.py`), `src/agents/react_support.py`, `src/agents/graph.py`, `src/domain/money.py`, `src/repositories/score_limit_repo.py`, `src/repositories/limit_request_repo.py`, `src/guardrails/input_guardrails.py`, `src/guardrails/output_guardrails.py`.
- **Testes:**
  - `tests/unit/test_credit_rules.py` (regras de valor e aumento, sem classificador).
  - `tests/unit/test_guardrails.py` (grounding de R$ no crédito).
  - `tests/integration/test_credit_flow.py` (consulta, aumento, histórico sem tool órfã).
  - `tests/integration/test_credit_interview_loop.py` (volta da entrevista e reanálise).
  - `tests/integration/test_retry_tool_metadata.py` (tool do retry no metadata, crédito e câmbio).
  - `tests/integration/test_credit_repository_failure.py` (CSV ilegível: instabilidade sem exceção, CA-003.12).
- **Evals:** `evals/datasets/credit.json` (titulo e descricao em português). Execução, com chave de modelo e juiz: `uv run python -m evals.run_evals --agent credit`.

---

## 10. Pendências conhecidas

- **Faixa ausente:** a linha `pendente` criada antes da consulta de faixa não é reconciliada. Hoje ela fica no CSV.
- **Handoffs e encerramento no retry:** se a volta de correção chamar `transfer_to_interview`, `transfer_to_exchange` ou `end_conversation`, o texto de handoff ou despedida é enviado, mas o `Command` não é executado. Corrigir exige tratar essas tools também no retry.
- **Handoff sem pedido guardado:** `transfer_to_interview` não verifica `pending_limit_request`. A regra de só chamar depois da oferta depende do prompt.
