# ADR-002: Persistência Híbrida — PostgreSQL para Checkpoints/Breakpoints e CSVs para Dados de Domínio

- **Status:** Aceito
- **Data:** 2026-11-29
- **Decisores:** Equipe Banco Ágil

---

## Contexto

O sistema precisa lidar com duas categorias distintas de estado:

1. **Estado conversacional e de execução dos agentes:** histórico de mensagens, agente ativo, etapa atual da Triagem, contador de tentativas de autenticação, pedido de limite pendente e estado de pausa em breakpoints (`interrupt()`), que precisam sobreviver a recarregamentos da UI e permitir retomada exata por `thread_id`.
2. **Dados bancários de domínio exigidos explicitamente pelo enunciado do desafio:**
   - `clientes.csv` (base de autenticação e atualização de score/limite).
   - `score_limite.csv` (faixas de score x limite máximo permitido).
   - `solicitacoes_aumento_limite.csv` (registro formal de solicitações com colunas `cpf_cliente`, `data_hora_solicitacao`, `limite_atual`, `novo_limite_solicitado`, `status_pedido`).

---

## Decisão

Adotaremos uma arquitetura de **persistência híbrida com clara separação de responsabilidades**:

1. **PostgreSQL (via Docker Compose) exclusivo para memória e checkpoints do LangGraph:**
   - Utilizaremos `langgraph-checkpoint-postgres` (`PostgresSaver`) sobre `psycopg[binary,pool]` conectado a um container `postgres:16-alpine`.
   - Toda sessão de atendimento recebe um `thread_id` (UUID), permitindo persistência real do `BankAgentState`, retomada de `interrupt()` via `Command(resume=...)` e inspeção de estado na UI.
   - Em ambientes de teste automatizado (`pytest`) ou execução sem banco configurada explicitamente (`CHECKPOINTER_BACKEND=memory`), a factory de checkpointer permite injetar `InMemorySaver` sem alterar o grafo.
2. **Arquivos CSV oficiais em `data/` como fonte de verdade dos dados bancários:**
   - Todo acesso aos CSVs passa exclusivamente por repositórios dedicados (`src/repositories/`), isolando I/O das regras de negócio e das tools dos agentes.
   - Escritas em CSV utilizam **gravação atômica** (escrita em arquivo temporário no mesmo diretório seguida de `os.replace`) e validação prévia via modelos Pydantic, prevenindo corrupção parcial em caso de falha.
   - A manipulação de CSV usa a biblioteca padrão do Python (`csv`, `pathlib`, `tempfile`, `os.replace`), dispensando `pandas`.
3. **Padronizações de domínio documentadas:**
   - **Status de rejeição:** o enunciado cita `'rejeitado'` na definição das colunas de `solicitacoes_aumento_limite.csv` e `'reprovado'` no texto descritivo do passo seguinte. Padronizamos o valor gravado no CSV como **`rejeitado`** (junto com `pendente` e `aprovado`).
   - **Atualização de limite aprovado:** quando uma solicitação de aumento de limite é aprovada, além de atualizar `status_pedido` para `aprovado` em `solicitacoes_aumento_limite.csv`, o campo `limite_atual` do cliente também é atualizado em `clientes.csv` para manter consistência nas consultas subsequentes.

---

## Alternativas Consideradas

### Alternativa A: Substituir os CSVs por tabelas no PostgreSQL
- **Prós:** Transações ACID também para dados bancários e stack única de persistência.
- **Contras:** Descumpre requisito explícito do enunciado do desafio, que nomeia exatamente os 3 arquivos CSV e suas colunas como artefatos inspecionáveis.

### Alternativa B: Apenas memória em RAM (`InMemorySaver`) + CSVs
- **Prós:** Dispensa Docker na execução local.
- **Contras:** Perde toda a conversa e o ponteiro dos breakpoints ao reiniciar o processo ou recarregar o Streamlit; não demonstra arquitetura de persistência de estado pronta para produção.

### Alternativa C: Dual-write (tabelas Postgres + exportação automática para CSV)
- **Prós:** Mantém tabelas SQL e CSVs sincronizados.
- **Contras:** Introduz complexidade desnecessária de sincronização (risco de divergência caso alguém edite o CSV manualmente durante a avaliação).

---

## Consequências

### Positivas
- **100% de aderência ao desafio:** qualquer avaliador pode inspecionar ou editar diretamente `data/clientes.csv`, `data/score_limite.csv` e `data/solicitacoes_aumento_limite.csv`.
- **Memória robusta de produção:** checkpoints e `interrupt()` do LangGraph persistem no PostgreSQL de forma nativa.
- **Testabilidade:** o padrão Repository + injeção de checkpointer permite rodar testes unitários e de integração rápidos com arquivos temporários (`tmp_path`) e `InMemorySaver`.

### Negativas / Trade-offs
- Exige Docker (ou instância local do PostgreSQL) para executar o modo padrão completo. Mitigado com `docker-compose.yml` enxuto e opção de fallback explícito documentado no `README.md`.
- CSVs não possuem controle de concorrência distribuída multi-instância (aceitável para o escopo single-node do desafio; escrita atômica mitiga corrupção local).

---

## Referências

- `docs/specs/SPEC-000-arquitetura-core-estado-e-dados.md`
- `docs/specs/SPEC-003-agente-credito.md`
- `docs/specs/SPEC-004-agente-entrevista-credito.md`
