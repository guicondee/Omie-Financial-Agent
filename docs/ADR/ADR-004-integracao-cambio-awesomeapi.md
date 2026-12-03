# ADR-004: Integração de Câmbio em Tempo Real via AwesomeAPI

- **Status:** Aceito
- **Data:** 2026-11-29
- **Decisores:** Equipe Banco Ágil

---

## Contexto

O **Agente de Câmbio** deve consultar a cotação atual do dólar (ou outra moeda solicitada pelo cliente) em tempo real usando uma API externa, apresentar os dados de forma clara e encerrar o atendimento específico de cotação amigavelmente. Além disso, precisa lidar de forma controlada com erros de rede, API indisponível ou moeda inválida/não suportada.

---

## Decisão

Utilizaremos a **AwesomeAPI de Cotações** (`https://economia.awesomeapi.com.br/json/last/{MOEDA}-BRL`) encapsulada em um cliente dedicado (`src/services/awesomeapi.py`, classe `AwesomeApiClient`) usando `httpx`:

1. **Por que AwesomeAPI:**
   - Gratuita e **não requer chave de API** para uso básico em desenvolvimento/avaliação (reduz atrito no setup de quem for testar o projeto).
   - Foco nativo no mercado brasileiro, retornando pares diretamente contra o Real (`BRL`) com `bid` (compra), `ask` (venda), `pctChange` (variação %), `high`, `low` e `create_date`.
   - Baixa latência e resposta JSON estruturada (mais confiável e determinística do que busca web genérica).
2. **Normalização de moedas na camada de serviço:**
   - Suporte a códigos ISO (ex.: `USD`, `EUR`, `GBP`, `ARS`, `CAD`, `JPY`, `CHF`, `BTC`) e aliases em português (ex.: `"dólar"` -> `USD`, `"euro"` -> `EUR`, `"libra"` -> `GBP`, `"peso argentino"` -> `ARS`, `"bitcoin"` -> `BTC`).
   - Caso o cliente solicite cotação sem especificar moeda ou peça "dólar", o par padrão é `USD-BRL`.
3. **Resiliência e tratamento de erros:**
   - Timeout explícito (`timeout=8.0` segundos) e tratamento específico para `httpx.TimeoutException`, `httpx.RequestError`, HTTP `404` (moeda/par não encontrado) e HTTP `5xx`/payload malformado.
   - Exceções internas tipadas (`UnsupportedCurrencyError`, `ExchangeAPIUnavailableError`) convertidas pela tool do agente em respostas estruturadas claras para que o agente informe o cliente com transparência e registre log técnico sem quebrar o atendimento.

---

## Alternativas Consideradas

### Alternativa A: Tavily / SerpAPI (busca web citada como exemplo no PDF)
- **Prós:** Flexível para perguntas abertas.
- **Contras:** Exige cadastro e API key adicional; retorna snippets de texto não estruturados sujeitos a dados desatualizados ou ruído de parsing.

### Alternativa B: Frankfurter API (Banco Central Europeu)
- **Prós:** Gratuita e sem API key.
- **Contras:** Atualiza apenas uma vez por dia útil (referência ECB, não tempo real) e tem cobertura menor para moedas latino-americanas/cripto em relação ao BRL.

---

## Consequências

### Positivas
- **Setup sem fricção:** avaliadores não precisam criar uma terceira chave de API apenas para testar câmbio.
- **Dados estruturados e precisos:** evita alucinação numérica do LLM na hora de informar a cotação.
- **Testabilidade total:** requisições `httpx` são facilmente mockadas com `respx` na suíte de testes unitários.

### Negativas / Trade-offs
- Sujeita a eventuais rate limits ou indisponibilidade temporária da API pública gratuita. Mitigado com timeout curto, mensagens de erro amigáveis e logging técnico.

---

## Referências

- `docs/specs/SPEC-002-agente-cambio.md`
- `docs/specs/SPEC-000-arquitetura-core-estado-e-dados.md`
