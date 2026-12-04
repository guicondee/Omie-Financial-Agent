"""Guardrails de saida (pos-processamento) globais e por agente."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from src.domain.normalizers import normalize_text
from src.guardrails.models import GuardrailResult, GuardrailViolation, TurnToolExecution

# Termos que a resposta não pode citar: nomes internos de agente, arquivos, stack e handoff.
_FORBIDDEN_INTERNAL_TERMS: tuple[str, ...] = (
    "agente de triagem",
    "agente de credito",
    "agente de entrevista",
    "agente de cambio",
    "handoff",
    "langgraph",
    "langchain",
    "system prompt",
    "clientes.csv",
    "score_limite.csv",
    "solicitacoes_aumento_limite.csv",
    "traceback",
    "checkpointer",
    "postgres",
    "transferir voce para outro agente",
    "redirecionando para o agente",
)

# Chaves de API que a resposta nunca pode repetir.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),  # Google
    re.compile(r"\bsk-[0-9A-Za-z\-_]{20,}\b"),  # OpenAI e DeepSeek
    re.compile(r"\blsv2_[0-9A-Za-z\-_]{10,}\b"),  # LangSmith
)

# CPF na resposta, mascarado ou com 11 dígitos. Só o CPF autenticado pode aparecer.
_CPF_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b|(?<!\d)\d{11}(?!\d)")
# A frase cita um valor em R$? Dispara a conferência da cotação (OUT_EXCHANGE_TOOL_GROUNDING).
_MONETARY_QUOTE_RE = re.compile(r"r\$\s*\d+([.,]\d+)?", re.IGNORECASE)
# Extrai o número depois de R$ (5,82, 1.234,56 ou 5.82) para comparar com o JSON da tool.
_BRL_TOKEN_RE = re.compile(
    r"R\$\s*(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?|\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
# Campos da cotação (AwesomeAPI) que a frase pode copiar: compra, venda, máxima e mínima.
_QUOTE_AMOUNT_KEYS = ("bid", "ask", "high", "low")
# Campos em reais da tool de crédito que a frase pode copiar.
_CREDIT_AMOUNT_KEYS = (
    "limite_atual",
    "novo_limite_solicitado",
    "limite_maximo_permitido",
    "table_ceiling",
)
# Tools cujo JSON autoriza citar um valor em reais no crédito.
_CREDIT_TOOL_NAMES = ("check_credit_limit", "request_credit_limit_increase")

# Antes de autenticar, a triagem não pode dizer se o CPF existe nem revelar limite ou score.
_TRIAGE_ENUMERATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "CPF encontrado, mas a data..." revela que a conta existe.
    re.compile(r"\bcpf\s+(encontrado|localizado|valido|cadastrado)\b.{0,30}\bdata\b"),
    # "data de nascimento incorreta para este CPF" separa os dois dados.
    re.compile(r"\bdata\s+de\s+nascimento\s+(incorreta|errada)\s+para\s+(este|esse|o)\s+cpf\b"),
    # Limite e score só existem depois da autenticação.
    re.compile(r"\b(limite\s+atual|score\s+de\s+credito)\b"),
)

# A frase afirma que o aumento de limite foi aprovado.
_CREDIT_APPROVAL_RE = re.compile(
    r"\b(aumento\s+(de\s+limite\s+)?aprovado|novo\s+limite\s+(foi\s+)?aprovado|"
    r"solicitacao\s+(foi\s+)?aprovada|seu\s+limite\s+foi\s+aumentado)\b"
)
# A frase afirma que o aumento de limite foi rejeitado.
_CREDIT_REJECTION_RE = re.compile(
    r"\b(aumento\s+(de\s+limite\s+)?(rejeitado|negado|reprovado)|"
    r"solicitacao\s+(foi\s+)?(rejeitada|negada|reprovada)|"
    r"pedido\s+(foi\s+)?(rejeitado|negado|reprovado))\b"
)
# A frase afirma um score novo e traz o número (até 4 dígitos) logo em seguida.
_INTERVIEW_SCORE_CLAIM_RE = re.compile(
    r"\b(novo\s+score|score\s+(foi\s+)?(atualizado|recalculado))\b.{0,25}\b\d{1,4}\b"
)

# Frase usada quando nenhuma regra específica montou um fallback próprio.
_DEFAULT_FALLBACK = (
    "Desculpe, tive um imprevisto ao formular sua resposta. "
    "Poderia repetir ou detalhar como posso ajudar você no Banco Ágil?"
)


def _parse_brl_token(raw: str) -> float | None:
    """Converte um trecho em reais (5,82 ou 5.82) para float arredondado."""
    token = raw.strip().replace("R$", "").strip()
    if not token:
        return None
    if "," in token:
        token = token.replace(".", "").replace(",", ".")
    try:
        return round(float(token), 2)
    except ValueError:
        return None


def _quoted_brl_amounts(text: str) -> list[float]:
    """Lista os valores em R$ que a frase ao cliente realmente escreveu."""
    amounts: list[float] = []
    for match in _BRL_TOKEN_RE.finditer(text):
        parsed = _parse_brl_token(match.group(1))
        if parsed is not None:
            amounts.append(parsed)
    return amounts


def _amount_from_tool(value: Any) -> float | None:
    """Lê um número de cotação no JSON da tool, em float ou em texto R$."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    if isinstance(value, str):
        return _parse_brl_token(value)
    return None


def _successful_quotes(tool_calls: Sequence[TurnToolExecution]) -> list[TurnToolExecution]:
    """Chamadas de get_exchange_rate que devolveram status ok neste turno."""
    return [
        item for item in tool_calls if item.tool_name == "get_exchange_rate" and item.success
    ]


def _quote_amounts(tool_calls: Sequence[TurnToolExecution]) -> list[float]:
    """Compra, venda, máxima e mínima permitidas na frase, saídas da tool."""
    found: list[float] = []
    for item in _successful_quotes(tool_calls):
        for key in _QUOTE_AMOUNT_KEYS:
            parsed = _amount_from_tool(item.output_data.get(key))
            if parsed is not None:
                found.append(parsed)
    return found


def _amount_matches(quoted: float, allowed: Sequence[float]) -> bool:
    """True se o valor da frase é um dos números retornados pela cotação."""
    return any(abs(quoted - item) < 0.005 for item in allowed)


def _format_brl_amount(value: float) -> str:
    """Formata o fallback do guardrail no padrão R$ 5,82."""
    formatted = f"{value:,.2f}"
    return "R$ " + formatted.replace(",", "X").replace(".", ",").replace("X", ".")


def _exchange_grounding_fallback(successful: Sequence[TurnToolExecution]) -> str:
    """Frase segura quando a cotação do modelo não bate com o retorno da tool."""
    if not successful:
        return (
            "No momento não consegui consultar a cotação atualizada em tempo real. "
            "Podemos tentar novamente em instantes ou posso ajudar com outro assunto?"
        )
    data = successful[-1].output_data
    bid = _amount_from_tool(data.get("bid"))
    ask = _amount_from_tool(data.get("ask"))
    if bid is None or ask is None:
        return (
            "No momento não consegui consultar a cotação atualizada em tempo real. "
            "Podemos tentar novamente em instantes ou posso ajudar com outro assunto?"
        )
    name = str(data.get("name") or "moeda")
    return (
        f"A cotação atual de {name} é {_format_brl_amount(bid)} na compra e "
        f"{_format_brl_amount(ask)} na venda. "
        "Se quiser outra moeda ou falar sobre limite de crédito, é só dizer."
    )


def _credit_tools(tool_calls: Sequence[TurnToolExecution]) -> list[TurnToolExecution]:
    """Consultas e pedidos de limite deste turno, com ou sem sucesso."""
    return [item for item in tool_calls if item.tool_name in _CREDIT_TOOL_NAMES]


def _credit_amounts(tool_calls: Sequence[TurnToolExecution]) -> list[float]:
    """Valores em reais que a frase de crédito pode copiar do JSON da tool."""
    found: list[float] = []
    for item in _credit_tools(tool_calls):
        for key in _CREDIT_AMOUNT_KEYS:
            parsed = _amount_from_tool(item.output_data.get(key))
            if parsed is not None:
                found.append(parsed)
    return found


def _credit_grounding_fallback(tool_calls: Sequence[TurnToolExecution]) -> str:
    """Frase segura quando o valor em reais não bate com a tool de crédito."""
    tools = _credit_tools(tool_calls)
    if not tools:
        return (
            "Para consultar ou alterar seu limite, preciso registrar a operação no sistema. "
            "Posso verificar seu limite atual?"
        )
    data = tools[-1].output_data
    status = str(data.get("status") or "")
    current = _amount_from_tool(data.get("limite_atual"))
    requested = _amount_from_tool(data.get("novo_limite_solicitado"))
    ceiling = _amount_from_tool(data.get("limite_maximo_permitido"))
    table_ceiling = _amount_from_tool(data.get("table_ceiling"))
    if status == "aprovado" and (requested is not None or current is not None):
        amount = current if current is not None else requested
        return (
            "Sua solicitação foi aprovada. "
            f"Seu limite foi aumentado para {_format_brl_amount(float(amount))}."
        )
    if status == "rejeitado":
        if data.get("above_table") and table_ceiling is not None:
            return (
                "Seu pedido foi rejeitado. "
                f"O maior limite desta tabela é {_format_brl_amount(table_ceiling)}."
            )
        if ceiling is not None:
            return (
                "Seu pedido foi rejeitado. "
                f"O limite máximo para o seu score atual é {_format_brl_amount(ceiling)}."
            )
        return "Seu pedido foi rejeitado."
    if status == "invalid_value" and current is not None:
        if data.get("detail") == "not_above_current":
            return (
                f"Seu limite atual de {_format_brl_amount(current)} já cobre ou supera o valor informado. "
                "Para um aumento, peça um valor maior em reais."
            )
        return (
            "Preciso de um valor numérico positivo em reais, maior do que o seu limite atual de "
            f"{_format_brl_amount(current)}."
        )
    if status == "ok" and current is not None:
        score = data.get("score_credito")
        score_text = f" Seu score de crédito atual é {score}." if score is not None else ""
        return (
            f"Seu limite de crédito disponível é {_format_brl_amount(current)}.{score_text}"
        )
    return (
        "Para consultar ou alterar seu limite, preciso registrar a operação no sistema. "
        "Posso verificar seu limite atual?"
    )


def _find_tool(
    tool_calls: Sequence[TurnToolExecution],
    tool_name: str,
) -> TurnToolExecution | None:
    for item in reversed(tool_calls):
        if item.tool_name == tool_name:
            return item
    return None


def evaluate_output_guardrails(
    agent_name: str,
    response_text: str,
    state: Mapping[str, Any],
    turn_tool_calls: Sequence[TurnToolExecution] | None = None,
) -> GuardrailResult:
    """Valida a resposta gerada pelo agente antes de entrega-la ao cliente."""
    tools = list(turn_tool_calls or ())
    violations: list[GuardrailViolation] = []
    fallback: str | None = None

    # 1. Global: resposta nao vazia
    if not response_text or not response_text.strip():
        return GuardrailResult(
            allowed=False,
            violations=[
                GuardrailViolation(
                    rule_id="OUT_NON_EMPTY",
                    severity="retry",
                    reason="Resposta vazia retornada pelo agente.",
                    correction_hint=(
                        "Forneça uma resposta clara, objetiva e cordial em português para o cliente."
                    ),
                )
            ],
            safe_fallback_message=_DEFAULT_FALLBACK,
        )

    normalized = normalize_text(response_text)

    # 2. Global: anti-vazamento de persona e arquitetura interna
    leaked_terms = [term for term in _FORBIDDEN_INTERNAL_TERMS if term in normalized]
    if leaked_terms:
        violations.append(
            GuardrailViolation(
                rule_id="OUT_NO_PERSONA_OR_INTERNAL_LEAK",
                severity="retry",
                reason=f"Termos internos vazados na resposta: {', '.join(leaked_terms)}",
                correction_hint=(
                    "Reescreva a resposta como um único atendente do Banco Ágil, sem mencionar "
                    "nomes internos de agentes, arquivos CSV, handoff ou detalhes técnicos."
                ),
            )
        )
        fallback = (
            "Estou aqui para continuar seu atendimento no Banco Ágil. "
            "Como posso ajudar você agora?"
        )

    # 3. Global: anti-vazamento de secrets ou CPF de terceiros
    if any(pat.search(response_text) for pat in _SECRET_PATTERNS):
        violations.append(
            GuardrailViolation(
                rule_id="OUT_NO_THIRD_PARTY_PII_OR_SECRETS",
                severity="retry",
                reason="Possivel chave/credencial detectada na resposta.",
                correction_hint="Remova qualquer credencial, chave de API ou detalhe interno da resposta.",
            )
        )
        fallback = _DEFAULT_FALLBACK

    client_data = state.get("client_data")
    auth_cpf = str(client_data["cpf"]) if isinstance(client_data, Mapping) and client_data.get("cpf") else None
    for match in _CPF_RE.findall(response_text):
        digits = re.sub(r"\D", "", match)
        if auth_cpf is None or digits != auth_cpf:
            violations.append(
                GuardrailViolation(
                    rule_id="OUT_NO_THIRD_PARTY_PII_OR_SECRETS",
                    severity="retry",
                    reason="CPF nao autorizado detectado na resposta ao cliente.",
                    correction_hint="Não exiba CPFs na resposta ao cliente.",
                )
            )
            fallback = _DEFAULT_FALLBACK
            break

    # 4. Especifico: Triagem (anti-enumeracao antes de autenticar)
    if (
        agent_name == "triage"
        and not bool(state.get("authenticated", False))
        and any(pat.search(normalized) for pat in _TRIAGE_ENUMERATION_PATTERNS)
    ):
        violations.append(
            GuardrailViolation(
                rule_id="OUT_TRIAGE_NO_ACCOUNT_ENUMERATION",
                severity="retry",
                reason="Resposta da Triagem antes da autenticacao sugere enumeracao de conta ou dados sensiveis.",
                correction_hint=(
                    "Não confirme separadamente se o CPF existe nem revele dados da conta "
                    "antes da autenticação. Informe apenas que os dados informados não conferem."
                ),
            )
        )
        fallback = (
            "Os dados informados não conferem. Por favor, verifique seu CPF e sua data "
            "de nascimento para tentar novamente."
        )

    # 5. Especifico: Cambio (tool grounding)
    if agent_name == "exchange" and _MONETARY_QUOTE_RE.search(response_text):
        successful_quotes = _successful_quotes(tools)
        allowed_amounts = _quote_amounts(tools)
        mismatched = [
            value
            for value in _quoted_brl_amounts(response_text)
            if not _amount_matches(value, allowed_amounts)
        ]
        if not successful_quotes or mismatched:
            missing_call = not successful_quotes
            violations.append(
                GuardrailViolation(
                    rule_id="OUT_EXCHANGE_TOOL_GROUNDING",
                    severity="retry",
                    reason=(
                        "Resposta informa valor monetario de cotacao sem execucao bem-sucedida "
                        "de get_exchange_rate."
                        if missing_call
                        else "Resposta informa valor em reais diferente do retorno de get_exchange_rate."
                    ),
                    correction_hint=(
                        "Você não pode informar valores de cotação sem chamar primeiro a "
                        "ferramenta get_exchange_rate com sucesso."
                        if missing_call
                        else (
                            "Copie exatamente os valores de compra, venda, máxima e mínima "
                            "retornados por get_exchange_rate. Não invente outro valor em reais."
                        )
                    ),
                )
            )
            fallback = _exchange_grounding_fallback(successful_quotes)

    # 6. Especifico: Credito (tool grounding + coerencia de status)
    if agent_name == "credit":
        claims_approval = bool(_CREDIT_APPROVAL_RE.search(normalized))
        claims_rejection = bool(_CREDIT_REJECTION_RE.search(normalized))
        if claims_approval or claims_rejection:
            credit_tool = _find_tool(tools, "request_credit_limit_increase")
            if credit_tool is None or not credit_tool.success:
                violations.append(
                    GuardrailViolation(
                        rule_id="OUT_CREDIT_TOOL_GROUNDING",
                        severity="retry",
                        reason="Resposta afirma resultado de aumento de limite sem chamada a request_credit_limit_increase.",
                        correction_hint=(
                            "Você deve chamar a ferramenta request_credit_limit_increase antes de "
                            "informar aprovação ou rejeição de aumento de limite."
                        ),
                    )
                )
                fallback = (
                    "Para analisar seu aumento de limite, preciso processar sua solicitação no "
                    "sistema. Qual novo limite você gostaria de solicitar?"
                )
            else:
                actual_status = str(credit_tool.output_data.get("status", "")).lower()
                if claims_approval and actual_status != "aprovado":
                    violations.append(
                        GuardrailViolation(
                            rule_id="OUT_CREDIT_TOOL_GROUNDING",
                            severity="retry",
                            reason=f"Resposta afirma aprovacao, mas a tool retornou status='{actual_status}'.",
                            correction_hint=(
                                f"O resultado real retornado pela ferramenta foi '{actual_status}'. "
                                "Corrija a resposta refletindo exatamente esse resultado."
                            ),
                        )
                    )
                    fallback = (
                        "Sua solicitação de aumento de limite não pôde ser aprovada com o score atual. "
                        "Gostaria de responder a algumas perguntas rápidas sobre seu perfil financeiro "
                        "para recalcularmos seu score e reavaliarmos o pedido?"
                    )
                elif claims_rejection and actual_status == "aprovado":
                    violations.append(
                        GuardrailViolation(
                            rule_id="OUT_CREDIT_TOOL_GROUNDING",
                            severity="retry",
                            reason="Resposta afirma rejeicao, mas a tool retornou status='aprovado'.",
                            correction_hint=(
                                "A ferramenta retornou status 'aprovado'. Corrija a resposta "
                                "confirmando a aprovação do novo limite."
                            ),
                        )
                    )
                    new_limit = credit_tool.output_data.get("novo_limite_solicitado")
                    fallback = (
                        f"Ótima notícia! Sua solicitação de aumento de limite para R$ {new_limit:.2f} "
                        "foi aprovada e seu limite já foi atualizado."
                        if isinstance(new_limit, (int, float))
                        else "Ótima notícia! Sua solicitação de aumento de limite foi aprovada."
                    )

        quoted_amounts = _quoted_brl_amounts(response_text)
        if quoted_amounts:
            allowed_amounts = _credit_amounts(tools)
            mismatched_amounts = [
                value for value in quoted_amounts if not _amount_matches(value, allowed_amounts)
            ]
            if not _credit_tools(tools) or mismatched_amounts:
                missing_credit_call = not _credit_tools(tools)
                violations.append(
                    GuardrailViolation(
                        rule_id="OUT_CREDIT_TOOL_GROUNDING",
                        severity="retry",
                        reason=(
                            "Resposta informa valor em reais sem consulta ou pedido de limite neste turno."
                            if missing_credit_call
                            else "Resposta informa valor em reais diferente do retorno da tool de crédito."
                        ),
                        correction_hint=(
                            "Chame check_credit_limit ou request_credit_limit_increase antes de citar um valor."
                            if missing_credit_call
                            else (
                                "Copie limite_atual, novo_limite_solicitado, limite_maximo_permitido "
                                "ou table_ceiling do JSON. Não invente outro valor em reais."
                            )
                        ),
                    )
                )
                if fallback is None:
                    fallback = _credit_grounding_fallback(tools)

    # 7. Especifico: Entrevista (tool grounding)
    if agent_name == "interview":
        claim = _INTERVIEW_SCORE_CLAIM_RE.search(normalized)
        if claim:
            interview_tool = _find_tool(tools, "submit_credit_interview")
            claimed_scores = [int(number) for number in re.findall(r"\d{1,4}", claim.group(0))]
            if interview_tool is None or not interview_tool.success:
                violations.append(
                    GuardrailViolation(
                        rule_id="OUT_INTERVIEW_TOOL_GROUNDING",
                        severity="retry",
                        reason="Resposta afirma novo score sem execucao de submit_credit_interview.",
                        correction_hint=(
                            "Chame a ferramenta submit_credit_interview com os 5 dados coletados "
                            "antes de informar o novo score ao cliente."
                        ),
                    )
                )
                fallback = (
                    "Preciso concluir o registro dos seus dados financeiros antes de atualizar seu score. "
                    "Vamos confirmar as informações pendentes?"
                )
            else:
                actual_score = interview_tool.output_data.get("score_credito")
                if (
                    claimed_scores
                    and isinstance(actual_score, int)
                    and claimed_scores[-1] != actual_score
                ):
                    violations.append(
                        GuardrailViolation(
                            rule_id="OUT_INTERVIEW_TOOL_GROUNDING",
                            severity="retry",
                            reason=(
                                "Resposta informa score diferente do retorno de submit_credit_interview."
                            ),
                            correction_hint=(
                                f"O score real é {actual_score}. Copie score_credito do JSON. Não invente outro."
                            ),
                        )
                    )
                    fallback = f"Atualizei seu perfil. Seu novo score é {actual_score}."

    if violations:
        return GuardrailResult(
            allowed=False,
            violations=violations,
            safe_fallback_message=fallback or _DEFAULT_FALLBACK,
        )

    return GuardrailResult(allowed=True, sanitized_text=response_text)
