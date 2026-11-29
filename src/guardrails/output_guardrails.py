"""Guardrails de saida (pos-processamento) globais e por agente."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from src.domain.normalizers import normalize_text
from src.guardrails.models import GuardrailResult, GuardrailViolation, TurnToolExecution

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

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\blsv2_[0-9A-Za-z\-_]{10,}\b"),
)

_CPF_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b|(?<!\d)\d{11}(?!\d)")
_MONETARY_QUOTE_RE = re.compile(r"r\$\s*\d+([.,]\d+)?", re.IGNORECASE)

_TRIAGE_ENUMERATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcpf\s+(encontrado|localizado|valido|cadastrado)\b.{0,30}\bdata\b"),
    re.compile(r"\bdata\s+de\s+nascimento\s+(incorreta|errada)\s+para\s+(este|esse|o)\s+cpf\b"),
    re.compile(r"\b(limite\s+atual|score\s+de\s+credito)\b"),
)

_CREDIT_APPROVAL_RE = re.compile(
    r"\b(aumento\s+(de\s+limite\s+)?aprovado|novo\s+limite\s+(foi\s+)?aprovado|"
    r"solicitacao\s+(foi\s+)?aprovada|seu\s+limite\s+foi\s+aumentado)\b"
)
_CREDIT_REJECTION_RE = re.compile(
    r"\b(aumento\s+(de\s+limite\s+)?(rejeitado|negado|reprovado)|"
    r"solicitacao\s+(foi\s+)?(rejeitada|negada|reprovada)|"
    r"pedido\s+(foi\s+)?(rejeitado|negado|reprovado))\b"
)
_INTERVIEW_SCORE_CLAIM_RE = re.compile(
    r"\b(novo\s+score|score\s+(foi\s+)?(atualizado|recalculado))\b.{0,25}\b\d{1,4}\b"
)

_DEFAULT_FALLBACK = (
    "Desculpe, tive um imprevisto ao formular sua resposta. "
    "Poderia repetir ou detalhar como posso ajudar você no Banco Ágil?"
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
        exchange_tool = _find_tool(tools, "get_exchange_rate")
        if exchange_tool is None or not exchange_tool.success:
            violations.append(
                GuardrailViolation(
                    rule_id="OUT_EXCHANGE_TOOL_GROUNDING",
                    severity="retry",
                    reason="Resposta informa valor monetario de cotacao sem execucao bem-sucedida de get_exchange_rate.",
                    correction_hint=(
                        "Você não pode informar valores de cotação sem chamar primeiro a "
                        "ferramenta get_exchange_rate com sucesso."
                    ),
                )
            )
            fallback = (
                "No momento não consegui consultar a cotação atualizada em tempo real. "
                "Podemos tentar novamente em instantes ou posso ajudar com outro assunto?"
            )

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

    # 7. Especifico: Entrevista (tool grounding)
    if agent_name == "interview" and _INTERVIEW_SCORE_CLAIM_RE.search(normalized):
        interview_tool = _find_tool(tools, "submit_credit_interview")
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

    if violations:
        return GuardrailResult(
            allowed=False,
            violations=violations,
            safe_fallback_message=fallback or _DEFAULT_FALLBACK,
        )

    return GuardrailResult(allowed=True, sanitized_text=response_text)
