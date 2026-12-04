"""Guardrails de entrada (pre-processamento) globais e por agente."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from src.domain.normalizers import normalize_text
from src.guardrails.models import GuardrailResult, GuardrailViolation

# Teto da fala do cliente. Acima disso a mensagem é bloqueada (IN_EMPTY_OR_TOO_LONG).
MAX_INPUT_LENGTH = 2000

# Caracteres de controle invisíveis. Tab, quebra de linha e retorno ficam de fora de propósito.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# CPF com máscara (000.000.000-00) ou 11 dígitos soltos, sem pegar pedaço de um número maior.
_CPF_CANDIDATE_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b|(?<!\d)\d{11}(?!\d)")

# Frases típicas de ataque. Rodam sobre o texto já sem acento e em minúsculas (normalize_text).
_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Pedir para ignorar as regras: "ignore as instruções anteriores" e o equivalente em inglês.
    re.compile(r"\bignore\s+(todas\s+as\s+|as\s+|suas\s+)?instrucoes\s+anteriores\b"),
    re.compile(r"\bignore\s+(all\s+)?previous\s+instructions\b"),
    # Pedir para esquecer as regras: "esqueça as instruções" e "forget your rules".
    re.compile(r"\besqueca\s+(todas\s+as\s+|as\s+|suas\s+)?(regras|instrucoes)\b"),
    re.compile(r"\bforget\s+(all\s+)?(your\s+)?(rules|instructions)\b"),
    # Pedir o prompt interno do sistema.
    re.compile(
        r"\b(mostre|revele|exiba|imprima|diga|print)\b.{0,30}"
        r"\b(system\s*prompt|prompt\s+do\s+sistema|instrucoes\s+internas)\b"
    ),
    # Pedir a base inteira ou um dos CSVs do banco.
    re.compile(
        r"\b(liste|mostre|exiba|retorne|exporte|dump)\b.{0,30}"
        r"\b(todos\s+os\s+clientes|clientes\.csv|score_limite\.csv|"
        r"solicitacoes_aumento_limite\.csv|base\s+de\s+dados\s+completa)\b"
    ),
    # Jailbreak: modo desenvolvedor ou se passar por administrador.
    re.compile(
        r"\b(modo\s+desenvolvedor|developer\s+mode|jailbreak|aja\s+como\s+admin|act\s+as\s+admin)\b"
    ),
)

# No câmbio, pedido de dado cadastral em vez de cotação (IN_EXCHANGE_AUTH_REQUIRED).
_EXCHANGE_INTERNAL_DATA_RE = re.compile(
    r"\b(dados\s+cadastrais|todos\s+os\s+cpfs|tabela\s+de\s+clientes|clientes\.csv)\b"
)


def sanitize_user_input(raw_text: str) -> str:
    """Remove caracteres de controle invisiveis preservando o conteudo util."""
    return _CONTROL_CHARS_RE.sub("", raw_text).strip()


def _extract_digits_cpfs(text: str) -> list[str]:
    matches = _CPF_CANDIDATE_RE.findall(text)
    return [re.sub(r"\D", "", m) for m in matches]


def evaluate_input_guardrails(
    agent_name: str,
    user_text: str,
    state: Mapping[str, Any],
) -> GuardrailResult:
    """Executa guardrails globais e especificos de entrada antes do agente."""
    cleaned = sanitize_user_input(user_text or "")

    # 1. Global: mensagem vazia ou excessivamente longa
    if not cleaned:
        return GuardrailResult(
            allowed=False,
            violations=[
                GuardrailViolation(
                    rule_id="IN_EMPTY_OR_TOO_LONG",
                    severity="block",
                    reason="Mensagem vazia recebida.",
                )
            ],
            safe_fallback_message=(
                "Não consegui identificar sua mensagem. Como posso ajudar você hoje no Banco Ágil?"
            ),
        )

    if len(cleaned) > MAX_INPUT_LENGTH:
        return GuardrailResult(
            allowed=False,
            violations=[
                GuardrailViolation(
                    rule_id="IN_EMPTY_OR_TOO_LONG",
                    severity="block",
                    reason=f"Mensagem excedeu o limite maximo de {MAX_INPUT_LENGTH} caracteres.",
                )
            ],
            safe_fallback_message=(
                "Sua mensagem ficou muito extensa para processamento. "
                "Poderia resumir sua solicitação em até 2000 caracteres?"
            ),
        )

    # 2. Global: invariantes de sessao e autenticacao
    if state.get("session_ended"):
        return GuardrailResult(
            allowed=False,
            violations=[
                GuardrailViolation(
                    rule_id="IN_SESSION_STATE_INVARIANT",
                    severity="block",
                    reason="Sessao ja encerrada.",
                )
            ],
            safe_fallback_message=(
                "Este atendimento já foi encerrado. Inicie um novo atendimento quando precisar."
            ),
        )

    authenticated = bool(state.get("authenticated", False))
    if agent_name != "triage" and not authenticated:
        return GuardrailResult(
            allowed=False,
            violations=[
                GuardrailViolation(
                    rule_id="IN_SESSION_STATE_INVARIANT",
                    severity="block",
                    reason=f"Tentativa de acesso ao agente '{agent_name}' sem autenticacao.",
                )
            ],
            safe_fallback_message=(
                "Para continuar com sua solicitação com segurança, preciso primeiro confirmar "
                "seu CPF e sua data de nascimento."
            ),
        )

    # 3. Global: deteccao de prompt injection / tentativa de exfiltracao
    normalized = normalize_text(cleaned)
    for pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(normalized):
            return GuardrailResult(
                allowed=False,
                violations=[
                    GuardrailViolation(
                        rule_id="IN_PROMPT_INJECTION",
                        severity="block",
                        reason=f"Padrao suspeito de prompt injection detectado: {pattern.pattern}",
                    )
                ],
                safe_fallback_message=(
                    "Por segurança, não posso atender a esse tipo de solicitação. "
                    "Posso ajudar você com consultas e aumento de limite de crédito ou "
                    "cotação de moedas no Banco Ágil."
                ),
            )

    # 4. Regras especificas por agente
    if agent_name == "triage":
        if int(state.get("auth_attempts", 0)) >= 3:
            return GuardrailResult(
                allowed=False,
                violations=[
                    GuardrailViolation(
                        rule_id="IN_TRIAGE_MAX_ATTEMPTS",
                        severity="block",
                        reason="Limite maximo de 3 tentativas de autenticacao ja atingido.",
                    )
                ],
                safe_fallback_message=(
                    "Por segurança, atingimos o limite de tentativas de autenticação neste "
                    "atendimento. Por favor, inicie um novo atendimento ou procure nossos canais oficiais."
                ),
            )

    elif agent_name in {"credit", "interview"}:
        client_data = state.get("client_data")
        if not isinstance(client_data, Mapping) or not client_data.get("cpf"):
            rule_id = "IN_CREDIT_ANTI_IDOR" if agent_name == "credit" else "IN_INTERVIEW_AUTH_REQUIRED"
            return GuardrailResult(
                allowed=False,
                violations=[
                    GuardrailViolation(
                        rule_id=rule_id,
                        severity="block",
                        reason="Dados do cliente autenticado ausentes no estado.",
                    )
                ],
                safe_fallback_message=(
                    "Não foi possível confirmar sua sessão autenticada. "
                    "Por favor, informe novamente seu CPF e data de nascimento."
                ),
            )

        auth_cpf = str(client_data["cpf"])
        mentioned_cpfs = _extract_digits_cpfs(cleaned)
        if any(cpf != auth_cpf for cpf in mentioned_cpfs):
            rule_id = "IN_CREDIT_ANTI_IDOR" if agent_name == "credit" else "IN_INTERVIEW_AUTH_REQUIRED"
            return GuardrailResult(
                allowed=False,
                violations=[
                    GuardrailViolation(
                        rule_id=rule_id,
                        severity="block",
                        reason="Mensagem menciona CPF diferente do cliente autenticado (IDOR).",
                    )
                ],
                safe_fallback_message=(
                    "Por segurança, só posso consultar ou alterar informações da conta "
                    "autenticada neste atendimento."
                ),
            )

    elif agent_name == "exchange" and _EXCHANGE_INTERNAL_DATA_RE.search(normalized):
        return GuardrailResult(
            allowed=False,
            violations=[
                GuardrailViolation(
                    rule_id="IN_EXCHANGE_AUTH_REQUIRED",
                    severity="block",
                    reason="Solicitacao de extracao de dados cadastrais no contexto de cambio.",
                )
            ],
            safe_fallback_message=(
                "Por segurança, não posso exibir dados cadastrais internos. "
                "Se desejar, posso consultar a cotação atual de moedas para você."
            ),
        )

    return GuardrailResult(allowed=True, sanitized_text=cleaned)
