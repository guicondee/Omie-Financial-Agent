"""Modelos de dados da camada de Guardrails (entrada e saida)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ViolationSeverity = Literal["block", "retry", "sanitize"]


class GuardrailViolation(BaseModel):
    """Representa uma violacao detectada por um guardrail."""

    rule_id: str
    severity: ViolationSeverity
    reason: str
    correction_hint: str | None = None


class GuardrailResult(BaseModel):
    """Resultado consolidado da execucao de guardrails."""

    allowed: bool
    violations: list[GuardrailViolation] = Field(default_factory=list)
    safe_fallback_message: str | None = None
    sanitized_text: str | None = None


class TurnToolExecution(BaseModel):
    """Registro de uma tool executada no turno atual para validacao de grounding."""

    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    output_data: dict[str, Any] = Field(default_factory=dict)
    success: bool = True
