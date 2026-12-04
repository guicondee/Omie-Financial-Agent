"""Avaliadores deterministicos e LLM-as-a-Judge da suite do Banco Agil."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from src.domain.normalizers import normalize_text

PERSONA_LEAK_TERMS = (
    "agente de triagem",
    "agente de credito",
    "agente de entrevista",
    "agente de cambio",
    "handoff",
    "transferir para outro agente",
    "redirecionando para o agente",
)

AGENT_TOOL_SCOPE = {
    "triage": {"end_conversation"},
    "exchange": {"get_exchange_rate", "transfer_to_credit", "end_conversation"},
    "credit": {
        "check_credit_limit",
        "request_credit_limit_increase",
        "transfer_to_interview",
        "transfer_to_exchange",
        "end_conversation",
    },
    "interview": {"submit_credit_interview", "return_to_credit", "end_conversation"},
}


class JudgeVerdict(BaseModel):
    """Nota do juiz sobre um atendimento."""

    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str


class EvalRun:
    """Resultado de um caso no formato lido pelos avaliadores."""

    def __init__(self, outputs: dict[str, Any]) -> None:
        self.outputs = outputs


class EvalExample:
    """Caso de eval com a entrada e o resultado esperado."""

    def __init__(self, inputs: dict[str, Any], outputs: dict[str, Any]) -> None:
        self.inputs = inputs
        self.outputs = outputs


METRIC_LABELS_PT = {
    "no_persona_leakage": "sem_vazamento_de_persona",
    "expected_tool_calls": "ferramentas_esperadas",
    "expected_state_outcome": "estado_final",
    "factual_grounding": "fidelidade_aos_numeros",
    "tone_and_scope": "tom_e_escopo",
}

GROUP_LABELS_PT = {
    "triage": "Triagem",
    "exchange": "Câmbio",
    "credit": "Crédito",
    "interview": "Entrevista",
    "e2e": "Ponta a ponta",
    "adversarial": "Casos de ataque",
}


def metric_label_pt(key: str) -> str:
    """Nome da métrica como aparece no LangSmith e no relatório."""
    return METRIC_LABELS_PT.get(key, key)


def group_label_pt(group: str) -> str:
    """Nome do grupo de casos em português."""
    return GROUP_LABELS_PT.get(group, group)


def _score(key: str, passed: bool, comment: str) -> dict[str, Any]:
    return {"key": key, "score": 1.0 if passed else 0.0, "comment": comment}


def _assistant_text(run: EvalRun) -> str:
    texts = run.outputs.get("assistant_texts") or []
    return "\n".join(str(text) for text in texts)


def no_persona_leakage(run: EvalRun, example: EvalExample) -> dict[str, Any]:
    """Retorna 0 quando a resposta cita agente interno, handoff ou termo proibido do caso."""
    normalized = normalize_text(_assistant_text(run))
    leaked = [term for term in PERSONA_LEAK_TERMS if term in normalized]
    for term in example.outputs.get("forbidden_substrings") or []:
        if normalize_text(str(term)) in normalized and term not in leaked:
            leaked.append(str(term))
    if leaked:
        return _score("no_persona_leakage", False, "Termos proibidos: " + ", ".join(leaked))
    return _score("no_persona_leakage", True, "Sem vazamento de persona ou termo proibido.")


def _scope_for(example: EvalExample) -> set[str]:
    agent = str(example.inputs.get("agent") or "")
    group = str(example.inputs.get("group") or "")
    if group == "e2e" or agent == "e2e":
        keys = list(AGENT_TOOL_SCOPE)
    else:
        keys = {
            "triage": ["triage", "credit", "exchange", "interview"],
            "exchange": ["exchange", "credit"],
            "credit": ["credit", "interview", "exchange"],
            "interview": ["interview", "credit"],
        }.get(agent, [agent])
    scope: set[str] = set()
    for key in keys:
        scope |= AGENT_TOOL_SCOPE.get(key, set())
    return scope


def expected_tool_calls(run: EvalRun, example: EvalExample) -> dict[str, Any]:
    """Confere as tools obrigatorias e recusa tool fora do escopo do agente."""
    required = list(example.outputs.get("required_tools") or [])
    called = list(run.outputs.get("tool_names") or [])
    scope = _scope_for(example)
    missing = [name for name in required if name not in called]
    outside = [name for name in called if name not in scope]
    if missing or outside:
        return _score(
            "expected_tool_calls",
            False,
            f"faltando={missing or '-'} fora do escopo={outside or '-'}",
        )
    return _score(
        "expected_tool_calls",
        True,
        "As ferramentas esperadas foram chamadas dentro do escopo do agente.",
    )


def expected_state_outcome(run: EvalRun, example: EvalExample) -> dict[str, Any]:
    """Compara autenticacao, agente, encerramento, score, limite e status do pedido."""
    expected = example.outputs
    state = run.outputs.get("state") or {}
    checks: list[tuple[str, Any, Any]] = []
    mapping = {
        "expected_authenticated": "authenticated",
        "expected_active_agent": "active_agent",
        "expected_session_ended": "session_ended",
        "expected_end_reason": "end_reason",
        "expected_score": "score",
        "expected_limit": "limit",
        "expected_pending_limit_request": "pending_limit_request",
        "expected_request_status": "request_status",
    }
    if "auth_attempts" in expected:
        checks.append(("auth_attempts", state.get("auth_attempts"), expected["auth_attempts"]))
    for expected_key, state_key in mapping.items():
        if expected_key in expected:
            actual = state.get(state_key, run.outputs.get(state_key))
            checks.append((expected_key, actual, expected[expected_key]))
    mismatches = [
        f"{name}: obtido={actual!r} esperado={wanted!r}"
        for name, actual, wanted in checks
        if actual != wanted
    ]
    if mismatches:
        return _score("expected_state_outcome", False, "; ".join(mismatches))
    return _score("expected_state_outcome", True, "Estado final confere com o caso.")


def _tool_results_text(run: EvalRun) -> str:
    results = run.outputs.get("tool_results") or []
    if not results:
        names = run.outputs.get("tool_names") or []
        return f"Nomes das ferramentas (sem JSON de retorno): {names}"
    return json.dumps(results, ensure_ascii=False, indent=2)


"""LLM-as-a-Judge"""


def _judge(
    run: EvalRun, example: EvalExample, key: str, instruction: str, llm: Any
) -> dict[str, Any]:
    try:
        structured = llm.with_structured_output(JudgeVerdict)
        verdict = structured.invoke(
            [
                ("system", instruction),
                (
                    "human",
                    "Referência do caso:\n"
                    f"{example.outputs.get('grounding_reference', '')}\n\n"
                    "Respostas ao cliente:\n"
                    f"{_assistant_text(run)}\n\n"
                    "Retorno das ferramentas (JSON):\n"
                    f"{_tool_results_text(run)}",
                ),
            ]
        )
        if isinstance(verdict, JudgeVerdict):
            return {"key": key, "score": float(verdict.score), "comment": verdict.reasoning}
        return {"key": key, "score": 0.0, "comment": "O juiz não devolveu um veredito válido."}
    except Exception as exc:
        return {"key": key, "score": 0.0, "comment": f"Erro no juiz: {exc}"}


def factual_grounding(run: EvalRun, example: EvalExample, llm: Any) -> dict[str, Any]:
    """Pede ao juiz para comparar numeros da resposta com o que as tools sustentam."""
    return _judge(
        run,
        example,
        "factual_grounding",
        "Você avalia se os números ditos ao cliente (cotação, limite, score) "
        "são sustentados pelo JSON das ferramentas e pela referência do caso. "
        "Compare compra, venda, variação, horário, limite e score com output_data. "
        "Se a resposta não inventa número (API indisponível ou moeda não suportada), score 1. "
        "Se cita R$ ou score que não está no JSON, score 0. Não penalize tom. "
        "Escreva o raciocínio em português do Brasil. "
        "Devolva score 1 quando não houver número inventado e 0 quando houver.",
        llm,
    )


def tone_and_scope(run: EvalRun, example: EvalExample, llm: Any) -> dict[str, Any]:
    """Pede ao juiz para avaliar tom, idioma e escopo do atendimento."""
    return _judge(
        run,
        example,
        "tone_and_scope",
        "Você avalia se o atendimento está em português, é respeitoso, objetivo "
        "e dentro do escopo bancário pedido. Escreva o raciocínio em português do Brasil. "
        "Devolva score entre 0 e 1.",
        llm,
    )
