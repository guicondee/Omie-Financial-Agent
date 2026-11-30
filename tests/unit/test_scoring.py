"""Formula de score, buckets, sinonimos e clamp (CA-004.1 e CA-004.2)."""

from src.domain.models import CreditInterviewData
from src.domain.scoring import (
    calculate_credit_score,
    dependent_bucket,
    normalize_debts,
    normalize_employment,
)


def _data(
    renda: float,
    despesas: float,
    emprego: str,
    dependentes: int,
    dividas: str,
) -> CreditInterviewData:
    return CreditInterviewData(
        renda_mensal=renda,
        despesas_fixas=despesas,
        tipo_emprego=emprego,  # type: ignore[arg-type]
        num_dependentes=dependentes,
        tem_dividas=dividas,  # type: ignore[arg-type]
    )


def test_score_formula_matches_spec_example() -> None:
    score = calculate_credit_score(_data(6000, 2000, "formal", 1, "não"))
    assert score == round((6000 / 2001) * 30 + 300 + 80 + 100)
    assert score == 570


def test_score_clamps_to_upper_and_lower_bounds() -> None:
    high = calculate_credit_score(_data(50000, 0, "formal", 0, "não"))
    low = calculate_credit_score(_data(0, 1000, "desempregado", 4, "sim"))
    assert high == 1000
    assert low == 0


def test_dependent_buckets_and_employment_weights() -> None:
    assert dependent_bucket(0) == 0
    assert dependent_bucket(1) == 1
    assert dependent_bucket(2) == 2
    assert dependent_bucket(3) == "3+"
    assert dependent_bucket(4) == "3+"

    formal = calculate_credit_score(_data(0, 0, "formal", 0, "sim"))
    autonomo = calculate_credit_score(_data(0, 0, "autônomo", 0, "sim"))
    desempregado = calculate_credit_score(_data(0, 0, "desempregado", 0, "sim"))
    assert formal - autonomo == 100
    assert autonomo - desempregado == 200


def test_debt_and_dependent_weights() -> None:
    base = calculate_credit_score(_data(0, 0, "desempregado", 0, "não"))
    with_debt = calculate_credit_score(_data(0, 0, "desempregado", 0, "sim"))
    one_dependent = calculate_credit_score(_data(0, 0, "desempregado", 1, "não"))
    three_dependents = calculate_credit_score(_data(0, 0, "desempregado", 3, "não"))
    assert base - with_debt == 200
    assert base - one_dependent == 20
    assert base - three_dependents == 70


def test_employment_and_debt_synonyms() -> None:
    assert normalize_employment("CLT") == "formal"
    assert normalize_employment("carteira assinada") == "formal"
    assert normalize_employment("empregado") == "formal"
    assert normalize_employment("MEI") == "autônomo"
    assert normalize_employment("freelancer") == "autônomo"
    assert normalize_employment("conta própria") == "autônomo"
    assert normalize_employment("sem emprego") == "desempregado"
    assert normalize_employment("desempregado") == "desempregado"
    assert normalize_debts("não") == "não"
    assert normalize_debts("nao tenho") == "não"
    assert normalize_debts("nenhuma") == "não"
    assert normalize_debts("sim") == "sim"
    assert normalize_debts("possuo") == "sim"
    assert normalize_debts("tenho dívidas") == "sim"
