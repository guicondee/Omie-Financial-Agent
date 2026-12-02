"""Leitura de valores falados na entrevista, sem escalar dependentes."""

from src.agents.interview.rules import InterviewAnswers, absorb_interview_answer


def test_interview_reads_mil_for_income_and_keeps_dependents() -> None:
    answers = InterviewAnswers()
    absorb_interview_answer(answers, "minha renda é 10 mil", ["renda_mensal"])
    absorb_interview_answer(answers, "tenho 2 dependentes", ["num_dependentes"])
    assert answers.renda_mensal == 10000.0
    assert answers.num_dependentes == 2


def test_interview_reads_unlabeled_mil_as_income() -> None:
    answers = InterviewAnswers()
    absorb_interview_answer(answers, "10 mil", ["renda_mensal"])
    assert answers.renda_mensal == 10000.0
    assert answers.num_dependentes is None


def test_interview_keeps_amount_beside_dependent() -> None:
    answers = InterviewAnswers()
    absorb_interview_answer(answers, "9 mil, carteira assinada", ["renda_mensal", "tipo_emprego"])
    absorb_interview_answer(answers, "4 mil, 1 dependente", ["despesas_fixas", "num_dependentes"])
    absorb_interview_answer(answers, "3 mil, não tenho dívidas", ["despesas_fixas", "tem_dividas"])
    assert answers.renda_mensal == 9000.0
    assert answers.tipo_emprego == "formal"
    assert answers.despesas_fixas == 4000.0
    assert answers.num_dependentes == 1
    assert answers.tem_dividas == "não"
