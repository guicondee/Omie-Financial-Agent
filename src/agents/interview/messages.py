"""Frases fixas da entrevista. O modelo escreve a pergunta; estas cobrem o fallback."""

QUESTIONS = {
    "renda_mensal": "Qual é a sua renda mensal aproximada?",
    "tipo_emprego": "Você trabalha com carteira assinada, como autônomo ou está sem emprego?",
    "despesas_fixas": "Quais são suas despesas fixas mensais aproximadas?",
    "num_dependentes": "Quantos dependentes financeiros você tem?",
    "tem_dividas": "Você tem dívidas ativas? Pode responder sim ou não.",
}

INTERVIEW_FAREWELL = (
    "Tudo bem. Encerro o atendimento por aqui sem alterar seu perfil. "
    "Quando quiser retomar, é só chamar o Banco Ágil."
)
INTERVIEW_CANCELLED = "Sem problema. Seguimos com as informações do seu limite, sem alterar seu perfil."
INTERVIEW_UNAVAILABLE = (
    "Não consegui salvar a atualização do seu perfil agora por uma instabilidade interna. "
    "Podemos tentar de novo ou encerrar o atendimento."
)


def score_message(score: int) -> str:
    """Frase do score. O número tem de ser o score_credito do JSON, não um cálculo do modelo."""
    return f"Atualizei seu perfil. Seu novo score é {score}."


def next_question(missing: list[str], invalid_field: str | None, first_name: str) -> str:
    """Pergunta o que ainda falta. Usada pelo modelo offline e pelo fallback."""
    if invalid_field == "renda_mensal":
        return "A renda mensal precisa ser um valor zero ou positivo. Qual é a sua renda mensal aproximada?"
    if invalid_field == "despesas_fixas":
        return "As despesas fixas precisam ser um valor zero ou positivo. Quais são suas despesas fixas mensais aproximadas?"
    if invalid_field == "num_dependentes":
        return "Preciso de um número de dependentes, como 0, 1 ou 2. Quantos dependentes financeiros você tem?"
    if invalid_field == "tipo_emprego":
        return QUESTIONS["tipo_emprego"]
    pending = missing[:2]
    if invalid_field in pending:
        pending = [invalid_field]
    body = " ".join(QUESTIONS[field] for field in pending)
    if first_name and len(missing) == 5:
        return f"{first_name}, para atualizar seu perfil: {body}"
    return body
