"""Frases fixas da entrevista. O modelo escreve a pergunta; estas cobrem o fallback."""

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
