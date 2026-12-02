"""Frases fixas da triagem, antes do guardrail de saída."""


def greeting() -> str:
    """Primeira fala. Pede o CPF e abre a etapa de autenticação."""
    return (
        "Olá! Seja bem-vindo(a) ao Banco Ágil. "
        "Para iniciarmos seu atendimento com segurança, por favor informe seu CPF."
    )


def ask_intent(first_name: str) -> str:
    """Cliente já autenticado, ainda sem assunto. Oferece crédito ou câmbio."""
    prefix = f"{first_name}, como" if first_name else "Como"
    return (
        f"{prefix} posso ajudar você hoje? Posso auxiliar com limite de crédito "
        "ou cotação de moedas."
    )


def ask_cpf_to_continue() -> str:
    """Retomada sem CPF coletado. Volta para a etapa de autenticação."""
    return "Para continuar, por favor informe seu CPF."


def input_blocked() -> str:
    """Fallback quando o guardrail de entrada recusa a mensagem."""
    return "Não foi possível processar essa mensagem. Por favor, tente novamente."


def farewell() -> str:
    """Despedida quando o cliente pede para encerrar ainda na triagem."""
    return (
        "Agradecemos o contato com o Banco Ágil! Sempre que precisar, estaremos à disposição. Até logo!"
    )


def ask_cpf() -> str:
    """Pede o CPF de novo quando a fala não trouxe um número."""
    return "Para iniciarmos com segurança, por favor informe seu CPF (11 dígitos)."


def invalid_cpf() -> str:
    """O número informado não passa na validação de CPF."""
    return "Não consegui reconhecer um CPF válido. Por favor, informe os 11 dígitos do seu CPF."


def ask_dob() -> str:
    """CPF aceito. Pede a data de nascimento para cruzar com o cadastro."""
    return "Obrigado! Agora, por favor, informe sua data de nascimento no formato DD/MM/AAAA."


def invalid_dob() -> str:
    """A data não está no formato aceito ou não é uma data válida."""
    return (
        "Não consegui validar a data de nascimento informada. "
        "Por favor, informe no formato DD/MM/AAAA (por exemplo, 15/03/1990)."
    )


def repository_unavailable() -> str:
    """O CSV de clientes falhou. Não conta como tentativa de autenticação."""
    return (
        "Estamos enfrentando uma instabilidade temporária ao validar seus dados. "
        "Por favor, tente novamente em instantes informando seu CPF ou me avise se "
        "preferir encerrar o atendimento."
    )


def auth_failed_final() -> str:
    """Terceira falha seguida. Encerra a sessão por segurança."""
    return (
        "Não foi possível confirmar sua identidade após três tentativas consecutivas. "
        "Por segurança, vamos encerrar este atendimento por aqui. Quando quiser, "
        "você pode tentar novamente mais tarde ou entrar em contato pelos nossos "
        "canais oficiais do Banco Ágil. Até logo!"
    )


def auth_retry(remaining: int) -> str:
    """CPF e data não conferem. Ainda há tentativas; pede o CPF de novo."""
    tentativa_label = "tentativa" if remaining == 1 else "tentativas"
    return (
        f"Os dados informados não conferem com nosso cadastro. "
        f"Você ainda tem {remaining} {tentativa_label}. "
        "Por favor, informe novamente seu CPF para tentarmos mais uma vez."
    )


def unknown_intent() -> str:
    """A fala não é crédito nem câmbio. Repete os dois assuntos possíveis."""
    return (
        "No momento posso ajudar você com consultas e aumento de limite de crédito "
        "ou cotação de moedas em tempo real. Com qual desses assuntos posso ajudar?"
    )


def welcome(first_name: str) -> str:
    """Autenticação ok. Confirma o nome e pergunta o assunto."""
    return (
        f"Olá, {first_name}! Sua identidade foi confirmada com sucesso. "
        "Como posso ajudar você hoje? Posso auxiliar com limite de crédito "
        "ou cotação de moedas."
    )
