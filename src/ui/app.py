"""Interface Streamlit do Banco Agil (chat principal + sidebar de inspecao)."""

# A raiz entra no path antes dos imports de src para o `streamlit run src/ui/app.py`.
# ruff: noqa: E402

from __future__ import annotations

import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.types import Command

from src.agents.graph import build_bank_graph
from src.agents.state import create_initial_state
from src.config.checkpointer import CheckpointerBundle, create_checkpointer
from src.config.llm import resolve_llm_provider
from src.config.logging import configure_logging, get_logger
from src.config.observability import build_run_config, configure_observability
from src.config.settings import LLMProvider, Settings, get_settings
from src.domain.exceptions import LLMConfigurationError
from src.repositories.base import read_csv_rows

logger = get_logger(__name__)


@st.cache_resource
def _get_checkpointer_bundle() -> CheckpointerBundle:
    """Abre o Postgres uma vez por processo. Se o banco cair, devolve memória local."""
    settings = get_settings()
    configure_logging(settings.log_level)
    return create_checkpointer(settings, allow_memory_fallback=True)


@st.cache_resource
def _get_compiled_graph(provider: LLMProvider) -> Any:
    """Compila o grafo com esse checkpointer e com o provedor resolvido."""
    settings = get_settings()
    bundle = _get_checkpointer_bundle()
    return build_bank_graph(
        checkpointer=bundle.checkpointer,
        llm_provider=provider,
        settings=settings,
    )


def _get_pending_interrupt_message(snapshot: Any) -> str | None:
    """Lê, no snapshot, o texto guardado dentro do interrupt() pausado."""
    tasks = getattr(snapshot, "tasks", None) or ()
    for task in tasks:
        interrupts = getattr(task, "interrupts", None) or ()
        for item in interrupts:
            value = getattr(item, "value", None)
            if isinstance(value, dict) and value.get("message"):
                return str(value["message"])
            if isinstance(value, str) and value.strip():
                return value
    return None


def _has_pending_interrupt(snapshot: Any) -> bool:
    """Diz se alguma task do snapshot ainda tem um interrupt() sem retomada."""
    tasks = getattr(snapshot, "tasks", None) or ()
    return any(bool(getattr(task, "interrupts", None)) for task in tasks)


def _extract_visible_messages(snapshot: Any) -> list[tuple[str, str]]:
    """Monta a lista (papel, texto) do histórico, incluindo a pergunta da pausa."""
    values = getattr(snapshot, "values", None) or {}
    raw_messages: list[BaseMessage] = values.get("messages", [])
    visible: list[tuple[str, str]] = []

    for msg in raw_messages:
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        if not content.strip():
            continue
        if isinstance(msg, HumanMessage):
            visible.append(("user", content))
        elif isinstance(msg, AIMessage):
            visible.append(("assistant", content))

    interrupt_msg = _get_pending_interrupt_message(snapshot)
    if interrupt_msg and (not visible or visible[-1] != ("assistant", interrupt_msg)):
        visible.append(("assistant", interrupt_msg))

    return visible


def _assistant_texts(snapshot: Any) -> list[str]:
    """Filtra dessa lista só os textos cujo papel é assistant."""
    return [content for role, content in _extract_visible_messages(snapshot) if role == "assistant"]


def _new_assistant_texts(before: Any, after: Any) -> list[str]:
    """Retorna apenas as falas novas do assistente, ja persistidas no estado."""
    previous = _assistant_texts(before)
    current = _assistant_texts(after)
    if current[: len(previous)] == previous:
        return current[len(previous) :]
    return [text for text in current if text not in previous]


def _word_chunks(text: str) -> Iterator[str]:
    """Quebra a string em palavras e devolve uma a uma, com uma pausa curta."""
    words = text.split(" ")
    for index, word in enumerate(words):
        yield word if index == len(words) - 1 else f"{word} "
        time.sleep(0.03)


def _stream_assistant_replies(texts: list[str]) -> None:
    """Desenha cada fala nova do assistente palavra por palavra."""
    for text in texts:
        if not text.strip():
            continue
        with st.chat_message("assistant"):
            st.write_stream(_word_chunks(text))


def _active_model(settings: Settings, provider: LLMProvider) -> str:
    """Devolve o nome do modelo do provedor que está em uso."""
    if provider == "deepseek":
        return settings.deepseek_model
    return settings.google_model


def _render_sidebar(
    settings: Settings,
    bundle: CheckpointerBundle,
    snapshot: Any,
    provider: LLMProvider,
) -> None:
    """Desenha o painel com thread, agente ativo, autenticação e os CSVs."""
    with st.sidebar:
        st.header("Painel de Inspeção")
        st.caption("Modo técnico para avaliação — não aparece para o cliente no chat.")

        st.caption(f"Provedor: `{provider}`")
        st.caption(f"Modelo configurado: `{_active_model(settings, provider)}`")

        st.divider()
        st.subheader("Sessão (PostgreSQL Checkpointer)")
        st.code(st.session_state.thread_id, language=None)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Iniciar Novo Atendimento", use_container_width=True):
                st.session_state.thread_id = str(uuid.uuid4())
                st.session_state.initialized_threads.discard(st.session_state.thread_id)
                st.rerun()
        with col2:
            if st.button("Recarregar", use_container_width=True):
                st.rerun()

        resume_id = st.text_input(
            "Retomar Thread ID existente",
            placeholder="Cole um thread_id salvo no Postgres",
        )
        if st.button("Carregar Thread", use_container_width=True) and resume_id.strip():
            st.session_state.thread_id = resume_id.strip()
            st.session_state.initialized_threads.add(resume_id.strip())
            st.rerun()

        st.divider()
        st.subheader("Telemetria")
        obs = configure_observability(settings)
        st.markdown(f"- **Checkpointer:** `{bundle.backend}`")
        if bundle.warning:
            st.warning(bundle.warning)
        obs_label = (
            f"Ativo (`{obs.project}` | PII Masking: `{'ON' if obs.mask_pii else 'OFF'}`)"
            if obs.enabled
            else f"Desativado ({obs.reason})"
        )
        st.markdown(f"- **LangSmith:** {obs_label}")

        values = getattr(snapshot, "values", None) or {}
        st.markdown(f"- **Agente ativo:** `{values.get('active_agent', 'triage')}`")
        st.markdown(f"- **Etapa triagem:** `{values.get('triage_step', 'greet')}`")
        st.markdown(f"- **Autenticado:** `{'Sim' if values.get('authenticated') else 'Não'}`")
        st.markdown(f"- **Tentativas auth:** `{values.get('auth_attempts', 0)}/3`")
        st.markdown(
            f"- **Breakpoint:** `{'Pausado (interrupt)' if _has_pending_interrupt(snapshot) else 'Livre'}`"
        )
        st.markdown(f"- **Sessão encerrada:** `{'Sim' if values.get('session_ended') else 'Não'}`")
        if values.get("end_reason"):
            st.markdown(f"- **Motivo do encerramento:** `{values.get('end_reason')}`")
        if values.get("pending_limit_request") is not None:
            st.markdown(f"- **Pedido de limite pendente:** `R$ {values.get('pending_limit_request')}`")

        client_data = values.get("client_data")
        if isinstance(client_data, dict):
            st.markdown(
                f"- **Cliente:** {client_data.get('nome')} "
                f"| Limite: `R$ {client_data.get('limite_atual', 0):.2f}` "
                f"| Score: `{client_data.get('score_credito', 0)}`"
            )

        st.divider()
        st.subheader("Base CSV (ao vivo)")
        for filename in (
            "clientes.csv",
            "score_limite.csv",
            "solicitacoes_aumento_limite.csv",
        ):
            with st.expander(f"data/{filename}", expanded=False):
                try:
                    rows = read_csv_rows(settings.data_path / filename)
                    if rows:
                        st.dataframe(rows, use_container_width=True, hide_index=True)
                    else:
                        st.caption("Nenhum registro ainda.")
                except Exception as exc:
                    st.error(f"Erro ao ler {filename}: {exc}")


def main() -> None:
    """Sobe a página, envia cada texto ao grafo e redesenha o chat com a resposta."""
    st.set_page_config(
        page_title="Banco Ágil — Atendimento Inteligente",
        layout="wide",
    )

    settings = get_settings()
    try:
        provider = resolve_llm_provider(settings)
    except LLMConfigurationError as exc:
        st.error(str(exc))
        return

    bundle = _get_checkpointer_bundle()

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "initialized_threads" not in st.session_state:
        st.session_state.initialized_threads = set()

    graph = _get_compiled_graph(provider)
    thread_id: str = st.session_state.thread_id

    base_config = build_run_config(
        thread_id=thread_id,
        provider=provider,
        active_agent="triage",
        source="streamlit",
        settings=settings,
    )

    history_snapshot = graph.get_state(base_config)
    fresh_replies: list[str] = []
    _render_sidebar(settings, bundle, history_snapshot, provider)

    st.title("Banco Ágil — Atendimento Digital")
    st.caption("Consulte seu limite de crédito, solicite aumentos ou verifique cotações de moedas.")

    # Inicializa a saudacao automaticamente em novas sessoes
    if thread_id not in st.session_state.initialized_threads and not getattr(
        history_snapshot, "values", None
    ):
        try:
            init_config = build_run_config(
                thread_id=thread_id,
                provider=provider,
                active_agent="triage",
                source="streamlit",
                settings=settings,
            )
            graph.invoke(create_initial_state(), config=init_config)
            st.session_state.initialized_threads.add(thread_id)
            fresh_replies = _new_assistant_texts(history_snapshot, graph.get_state(init_config))
        except LLMConfigurationError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            logger.error("Erro ao iniciar sessao %s: %s", thread_id, exc)
            st.error("Não foi possível iniciar o atendimento no momento. Tente novamente.")
            return

    for role, content in _extract_visible_messages(history_snapshot):
        with st.chat_message(role):
            st.markdown(content)

    if fresh_replies:
        _stream_assistant_replies(fresh_replies)
        st.rerun()

    snapshot = history_snapshot

    values = getattr(snapshot, "values", None) or {}
    session_ended = bool(values.get("session_ended", False))

    if session_ended:
        st.info(
            "Este atendimento foi encerrado. Clique em **Iniciar Novo Atendimento** "
            "na barra lateral para começar novamente."
        )

    prompt = st.chat_input(
        "Digite sua mensagem para o Banco Ágil...",
        disabled=session_ended,
    )

    if prompt:
        active_agent = str(values.get("active_agent", "triage"))
        run_config = build_run_config(
            thread_id=thread_id,
            provider=provider,
            active_agent=active_agent,
            source="streamlit",
            settings=settings,
        )
        with st.chat_message("user"):
            st.markdown(prompt)
        try:
            if _has_pending_interrupt(snapshot):
                graph.invoke(Command(resume=prompt), config=run_config)
            else:
                graph.invoke({"messages": [HumanMessage(content=prompt)]}, config=run_config)
            replies = _new_assistant_texts(snapshot, graph.get_state(run_config))
            _stream_assistant_replies(replies)
            st.rerun()
        except LLMConfigurationError as exc:
            st.error(str(exc))
        except Exception as exc:
            logger.error("Erro durante turno da sessao %s: %s", thread_id, exc)
            st.error(
                "Ocorreu uma instabilidade ao processar sua mensagem. "
                "Tente novamente ou verifique as configurações no painel lateral."
            )


if __name__ == "__main__":
    main()
