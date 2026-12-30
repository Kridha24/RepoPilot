"""Ask RepoPilot AI Chat view wired cleanly to Phase 1 RepositoryRAGService."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from repopilot.ui.client import (
    ApiClientError,
    chat_repository_api,
    list_repository_conversations_api,
)
from repopilot.ui.views.shared import (
    render_markdown_with_code_blocks,
    sync_rag_status_and_files,
    trigger_repository_index,
)

DEFAULT_SUGGESTED_QUESTIONS: tuple[str, ...] = (
    "How does authentication work?",
    "How does rate limiting work?",
    "How does hybrid retrieval work?",
    "How is token usage calculated?",
)


def _send_chat_question(
    *,
    repo_id: str,
    question: str,
    mode: str,
    use_rerank: bool,
    language: str,
) -> None:
    cleaned = question.strip()
    if not cleaned:
        return

    api_url = str(st.session_state["api_base_url"])
    api_key = str(st.session_state.get("api_key", "")) or None
    conv_id = st.session_state.get("rag_conversation_id")

    st.session_state["chat_history"].append({"role": "user", "content": cleaned})
    try:
        with st.spinner("Retrieving relevant code chunks and generating grounded answer..."):
            resp = chat_repository_api(
                api_url,
                repo_id,
                cleaned,
                conversation_id=conv_id,
                mode=mode,
                use_rerank=use_rerank,
                language=language,
                api_key=api_key,
            )
        st.session_state["rag_conversation_id"] = resp.get("conversation_id")
        st.session_state["chat_history"].append(
            {
                "role": "assistant",
                "content": str(resp.get("answer", "")),
                "citations": list(resp.get("citations") or []),
                "rejected_citations_count": int(resp.get("rejected_citations_count", 0)),
                "insufficient_evidence": bool(resp.get("insufficient_evidence", False)),
                "metrics": dict(resp.get("metrics") or {}),
                "commit_sha": str(resp.get("commit_sha", "")),
            }
        )
    except ApiClientError as exc:
        st.session_state["chat_history"].append(
            {
                "role": "assistant",
                "content": "",
                "error": str(exc),
            }
        )


def render_chat_view() -> None:
    """Render conversational RAG Q&A with citations, metrics, and honest error/index states."""
    st.markdown("## Ask RepoPilot")

    repo_id = str(st.session_state.get("rag_repo_id", "")).strip()
    rag_status: dict[str, Any] | None = st.session_state.get("rag_status")
    active_url = str(st.session_state.get("active_repo_url", "")).strip()

    if not active_url and not repo_id:
        st.info("Open and index a repository from the Dashboard before asking questions.")
        if st.button("Go to Dashboard", type="primary", key="chat_go_dash"):
            st.session_state["ui_page"] = "Dashboard"
            st.rerun()
        return

    status_val = str((rag_status or {}).get("status", "not_indexed"))
    if not repo_id or status_val != "ready":
        if status_val in {"queued", "indexing"}:
            st.warning(
                f"Repository indexing is currently `{status_val}`. Refresh status to continue."
            )
            if st.button("Refresh status", key="chat_refresh_idx"):
                try:
                    sync_rag_status_and_files()
                    st.rerun()
                except ApiClientError as exc:
                    st.error(str(exc))
        else:
            st.info(
                "This repository has not completed vector/AST indexing yet. "
                "Index it first so RepoPilot can cite exact files and line numbers."
            )
            if st.button("Index repository", type="primary", key="chat_trigger_index"):
                try:
                    if trigger_repository_index():
                        sync_rag_status_and_files()
                        st.rerun()
                except ApiClientError as exc:
                    st.error(str(exc))
        return

    commit_sha = str((rag_status or {}).get("commit_sha", ""))[:7]
    st.caption(
        f"Indexed commit `{commit_sha}` · "
        f"Chunks: {int((rag_status or {}).get('chunks_count', 0))} · "
        f"Embedder: `{rag_status.get('embedding_model', 'configured')}`"
    )

    c_mode, c_lang, c_rerank, c_hist, c_clear = st.columns([1.1, 1.1, 1, 1.3, 0.9])
    mode = c_mode.selectbox("Retrieval mode", ["hybrid", "vector", "keyword"], key="chat_mode")
    lang = c_lang.selectbox("Language", ["auto", "en", "hinglish"], key="chat_lang")
    use_rerank = c_rerank.checkbox("LLM rerank", value=False, key="chat_rerank")
    if c_hist.button("Load saved history", key="chat_load_hist", use_container_width=True):
        try:
            convs = list_repository_conversations_api(
                str(st.session_state["api_base_url"]),
                repo_id,
                api_key=str(st.session_state.get("api_key", "")) or None,
            )
            if convs:
                latest = convs[0]
                st.session_state["rag_conversation_id"] = latest.get("conversation_id")
                st.session_state["chat_history"] = list(latest.get("messages") or [])
                st.rerun()
            else:
                st.info("No saved conversations yet for this repository.")
        except ApiClientError as exc:
            st.error(str(exc))
    if c_clear.button("Clear", key="chat_clear", use_container_width=True):
        st.session_state["chat_history"] = []
        st.session_state["rag_conversation_id"] = None
        st.rerun()

    # Suggested questions row
    st.caption("Suggested questions")
    q_cols = st.columns(len(DEFAULT_SUGGESTED_QUESTIONS))
    for idx, sq in enumerate(DEFAULT_SUGGESTED_QUESTIONS):
        if q_cols[idx].button(sq, key=f"chat_suggest_{idx}", use_container_width=True):
            _send_chat_question(
                repo_id=repo_id,
                question=sq,
                mode=mode,
                use_rerank=use_rerank,
                language=lang,
            )
            st.rerun()

    history = list(st.session_state.get("chat_history") or [])
    if not history:
        with st.container(border=True, key="chat_empty_state"):
            st.markdown("### Ask a question about the indexed codebase")
            st.write(
                "Questions embed against the indexed commit without re-cloning or re-indexing, "
                "returning validated file paths and line numbers."
            )
    else:
        for turn in history:
            role = str(turn.get("role", "assistant"))
            with st.chat_message(role):
                if turn.get("error"):
                    st.error(str(turn["error"]))
                    continue

                render_markdown_with_code_blocks(str(turn.get("content", "")))

                if turn.get("insufficient_evidence"):
                    st.warning("Insufficient evidence in indexed snippets to fully answer.")

                cites = list(turn.get("citations") or [])
                if cites:
                    badges = "".join(
                        f'<span class="rp-citation">'
                        f"{html.escape(str(c.get('file_path', '')))}:"
                        f"L{int(c.get('start_line', 0))}-L{int(c.get('end_line', 0))}"
                        f" ({html.escape(str(c.get('symbol_name', 'code')))})"
                        f"</span>"
                        for c in cites
                    )
                    st.markdown(badges, unsafe_allow_html=True)

                rejected = int(turn.get("rejected_citations_count", 0))
                if rejected > 0:
                    st.caption(f"Filtered out {rejected} unverified citation(s).")

                metrics = dict(turn.get("metrics") or {})
                if metrics:
                    parts: list[str] = []
                    if "retrieval_latency_ms" in metrics:
                        parts.append(f"Retrieval: {metrics['retrieval_latency_ms']} ms")
                    if "llm_latency_ms" in metrics:
                        parts.append(f"LLM: {metrics['llm_latency_ms']} ms")
                    if "total_tokens" in metrics:
                        parts.append(f"Tokens: {metrics['total_tokens']}")
                    if "cache_hit_rate" in metrics:
                        parts.append(f"Cache hit: {metrics['cache_hit_rate']}")
                    if parts:
                        st.caption(" · ".join(parts))

    prompt = st.chat_input("Ask about modules, auth, retrieval, or bugs (English or Hinglish)…")
    if prompt:
        _send_chat_question(
            repo_id=repo_id,
            question=prompt,
            mode=mode,
            use_rerank=use_rerank,
            language=lang,
        )
        st.rerun()
