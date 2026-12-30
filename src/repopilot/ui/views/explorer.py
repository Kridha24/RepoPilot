"""Repository Explorer view: diagrams, searchable file browser, code preview, and issues."""

from __future__ import annotations

from typing import Any

import streamlit as st

from repopilot.ui.client import ApiClientError, fetch_indexed_file_content_api
from repopilot.ui.diagrams import build_architecture_svg, build_flow_svg
from repopilot.ui.views.shared import sync_rag_status_and_files, trigger_repository_index


def render_explorer_view() -> None:
    """Render interactive diagrams, searchable file/module browser, code preview, and issues."""
    overview: dict[str, Any] | None = st.session_state.get("repo_overview")
    rag_status: dict[str, Any] | None = st.session_state.get("rag_status")
    rag_files: dict[str, Any] | None = st.session_state.get("rag_files")

    if overview is None and rag_files is None:
        st.info(
            "Analyze a repository from the Dashboard first to explore its architecture and files."
        )
        if st.button("Go to Dashboard", type="primary", key="exp_go_dash"):
            st.session_state["ui_page"] = "Dashboard"
            st.rerun()
        return

    theme_mode = str(st.session_state.get("ui_theme", "light"))
    st.markdown("## Repository Explorer")

    if overview is not None:
        tab_map, tab_flow, tab_mods = st.tabs(
            ["Architecture Map", "Data Flow", "Modules & Symbols"]
        )
        with tab_map:
            svg = build_architecture_svg(overview, theme_mode=theme_mode)
            st.markdown(f'<div class="rp-diagram-scroll">{svg}</div>', unsafe_allow_html=True)
            with st.expander("Mermaid & accessible text diagram fallback"):
                st.code(str(overview.get("mermaid_architecture", "")), language="mermaid")
        with tab_flow:
            flow_svg = build_flow_svg(overview, theme_mode=theme_mode)
            st.markdown(f'<div class="rp-diagram-scroll">{flow_svg}</div>', unsafe_allow_html=True)
            with st.expander("Mermaid flowchart source"):
                st.code(str(overview.get("mermaid_flowchart", "")), language="mermaid")
        with tab_mods:
            modules = overview.get("modules") or []
            if modules:
                rows = [
                    {
                        "file_path": m["file_path"],
                        "lines": m["line_count"],
                        "classes": ", ".join(m.get("classes") or []),
                        "functions": ", ".join(m.get("functions") or []),
                        "internal_imports": ", ".join(m.get("internal_imports") or []),
                        "external_imports": ", ".join(m.get("external_imports") or []),
                    }
                    for m in modules
                ]
                st.dataframe(rows, use_container_width=True)
            else:
                st.info("No Python modules detected in this repository.")

    st.divider()
    st.subheader("Searchable File Explorer & Code Preview")

    file_search = (
        st.text_input(
            "Filter files or symbols",
            placeholder="e.g. routes.py, security, auth...",
            key="exp_file_filter",
        )
        .strip()
        .lower()
    )

    indexed_ready = rag_status is not None and rag_status.get("status") == "ready"
    indexed_files_list: list[dict[str, Any]] = list((rag_files or {}).get("files") or [])

    if indexed_ready and indexed_files_list:
        filtered = [
            f
            for f in indexed_files_list
            if not file_search
            or file_search in str(f.get("file_path", "")).lower()
            or any(
                file_search in str(sym.get("symbol_name", "")).lower()
                for sym in (f.get("symbols") or [])
            )
        ]
        if not filtered:
            st.info("No indexed files matched your filter.")
        else:
            file_paths = [str(f["file_path"]) for f in filtered]
            selected_file = st.selectbox("Select indexed file", file_paths, key="exp_sel_file")
            selected_meta = next(f for f in filtered if f["file_path"] == selected_file)
            st.caption(
                f"Chunks: {selected_meta.get('chunk_count', 0)} · "
                f"Tokens: {selected_meta.get('total_tokens', 0)}"
            )
            if selected_meta.get("symbols"):
                st.dataframe(selected_meta["symbols"], use_container_width=True)

            try:
                preview = fetch_indexed_file_content_api(
                    str(st.session_state["api_base_url"]),
                    str(st.session_state["rag_repo_id"]),
                    selected_file,
                    api_key=str(st.session_state.get("api_key", "")) or None,
                )
                st.caption(
                    f"Indexed span: L{preview.get('start_line', 1)}–L{preview.get('end_line', 1)}"
                )
                st.code(str(preview.get("content", "")), language="python")
            except ApiClientError as exc:
                st.warning(f"Code preview unavailable: {exc}")
    elif overview is not None:
        modules = list(overview.get("modules") or [])
        filtered_mods = [
            m
            for m in modules
            if not file_search
            or file_search in str(m.get("file_path", "")).lower()
            or any(file_search in str(s).lower() for s in (m.get("functions") or []))
            or any(file_search in str(s).lower() for s in (m.get("classes") or []))
        ]
        if not filtered_mods:
            st.info("No Python modules matched your filter.")
        else:
            paths = [str(m["file_path"]) for m in filtered_mods]
            sel = st.selectbox("Select explored Python module", paths, key="exp_sel_mod")
            mod_meta = next(m for m in filtered_mods if m["file_path"] == sel)
            c1, c2, c3 = st.columns(3)
            c1.metric("Lines", int(mod_meta.get("line_count", 0)))
            c2.metric("Classes", len(mod_meta.get("classes") or []))
            c3.metric("Functions", len(mod_meta.get("functions") or []))
            st.write("**Classes:**", ", ".join(mod_meta.get("classes") or []) or "None")
            st.write("**Functions:**", ", ".join(mod_meta.get("functions") or []) or "None")
            st.write(
                "**Internal imports:**",
                ", ".join(mod_meta.get("internal_imports") or []) or "None",
            )
            st.write(
                "**External imports:**",
                ", ".join(mod_meta.get("external_imports") or []) or "None",
            )
            st.info(
                "This repository is explored statically, not yet RAG-indexed. "
                "Index it to unlock syntax-highlighted code previews and RAG Q&A."
            )
            if st.button("Index repository now", type="primary", key="exp_trigger_index"):
                try:
                    if trigger_repository_index():
                        sync_rag_status_and_files()
                        st.rerun()
                except ApiClientError as exc:
                    st.error(str(exc))

    if overview is not None:
        st.divider()
        st.subheader("Open GitHub Issues")
        if overview.get("issues_error"):
            st.warning(f"Could not load GitHub issues: {overview['issues_error']}")
        issues = list(overview.get("open_issues") or [])
        issue_filter = (
            st.text_input(
                "Filter issues by title, #number, or label",
                key="exp_issue_filter",
            )
            .strip()
            .lower()
        )
        visible_issues = [
            item
            for item in issues
            if not issue_filter
            or issue_filter in str(item.get("title", "")).lower()
            or issue_filter in f"#{item.get('number', '')}"
            or any(issue_filter in str(lbl).lower() for lbl in (item.get("labels") or []))
        ]
        if not visible_issues:
            st.info("No matching open GitHub issues.")
        else:
            commit_sha = str(overview.get("commit_sha", ""))
            for item in visible_issues:
                with st.container(border=True, key=f"exp_issue_{item['number']}"):
                    col_i, col_b = st.columns([4.5, 1])
                    labels = ", ".join(item.get("labels") or [])
                    badge = f" · `{labels}`" if labels else ""
                    col_i.markdown(f"**#{item['number']}: {item['title']}**{badge}")
                    if item.get("body_preview"):
                        col_i.caption(str(item["body_preview"]))
                    if col_b.button("Investigate", key=f"exp_inv_{item['number']}"):
                        st.session_state["selected_issue_url"] = item["url"]
                        st.session_state["selected_issue_commit"] = commit_sha
                        st.session_state["ui_page"] = "Issue Investigator"
                        st.rerun()
