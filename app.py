"""Section 12 Streamlit UI — Adaptive Cost-Aware Agentic RAG.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from ui.agent import ask_agent
from ui.data_loader import load_all_chunks
from ui.views import (
    init_state,
    render_admin_dashboard,
    render_header,
    render_theme,
    render_qa_view,
    render_sidebar,
    render_source_viewer,
)

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _cached_chunks():
    return load_all_chunks()


def main() -> None:
    render_theme()
    init_state()
    chunks = _cached_chunks()

    render_sidebar(chunks)
    render_header()

    view = st.session_state.get("view", "qa")
    if view == "source":
        render_source_viewer()
    elif view == "admin":
        render_admin_dashboard(chunks)
    else:
        mode = st.session_state.get("agent_mode", "Offline")
        render_qa_view(chunks, custom_handler=lambda q, f: ask_agent(q, f, mode))


if __name__ == "__main__":
    main()
