"""Streamlit view renderers implementing Section 12 (12.1, 12.2, 12.3),
Section 13 ("How this answer was produced"), and Section 14 (difficult cases).
"""

from __future__ import annotations

import html
from queue import Empty
from typing import Any

import pandas as pd
import streamlit as st

from ui.data_loader import (
    ChunkRecord,
    get_admin_stats,
    get_available_industries,
    get_available_versions,
    get_ocr_review_rows,
    locate_original_file,
    save_uploaded_files,
)
from ui.jobs import RequestJob
from ui.document_catalog import read_catalog, document_label
from ui.rag_adapter import CustomRAGHandler, ask_rag_backend

DEFAULT_DOC_TYPES = ["PDF", "Images"]
DEFAULT_DATE_VERSION = "Current documents"


def init_state() -> None:
    defaults: dict[str, Any] = {
        "view": "qa",  # "qa" | "source" | "admin"
        "filter_industry": "All industries",
        "filter_document": None,
        "retrieval_policy": "BM25 + rerank",
        "filter_pdf": True,
        "filter_images": True,
        "filter_version": DEFAULT_DATE_VERSION,
        "question_input": "",
        "last_response": None,
        "active_source": None,
        "history": [],
        "show_help": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _clear_filters() -> None:
    st.session_state["filter_industry"] = "All industries"
    st.session_state["filter_document"] = None
    st.session_state["filter_pdf"] = True
    st.session_state["filter_images"] = True
    st.session_state["filter_version"] = DEFAULT_DATE_VERSION


def _open_source(citation: dict[str, Any]) -> None:
    st.session_state["active_source"] = citation
    st.session_state["view"] = "source"


def _back_to_answer() -> None:
    st.session_state["view"] = "qa"


def _set_view(view_name: str) -> None:
    st.session_state["view"] = view_name


def _toggle_help() -> None:
    st.session_state["show_help"] = not st.session_state["show_help"]


def _current_filters() -> dict[str, Any]:
    doc_types: list[str] = []
    if st.session_state.get("filter_pdf", True):
        doc_types.append("PDF")
    if st.session_state.get("filter_images", True):
        doc_types.append("Images")
    return {
        "industry": st.session_state.get("filter_industry", "All industries"),
        "document_id": st.session_state.get("filter_document"),
        "retrieval_policy": st.session_state.get("retrieval_policy", "BM25 + rerank"),
        "doc_types": doc_types or DEFAULT_DOC_TYPES,
        "date_version": st.session_state.get("filter_version", DEFAULT_DATE_VERSION),
    }


def render_theme() -> None:
    st.markdown("""
    <style>
    .stApp {background: #f6f8fc; color: #18243b;}
    [data-testid="stSidebar"] {background: #eaf0fa; border-right: 1px solid #d8e2f2;}
    [data-testid="stMainBlockContainer"] {max-width: 1180px; padding-top: 2rem;}
    [data-testid="stVerticalBlockBorderWrapper"] {
      border-color: #dce4f0 !important; border-radius: 16px !important;
      background: #ffffff;
    }
    .stButton button, .stFormSubmitButton button {border-radius: 10px; font-weight: 600;}
    .knowledge-hero {
      padding: 26px 30px; border-radius: 20px; margin-bottom: 12px;
      background: linear-gradient(115deg, #17315b, #315e9c 70%, #347e94);
      color: white; box-shadow: 0 8px 24px #17315b20;
    }
    .knowledge-hero .eyebrow {font-size: 11px; font-weight: 700; letter-spacing: .17em; color: #c8e5ff;}
    .knowledge-hero h1 {font-size: 32px; line-height: 1.2; margin: 8px 0; color: white;}
    .knowledge-hero p {font-size: 15px; margin: 0; color: #e2ecfb;}
    </style>
    """, unsafe_allow_html=True)


@st.fragment(run_every=0.5)
def _request_progress() -> None:
    job = st.session_state.get("request_job")
    if not job:
        return
    while True:
        try:
            kind, value = job.events.get_nowait()
        except Empty:
            break
        if kind == "step":
            st.session_state["request_step"] = value
        elif kind == "done":
            st.session_state["last_response"] = value
            st.session_state["history"].append(value)
            del st.session_state["request_job"]
            st.rerun()
        elif kind == "error":
            st.session_state["request_error"] = value
            del st.session_state["request_job"]
            st.rerun()
    with st.container(border=True):
        st.markdown("#### Request in progress")
        st.info(st.session_state.get("request_step", "Starting request"))
        if st.button("Stop request", type="secondary", key="stop_request"):
            job.stop()
            del st.session_state["request_job"]
            st.session_state["request_notice"] = "Request stopped. Any response will be discarded."
            st.rerun()
        st.caption("An in-flight model request may take time to stop on the provider.")


def render_header() -> None:
    st.markdown(
        '<div class="knowledge-hero"><div class="eyebrow">KNOWLEDGE WORKSPACE</div>'
        '<h1>Enterprise Knowledge Assistant</h1>'
        '<p>Explore your documents with cited, focused answers.</p></div>',
        unsafe_allow_html=True,
    )
    left, mid, right = st.columns([6, 2.5, 1.5], vertical_alignment="center")
    with left:
        st.markdown("#### Workspace")
    with mid:
        nav_cols = st.columns(2)
        with nav_cols[0]:
            qa_type = "primary" if st.session_state["view"] in ("qa", "source") else "secondary"
            st.button("Q&A", key="nav_qa", use_container_width=True, type=qa_type, on_click=_set_view, args=("qa",))
        with nav_cols[1]:
            adm_type = "primary" if st.session_state["view"] == "admin" else "secondary"
            st.button("Admin", key="nav_admin", use_container_width=True, type=adm_type, on_click=_set_view, args=("admin",))
    with right:
        st.button("User / Help", key="btn_help", use_container_width=True, on_click=_toggle_help)

    if st.session_state["show_help"]:
        with st.container(border=True):
            st.markdown(
                "**How to use this assistant**\n"
                "1. Pick an **Industry**, **Document type**, and **Date / version** in the left **Knowledge Filters** panel.\n"
                "2. Enter your question and click **Ask**.\n"
                "3. Review the grounded answer and click **View source** on any citation to inspect the original passage and PDF.\n"
                "4. Expand **How this answer was produced** to check routing, model tier, latency, tokens, and evidence status.\n"
                "5. Open **Admin** to upload files, review OCR-flagged items, and monitor real ingestion & index counts."
            )
    st.divider()


def render_sidebar(chunks: list[ChunkRecord]) -> None:
    industries = ["All industries"] + get_available_industries(chunks)
    versions = [DEFAULT_DATE_VERSION, "All versions"] + get_available_versions(chunks)

    if st.session_state["filter_industry"] not in industries:
        st.session_state["filter_industry"] = "All industries"
    if st.session_state["filter_version"] not in versions:
        st.session_state["filter_version"] = DEFAULT_DATE_VERSION

    with st.sidebar:
        with st.expander("Settings", expanded=True):
            st.radio(
                "Agent mode",
                ["Offline", "Online"],
                key="agent_mode",
                help="Online sends the question and retrieved passages to OpenAI. Offline uses local Ollama.",
            )
            st.selectbox(
                "Retrieval strategy",
                ["BM25 + rerank", "BM25 (fast)", "Evidence-aware (experimental)"],
                key="retrieval_policy",
                help="The local reranker improves ordering of candidate passages.",
            )
            if st.session_state["agent_mode"] == "Online":
                st.caption("OpenAI API usage may incur charges.")
            else:
                st.caption("Uses the local Ollama model and cached embedding model.")

        st.markdown("#### KNOWLEDGE FILTERS")

        st.selectbox(
            "Industry",
            options=industries,
            key="filter_industry",
        )

        catalog = read_catalog()
        documents = {c.document_id: c.filename for c in chunks
                     if st.session_state["filter_industry"] == "All industries"
                     or c.industry == st.session_state["filter_industry"]}
        if st.session_state.get("filter_document") not in documents:
            st.session_state["filter_document"] = None
        st.selectbox(
            "Document",
            options=[None] + sorted(documents, key=lambda d: document_label(d, documents[d], catalog)),
            format_func=lambda d: "All documents" if d is None else document_label(d, documents[d], catalog),
            key="filter_document",
            help="Choose a document when the question refers to a specific company.",
        )

        st.markdown("**Document type**")
        tcol1, tcol2 = st.columns(2)
        with tcol1:
            st.checkbox("PDF", key="filter_pdf")
        with tcol2:
            st.checkbox("Images", key="filter_images")

        st.selectbox(
            "Date / version",
            options=versions,
            key="filter_version",
        )

        st.button("Clear filters", key="btn_clear_filters", use_container_width=True, on_click=_clear_filters)

        st.divider()
        st.caption(
            f"Loaded corpus: **{len({c.document_id for c in chunks})}** document(s) · "
            f"**{len(chunks):,}** chunk(s)"
        )

        if st.session_state["history"]:
            st.markdown("##### Recent questions")
            for idx, item in enumerate(reversed(st.session_state["history"][-5:])):
                short_q = item["question"][:42] + ("…" if len(item["question"]) > 42 else "")
                if st.button(short_q, key=f"hist_{idx}", use_container_width=True):
                    st.session_state["last_response"] = item
                    st.session_state["question_input"] = item["question"]
                    st.session_state["view"] = "qa"
                    st.rerun()


def render_qa_view(
    chunks: list[ChunkRecord],
    custom_handler: CustomRAGHandler | None = None,
) -> None:
    if not chunks and custom_handler is None:
        st.warning(
            "No processed chunk JSON files were found under `data/processed/chunk_clean_json/` "
            "or `data/processed/chunks.jsonl`. Open the **Admin** tab to inspect your corpus or upload files."
        )

    with st.form("ask_form", clear_on_submit=False):
        question = st.text_area(
            "Ask your question",
            value=st.session_state.get("question_input", ""),
            placeholder="e.g. What were total revenue and net income in 2022 compared to 2021?",
            height=90,
        )
        col_spacer, col_btn = st.columns([5, 1.5])
        with col_spacer:
            filters = _current_filters()
            st.caption(
                f"Scope: **{filters['industry']}** · "
                f"Types: **{', '.join(filters['doc_types'])}** · "
                f"Version: **{filters['date_version']}**"
            )
        with col_btn:
            submitted = st.form_submit_button("Ask", type="primary", use_container_width=True, disabled=bool(st.session_state.get("request_job")))

    if submitted:
        cleaned_q = question.strip()
        if not cleaned_q:
            st.warning("Please enter a question before clicking **Ask**.")
        else:
            st.session_state["question_input"] = cleaned_q
            if custom_handler is None:
                st.error("The agent is not configured.")
                return
            mode = st.session_state.get("agent_mode", "Offline")
            st.session_state["request_job"] = RequestJob(cleaned_q, _current_filters(), mode)
            st.session_state["request_step"] = "Searching ChromaDB"
            st.session_state.pop("request_error", None)
            st.session_state.pop("request_notice", None)
            st.rerun()

    if st.session_state.get("request_job"):
        _request_progress()
        return
    if st.session_state.get("request_error"):
        st.error(st.session_state.pop("request_error"))
    if st.session_state.get("request_notice"):
        st.info(st.session_state.pop("request_notice"))

    response = st.session_state.get("last_response")
    if not response:
        st.info("Enter a question above and click **Ask** to query the knowledge base.")
        return

    # Section 14 difficult-case notices
    for case in response.get("difficult_cases", []):
        ctype = case.get("type", "")
        msg = case.get("message", "")
        if ctype in ("no_evidence", "conflict"):
            st.warning(msg)
        elif ctype in ("ocr_uncertain", "outdated_policy"):
            st.warning(f"⚠️ {msg}")
        else:
            st.info(msg)

    # ANSWER panel (Section 12.1)
    with st.container(border=True):
        st.markdown("#### Answer")
        st.markdown(response.get("answer", ""))

    # SOURCES panel (Section 12.1)
    citations = response.get("citations", [])
    with st.container(border=True):
        st.markdown("#### Source passages")
        if not citations:
            st.caption("No supporting sources were returned for this query.")
        else:
            for idx, cit in enumerate(citations, start=1):
                scol1, scol2 = st.columns([4.5, 1.5], vertical_alignment="center")
                with scol1:
                    badge_parts = [f"Industry: {cit.get('industry', 'N/A')}"]
                    if cit.get("ocr_uncertain"):
                        badge_parts.append("⚠️ OCR review")
                    if cit.get("document_status") == "superseded":
                        badge_parts.append("Superseded")
                    st.markdown(
                        f"**{idx}. {cit.get('filename', 'Unknown file')} • Page {cit.get('page', 'N/A')}**\n\n"
                        f"{cit.get('section', 'Untitled section')}  \n"
                        f"<span style='opacity:0.75;font-size:0.85em;'>{html.escape(' | '.join(badge_parts))}</span>",
                        unsafe_allow_html=True,
                    )
                with scol2:
                    st.button(
                        "View source",
                        key=f"view_src_{idx}_{cit.get('chunk_id', idx)}",
                        use_container_width=True,
                        on_click=_open_source,
                        args=(cit,),
                    )

    # HOW THIS ANSWER WAS PRODUCED (Section 12.1 + Section 13 table)
    latency_sec = response.get("latency_ms", 0) / 1000.0
    summary_line = (
        f"HOW THIS ANSWER WAS PRODUCED  ·  "
        f"Route: {response.get('retrieval_route', 'N/A')} | "
        f"Model: {response.get('model_tier', 'N/A')} | "
        f"Retrieved: {response.get('retrieved_count', 0)} chunks | "
        f"Time: {latency_sec:.2f} sec | "
        f"Evidence: {response.get('evidence_status', 'N/A')}"
    )
    with st.expander(summary_line, expanded=False):
        trace_rows = [
            {"Field": "Industry scope", "Value": response.get("industry_scope", "N/A")},
            {"Field": "Complexity", "Value": response.get("complexity", "N/A")},
            {"Field": "Complexity score", "Value": str(response.get("complexity_score", "N/A"))},
            {"Field": "Keyword coverage", "Value": str(response.get("lexical_coverage", "N/A"))},
            {"Field": "Routing reasons", "Value": ", ".join(response.get("routing_reasons", []))},
            {"Field": "Search queries", "Value": str(len(response.get("retrieval_queries", [])))},
            {"Field": "Retrieval route", "Value": response.get("retrieval_route", "N/A")},
            {"Field": "Evidence", "Value": response.get("evidence_status", "N/A")},
            {"Field": "Sources", "Value": response.get("sources_summary", "N/A")},
            {"Field": "Model tier", "Value": response.get("model_tier", "N/A")},
            {"Field": "Latency", "Value": f"{latency_sec:.2f} seconds ({response.get('latency_ms', 0)} ms)"},
            {
                "Field": "Token usage",
                "Value": f"Input {response.get('input_tokens', 0):,} / Output {response.get('output_tokens', 0):,}",
            },
            {
                "Field": "Agent iterations",
                "Value": f"{response.get('agent_iterations', 1)} of maximum {response.get('max_iterations', 3)}",
            },
        ]
        st.dataframe(pd.DataFrame(trace_rows), hide_index=True, use_container_width=True)
        if response.get("backend_mode") == "local_lexical_preview":
            st.caption(
                "Note: Currently running the built-in local lexical preview retriever. "
                "Connect your ChromaDB + BM25 + LangGraph + Ollama backend via `custom_handler` in `app.py`."
            )


def render_source_viewer() -> None:
    """Section 12.2 Source viewer screen."""
    source = st.session_state.get("active_source")
    if not source:
        st.info("No source selected yet. Click **View source** on any citation from the Q&A screen.")
        st.button("Back to answer", on_click=_back_to_answer)
        return

    filename = source.get("filename", "Unknown file")
    industry = source.get("industry", "N/A")
    page = source.get("page", "N/A")
    version = source.get("version", "unknown")
    section = source.get("section", "Untitled section")
    chunk_id = source.get("chunk_id", "N/A")

    with st.container(border=True):
        st.markdown(f"#### SOURCE: `{filename}`")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Industry", industry)
        m2.metric("Page", page)
        m3.metric("Version", version)
        m4.metric("Chunk ID", chunk_id)

        if source.get("ocr_uncertain"):
            st.warning("⚠️ OCR quality flagged for review. Cross-check figures and identifiers against the original file.")
        if source.get("document_status") == "superseded":
            st.warning("This document version is marked as superseded.")

        st.divider()
        st.markdown(f"**Section:** {section}")
        st.text_area(
            "Original extracted passage (verbatim)",
            value=source.get("chunk_text", ""),
            height=360,
            disabled=True,
        )

        st.divider()
        original_path = locate_original_file(filename, industry)
        b1, b2, _ = st.columns([2, 2, 3])
        with b1:
            if original_path and original_path.exists():
                mime = "application/pdf" if original_path.suffix.lower() == ".pdf" else "application/octet-stream"
                st.download_button(
                    label="Open original PDF",
                    data=original_path.read_bytes(),
                    file_name=original_path.name,
                    mime=mime,
                    use_container_width=True,
                )
            else:
                st.button(
                    "Open original PDF",
                    disabled=True,
                    use_container_width=True,
                    help="Original file was not found under data/raw/.",
                )
        with b2:
            st.button("Back to answer", key="btn_back_answer", type="primary", use_container_width=True, on_click=_back_to_answer)

        if not (original_path and original_path.exists()):
            st.caption(
                f"Tip: Place `{filename}` under `data/raw/{industry}/` to enable direct PDF download here."
            )


def render_admin_dashboard(chunks: list[ChunkRecord]) -> None:
    """Section 12.3 Admin / ingestion dashboard with real disk-derived counts."""
    stats = get_admin_stats(chunks)

    st.markdown("#### DATASET ADMIN")

    if stats["rows"]:
        df = pd.DataFrame(stats["rows"])
        st.dataframe(df, hide_index=True, use_container_width=True)
    else:
        st.info("No dataset files or processed chunks found yet. Use **Upload files** below to add documents.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Corpus version", stats["corpus_version"])
    k2.metric("Last indexed", stats["last_indexed"])
    k3.metric("Failed files", stats["failed_files"])
    k4.metric("Needs review", stats["needs_review"])

    st.caption(
        f"Live counts calculated from disk records · "
        f"Inventory CSV: {'found' if stats['has_inventory_csv'] else 'not found'} · "
        f"ChromaDB index: {'found' if stats['has_vector_index'] else 'not found'} · "
        f"BM25 index: {'found' if stats['has_bm25_index'] else 'not found'}"
    )

    st.divider()
    tab_upload, tab_extract, tab_ocr, tab_index = st.tabs(
        ["Upload files", "Run extraction", "Review OCR", "Build index"]
    )

    with tab_upload:
        industries = get_available_industries(chunks) or ["Energy"]
        target_ind = st.selectbox("Target industry folder", options=industries + ["+ New industry..."], key="upload_ind_sel")
        if target_ind == "+ New industry...":
            target_ind = st.text_input("New industry name", key="upload_ind_new")
        uploaded = st.file_uploader(
            "Upload PDFs or supporting images",
            type=["pdf", "png", "jpg", "jpeg", "webp", "tif", "tiff"],
            accept_multiple_files=True,
        )
        if st.button("Save uploaded files", type="primary", disabled=not (uploaded and target_ind.strip())):
            saved_paths = save_uploaded_files(uploaded, target_ind)
            st.success(f"Saved {len(saved_paths)} file(s) to `data/raw/{target_ind.strip()}/`.")
            st.cache_data.clear()

    with tab_extract:
        st.write(
            "Trigger your PDF extraction & OCR pipeline here (writes `extracted_json/`, "
            "`cleaned_pages.jsonl`, and `chunks.jsonl` without overwriting raw files)."
        )
        if st.button("Run extraction", key="btn_run_extract"):
            st.info(
                "No extraction runner is wired yet. Connect your ingestion entrypoint "
                "inside `render_admin_dashboard()` in `ui/views.py`."
            )

    with tab_ocr:
        ocr_rows = get_ocr_review_rows()
        if ocr_rows:
            st.dataframe(pd.DataFrame(ocr_rows), hide_index=True, use_container_width=True)
        else:
            flagged_chunks = [
                {
                    "chunk_id": c.chunk_id,
                    "industry": c.industry,
                    "filename": c.filename,
                    "page": c.page_label,
                    "section": c.section_title,
                }
                for c in chunks
                if c.ocr_uncertain
            ]
            if flagged_chunks:
                st.dataframe(pd.DataFrame(flagged_chunks), hide_index=True, use_container_width=True)
            else:
                st.success("No files or chunks are currently flagged for OCR review.")

    with tab_index:
        st.write(
            "Build or refresh the ChromaDB vector index and BM25 keyword index from "
            "processed chunks and record `data/indexes/index_manifest.json`."
        )
        if st.button("Build index", key="btn_build_index"):
            st.info(
                "No index builder is wired yet. Connect your embedding + BM25 build script "
                "inside `render_admin_dashboard()` in `ui/views.py`."
            )
