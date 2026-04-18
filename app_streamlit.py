"""
app_streamlit.py
================
Main Streamlit demo UI for mini-HiQA.

Features
--------
- Upload PDF → auto-runs full HiQA pipeline
- Ask questions in a chat interface
- Shows LLM answer with page citations
- Displays retrieved source chunks (expandable, styled cards)
- Shows pipeline progress in real time
- Lets user pick Ollama model and number of results

Run:
    streamlit run app_streamlit.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

# ── Must be first Streamlit call ─────────────────────────────────────────────
import streamlit as st

st.set_page_config(
    page_title="mini-HiQA | PDF Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Project root on sys.path ─────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from app import ask, _pick_model, _get_ollama_models
from knowledge_client import KnowledgeClient


# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.chunk-card {
    background: #f8f9fa;
    border-left: 4px solid #4f8bf9;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    border-radius: 4px;
    font-size: 0.88rem;
    line-height: 1.5;
}
.chunk-meta {
    color: #555;
    font-size: 0.78rem;
    margin-bottom: 0.35rem;
}
.route-badge {
    background: #e3f2fd;
    color: #1565c0;
    padding: 1px 7px;
    border-radius: 10px;
    font-size: 0.72rem;
    margin-left: 4px;
}
.score-badge {
    background: #e8f5e9;
    color: #2e7d32;
    padding: 1px 7px;
    border-radius: 10px;
    font-size: 0.72rem;
    margin-left: 4px;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: render chunk cards  (defined BEFORE first use)
# ─────────────────────────────────────────────────────────────────────────────

def render_chunks(chunks: list[dict], show_scores: bool = False) -> None:
    """Render a list of retrieved chunk dicts as styled HTML cards."""
    for i, ch in enumerate(chunks, 1):
        page   = ch.get("page", "?")
        title  = ch.get("title", "untitled")
        path   = ch.get("path", title)
        text   = ch.get("text", "")
        score  = ch.get("_score", 0.0)
        routes = ch.get("_routes", "")
        ctype  = ch.get("type", "text")

        display_text = text[:500] + ("…" if len(text) > 500 else "")

        score_html = (
            f'<span class="score-badge">score&nbsp;{score:.3f}</span>'
            if show_scores else ""
        )
        route_parts = [r.strip() for r in routes.split(",") if r.strip()]
        route_html = "".join(
            f'<span class="route-badge">{r}</span>' for r in route_parts
        )

        st.markdown(
            f"""<div class="chunk-card">
  <div class="chunk-meta">
    <strong>[{i}]</strong>&nbsp; 📖&nbsp;Page&nbsp;{page}
    &nbsp;|&nbsp;<em>{path}</em>
    {score_html}{route_html}
    &nbsp;<code style="font-size:0.7rem;opacity:0.7">{ctype}</code>
  </div>
  <div>{display_text}</div>
</div>""",
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────

def _init_state() -> None:
    defaults: dict = {
        "client":        None,
        "pdf_name":      None,
        "pipeline_done": False,
        "chat_history":  [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")

    st.markdown("### 📤 Upload PDF")
    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"],
        label_visibility="collapsed",
    )

    st.markdown("### 🔍 Retrieval")
    top_k       = st.slider("Chunks to retrieve", 1, 10, 5)
    show_ctx    = st.checkbox("Show source chunks", value=True)
    show_scores = st.checkbox("Show retrieval scores", value=False)

    st.markdown("### 🤖 Local LLM (Ollama)")
    available_models = _get_ollama_models()
    if available_models:
        model_choice = st.selectbox("Model", available_models)
    else:
        st.warning(
            "⚠️ No Ollama models found.\n\n"
            "1. Install: https://ollama.com\n"
            "2. `ollama serve`\n"
            "3. `ollama pull mistral`"
        )
        model_choice = st.text_input("Model name (manual)", value="phi3")

    st.markdown("---")
    force_rebuild = st.checkbox("Force pipeline rebuild", value=False)

    if st.session_state.pipeline_done:
        if st.button("🗑️ Clear conversation"):
            st.session_state.chat_history = []
            st.rerun()

    st.markdown("---")
    st.markdown(
        "**mini-HiQA** · hierarchical RAG\n\n"
        "Semantic + BM25 + Hierarchy\n\n"
        "100 % local · zero API cost"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main header
# ─────────────────────────────────────────────────────────────────────────────
st.title("📄 mini-HiQA: Hierarchical PDF Chatbot")
st.caption(
    "HiQA-inspired pipeline · Hierarchy-aware chunks · "
    "Hybrid retrieval · Reranking · Local LLM"
)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline execution
# ─────────────────────────────────────────────────────────────────────────────
if uploaded_file is not None:

    pdf_changed = uploaded_file.name != st.session_state.pdf_name
    needs_build = pdf_changed or force_rebuild or not st.session_state.pipeline_done

    if needs_build:
        st.session_state.pipeline_done = False
        st.session_state.client        = None
        st.session_state.chat_history  = []

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name

        with st.status(
            f"⚙️ Processing **{uploaded_file.name}** …",
            expanded=True,
        ) as status_box:

            progress = st.progress(0)
            log_area = st.empty()
            log_buf: list[str] = []

            def _log(msg: str) -> None:
                log_buf.append(msg)
                log_area.code("\n".join(log_buf[-14:]), language=None)

            try:
                from build_tool.pdf2md import pdf_to_markdown
                from build_tool.md2csv import md_to_csv
                from utils.filter import enrich_csv_keywords
                from build_tool.section2embedding import (
                    section_to_embedding,
                    DEFAULT_MODEL,
                )

                DATASETS = Path("datasets")
                INDEXES  = Path("indexes")
                DATASETS.mkdir(exist_ok=True)
                INDEXES.mkdir(exist_ok=True)

                MD_PATH      = DATASETS / "output.md"
                CSV_PATH     = DATASETS / "output.csv"
                CSV_ENR_PATH = DATASETS / "output_enriched.csv"

                # Stage 1
                _log("▶ [1/4] pdf2md — converting PDF to Markdown …")
                t = time.time()
                pdf_to_markdown(tmp_path, MD_PATH)
                _log(f"   ✔ {time.time()-t:.1f}s  →  {MD_PATH.name}")
                progress.progress(25)

                # Stage 2
                _log("▶ [2/4] md2csv — extracting hierarchical sections …")
                t = time.time()
                rows = md_to_csv(MD_PATH, CSV_PATH)
                _log(f"   ✔ {time.time()-t:.1f}s  →  {len(rows)} chunks")
                progress.progress(50)

                # Stage 3
                _log("▶ [3/4] filter — NER + YAKE keyword enrichment …")
                t = time.time()
                enrich_csv_keywords(CSV_PATH, CSV_ENR_PATH)
                _log(f"   ✔ {time.time()-t:.1f}s")
                progress.progress(70)

                # Stage 4
                _log("▶ [4/4] section2embedding — BGE embeddings + FAISS …")
                t = time.time()
                section_to_embedding(CSV_ENR_PATH, INDEXES, DEFAULT_MODEL)
                _log(f"   ✔ {time.time()-t:.1f}s")
                progress.progress(90)

                # Load retrieval client
                _log("▶ Loading KnowledgeClient (FAISS + BM25 + Reranker) …")
                client = KnowledgeClient(INDEXES, DEFAULT_MODEL)
                st.session_state.client        = client
                st.session_state.pdf_name      = uploaded_file.name
                st.session_state.pipeline_done = True
                progress.progress(100)
                _log("✅ Pipeline complete — ready for questions!")

                status_box.update(
                    label=f"✅ **{uploaded_file.name}** ready!",
                    state="complete",
                    expanded=False,
                )

            except Exception as exc:
                _log(f"❌ Error: {exc}")
                status_box.update(
                    label=f"❌ Pipeline error: {exc}",
                    state="error",
                )
                st.exception(exc)
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass


# ─────────────────────────────────────────────────────────────────────────────
# Chat interface
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.pipeline_done and st.session_state.client is not None:

    st.success(f"📄 **Active document:** {st.session_state.pdf_name}", icon="✅")
    st.divider()

    # Replay history
    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if (
                turn["role"] == "assistant"
                and show_ctx
                and turn.get("chunks")
            ):
                with st.expander(
                    f"📚 {len(turn['chunks'])} source sections used",
                    expanded=False,
                ):
                    render_chunks(turn["chunks"], show_scores)

    # New query
    user_query = st.chat_input("Ask a question about the document …")

    if user_query:
        st.session_state.chat_history.append(
            {"role": "user", "content": user_query, "chunks": []}
        )
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            placeholder.markdown("⏳ Retrieving relevant sections …")

            try:
                result  = ask(
                    user_query,
                    st.session_state.client,
                    top_k=top_k,
                    model_name=model_choice,
                )
                answer  = result["answer"]
                chunks  = result["chunks"]
                context = result["context"]
            except Exception as exc:
                answer  = f"❌ Error: {exc}"
                chunks  = []
                context = ""

            placeholder.markdown(answer)

            if show_ctx and chunks:
                with st.expander(
                    f"📚 {len(chunks)} source sections retrieved",
                    expanded=True,
                ):
                    render_chunks(chunks, show_scores)

            if show_scores and context:
                with st.expander("🔬 Raw context sent to LLM", expanded=False):
                    st.text(context)

        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer, "chunks": chunks}
        )

elif uploaded_file is None:
    # Welcome screen
    _, col_m, _ = st.columns([1, 2, 1])
    with col_m:
        st.markdown("""
### 👋 Welcome to mini-HiQA

Upload any **PDF** in the sidebar to get started.

#### Pipeline Overview

| Step | Module | Role |
|------|--------|------|
| 1 | `build_tool/pdf2md.py` | PDF → structured Markdown |
| 2 | `build_tool/md2csv.py` | Markdown → hierarchical CSV |
| 3 | `utils/filter.py` | NER + YAKE keyword enrichment |
| 4 | `build_tool/section2embedding.py` | BGE embeddings → FAISS index |
| 5 | `knowledge_client.py` | Semantic + BM25 + Hierarchy retrieval |
| 6 | `app.py` + Ollama | Grounded LLM answer |

#### Quick start

```bash
# 1. Install & start Ollama
#    https://ollama.com/download
ollama serve

# 2. Pull a free model
ollama pull mistral     # recommended
# ollama pull llama3
# ollama pull phi3

# 3. Run the app
streamlit run app_streamlit.py
```
""")
