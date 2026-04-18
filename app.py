"""
app.py
======
Pipeline orchestrator + LLM answer generation for mini-HiQA.

This module wires together all pipeline stages and provides:
  1. run_pipeline(pdf_path) – full end-to-end ingestion
  2. ask(query, client)     – retrieval + local LLM answer

Local LLM is served by Ollama (free, runs locally).
Supported models: mistral, llama3, phi3, gemma2, qwen2, etc.

Prompt design (HiQA-aligned):
  - Context-only answering (no hallucination)
  - Page-number citations
  - Explicit "not found" fallback
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Optional

from loguru import logger

# Ensure project root is on sys.path
import sys as _sys, pathlib as _pathlib
_ROOT = str(_pathlib.Path(__file__).resolve().parent)
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

# ── Pipeline stages ──────────────────────────────────────────────────────────
from build_tool.pdf2md import pdf_to_markdown
from build_tool.md2csv import md_to_csv
from build_tool.section2embedding import section_to_embedding, DEFAULT_MODEL
from utils.filter import enrich_csv_keywords
from knowledge_client import KnowledgeClient


# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
DATASETS_DIR = Path("datasets")
INDEXES_DIR  = Path("indexes")
LOGS_DIR     = Path("logs")

MD_PATH      = DATASETS_DIR / "output.md"
CSV_PATH     = DATASETS_DIR / "output.csv"
CSV_ENR_PATH = DATASETS_DIR / "output_enriched.csv"


# ─────────────────────────────────────────────────────────────────────────────
# Ollama LLM wrapper
# ─────────────────────────────────────────────────────────────────────────────

def _get_ollama_models() -> list[str]:
    """Return list of locally available Ollama models."""
    try:
        import ollama
        resp = ollama.list()
        return [m["name"] for m in resp.get("models", [])]
    except Exception:
        return []


def _pick_model(preferred: str | None = None) -> str:
    """Pick the best available Ollama model, with no hardcoded fallback name."""
    available = _get_ollama_models()
    if not available:
        logger.warning("No Ollama models found. Is Ollama running? (ollama serve)")
        # Return preferred if given, else a safe guess
        return preferred or "phi3"

    # If a preference was given and matches something available, use it
    if preferred:
        for m in available:
            if preferred.lower().split(":")[0] in m.lower():
                return m

    # Priority order – pick first match found
    for candidate in ["phi3", "llama3", "llama2", "gemma", "gemma2",
                      "qwen", "mistral", "tinyllama"]:
        for m in available:
            if candidate in m.lower():
                logger.info("app | Auto-selected Ollama model: {}", m)
                return m

    # Last resort: just use whatever is first in the list
    logger.info("app | Using first available model: {}", available[0])
    return available[0]


SYSTEM_PROMPT = """You are a precise document question-answering assistant.

RULES:
- Answer only from the given context.
- If not found, say: "The answer to this question was not found in the document."
- Cite page numbers like (Page X).
- Be concise.
- Use bullet points if needed.
- Do not add external information.
"""

USER_PROMPT_TEMPLATE = """Context passages retrieved from the document:
{context}

---
Question: {question}

Answer (with page citations):"""


def generate_answer(
    query: str,
    context: str,
    model_name: Optional[str] = None,
) -> str:
    """
    Call the local Ollama LLM to generate a grounded answer.

    Parameters
    ----------
    query      : user question
    context    : formatted context string from knowledge_client
    model_name : Ollama model name (auto-detected if None)

    Returns
    -------
    Answer string.
    """
    try:
        import ollama
    except ImportError:
        return (
            "[LLM unavailable] Install ollama Python client: pip install ollama\n"
            "And start Ollama: ollama serve\n\n"
            f"Retrieved context:\n{context}"
        )

    model = model_name if model_name else _pick_model()
    logger.info("app | Using model: {}", model)
    prompt = USER_PROMPT_TEMPLATE.format(context=context, question=query)

    logger.info("app | Sending to Ollama model: {}", model)
    t0 = time.time()

    try:
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            options={"temperature": 0.0, "num_predict": 512},
        )
        answer = response["message"]["content"].strip()
        logger.info("app | LLM responded in {:.2f}s", time.time() - t0)
        return answer

    except Exception as e:
        logger.error("app | Ollama error: {}", e)
        return (
            f"[LLM Error]: {e}\n\n"
            f"Make sure Ollama is running (`ollama serve`) and model is pulled "
            f"(`ollama pull {model}`).\n\n"
            f"Context:\n{context}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline runner
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(
    pdf_path: str | Path,
    embed_model: str = DEFAULT_MODEL,
    force_rebuild: bool = False,
) -> KnowledgeClient:
    """
    Run the full HiQA ingestion pipeline for a PDF.

    Stages
    ------
    1. pdf2md
    2. md2csv
    3. filter (keyword enrichment)
    4. section2embedding

    Returns
    -------
    Initialised KnowledgeClient ready for retrieval.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    INDEXES_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Stage 1: pdf → markdown ───────────────────────────────────────────────
    if force_rebuild or not MD_PATH.exists():
        logger.info("=== Stage 1: pdf2md ===")
        pdf_to_markdown(pdf_path, MD_PATH)
    else:
        logger.info("Stage 1 skipped (cached): {}", MD_PATH)

    # ── Stage 2: markdown → CSV ───────────────────────────────────────────────
    if force_rebuild or not CSV_PATH.exists():
        logger.info("=== Stage 2: md2csv ===")
        md_to_csv(MD_PATH, CSV_PATH)
    else:
        logger.info("Stage 2 skipped (cached): {}", CSV_PATH)

    # ── Stage 3: keyword enrichment ───────────────────────────────────────────
    if force_rebuild or not CSV_ENR_PATH.exists():
        logger.info("=== Stage 3: filter (keyword enrichment) ===")
        enrich_csv_keywords(CSV_PATH, CSV_ENR_PATH)
    else:
        logger.info("Stage 3 skipped (cached): {}", CSV_ENR_PATH)

    # ── Stage 4: section → embeddings → FAISS ─────────────────────────────────
    faiss_file = INDEXES_DIR / "faiss.index"
    if force_rebuild or not faiss_file.exists():
        logger.info("=== Stage 4: section2embedding ===")
        section_to_embedding(CSV_ENR_PATH, INDEXES_DIR, embed_model)
    else:
        logger.info("Stage 4 skipped (cached): {}", faiss_file)

    # ── Load retrieval client ─────────────────────────────────────────────────
    logger.info("=== Loading KnowledgeClient ===")
    client = KnowledgeClient(INDEXES_DIR, embed_model)
    logger.success("Pipeline complete. Ready for queries.")
    return client


# ─────────────────────────────────────────────────────────────────────────────
# High-level ask() function
# ─────────────────────────────────────────────────────────────────────────────

def ask(
    query: str,
    client: KnowledgeClient,
    top_k: int = 5,
    model_name: Optional[str] = None,
) -> dict:
    """
    Retrieve context and generate an answer for *query*.

    Returns
    -------
    {
        "answer"  : str,
        "chunks"  : list[dict],     # retrieved sections
        "context" : str,            # formatted context block
    }
    """
    context, chunks = client.get_context_string(query, top_k=top_k)
    answer = generate_answer(query, context, model_name)
    return {"answer": answer, "chunks": chunks, "context": context}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _cli() -> None:
    import argparse
    parser = argparse.ArgumentParser(
        description="mini-HiQA: PDF Q&A via HiQA pipeline"
    )
    parser.add_argument("pdf", help="Path to the PDF")
    parser.add_argument("--question", "-q", default=None,
                        help="Question to ask (enters interactive mode if omitted)")
    parser.add_argument("--model", default=None,
                        help="Ollama model name (auto-detected if not specified)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Force full pipeline rebuild ignoring caches")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of chunks to retrieve (default: 5)")
    args = parser.parse_args()

    client = run_pipeline(args.pdf, force_rebuild=args.rebuild)

    if args.question:
        result = ask(args.question, client, top_k=args.top_k, model_name=args.model)
        print("\n" + "="*60)
        print("ANSWER:")
        print(result["answer"])
        print("\nSOURCES:")
        for i, ch in enumerate(result["chunks"], 1):
            print(f"  [{i}] Page {ch.get('page','?')} | {ch.get('path','?')} "
                  f"(score={ch.get('_score',0):.3f})")
    else:
        print("\nmini-HiQA interactive mode. Type 'quit' to exit.\n")
        while True:
            try:
                q = input("Question> ").strip()
                if q.lower() in ("quit", "exit", "q"):
                    break
                if not q:
                    continue
                result = ask(q, client, top_k=args.top_k, model_name=args.model)
                print("\nANSWER:")
                print(result["answer"])
                print("\nSOURCES:")
                for i, ch in enumerate(result["chunks"], 1):
                    print(f"  [{i}] Page {ch.get('page','?')} | {ch.get('path','?')}")
                print()
            except KeyboardInterrupt:
                break
    print("Done.")


if __name__ == "__main__":
    _cli()
