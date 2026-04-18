"""
knowledge_client.py
===================
Stage 5 of the HiQA pipeline: Multi-route retrieval core

Replicates the HiQA knowledge_client module which is the backbone of the
retrieval system.  Three retrieval routes are fused and then reranked:

  Route A – Semantic Search  : FAISS + sentence-transformer embeddings
  Route B – Keyword Search   : BM25 (rank-bm25)
  Route C – Hierarchy Search : boost chunks whose title/path/parent match
                                query terms

Reranking is performed by BAAI/bge-reranker-base (CrossEncoder) – free.

Score fusion formula (mirrors HiQA hybrid merge):
  final_score = α·semantic + β·bm25 + γ·hierarchy
  Default: α=0.5, β=0.3, γ=0.2

The client is stateless; instantiate KnowledgeClient once per session
and call .retrieve(query, top_k) repeatedly.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Optional

from loguru import logger

# Ensure project root is on sys.path
import sys as _sys, pathlib as _pathlib
_ROOT = str(_pathlib.Path(__file__).resolve().parent)
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

try:
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer, CrossEncoder
    from rank_bm25 import BM25Okapi
except ImportError as e:
    raise ImportError(
        f"Missing dependency: {e}. "
        "Run: pip install faiss-cpu sentence-transformers rank-bm25"
    ) from e

from utils.parser_utils import tokenize_query, format_context_block
from build_tool.section2embedding import build_enriched_text, DEFAULT_MODEL

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
RERANKER_MODEL   = "BAAI/bge-reranker-base"
FALLBACK_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Score fusion weights (α, β, γ)
ALPHA = 0.50   # semantic
BETA  = 0.30   # BM25
GAMMA = 0.20   # hierarchy

# Retrieval pool per route (before fusion)
ROUTE_TOP_K = 20

# Final output after rerank
DEFAULT_TOP_K = 5


# ─────────────────────────────────────────────────────────────────────────────
# KnowledgeClient
# ─────────────────────────────────────────────────────────────────────────────

class KnowledgeClient:
    """
    Multi-route retrieval client.

    Parameters
    ----------
    index_dir   : path containing faiss.index and metadata.pkl
    embed_model : name of the sentence-transformer used at indexing time
    """

    def __init__(
        self,
        index_dir: str | Path = "indexes",
        embed_model: str = DEFAULT_MODEL,
    ) -> None:
        self.index_dir = Path(index_dir)
        self._load_index()
        self._load_embed_model(embed_model)
        self._build_bm25()
        self._load_reranker()

    # ── Loaders ──────────────────────────────────────────────────────────────

    def _load_index(self) -> None:
        index_file = self.index_dir / "faiss.index"
        meta_file  = self.index_dir / "metadata.pkl"

        if not index_file.exists():
            raise FileNotFoundError(f"FAISS index not found: {index_file}")
        if not meta_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {meta_file}")

        self.faiss_index = faiss.read_index(str(index_file))
        with open(meta_file, "rb") as f:
            self.metadata: list[dict] = pickle.load(f)

        logger.info("KnowledgeClient | Loaded {} vectors from {}",
                    self.faiss_index.ntotal, index_file)

    def _load_embed_model(self, model_name: str) -> None:
        try:
            self.embed_model = SentenceTransformer(model_name)
            logger.info("KnowledgeClient | Embed model: {}", model_name)
        except Exception as e:
            logger.warning("KnowledgeClient | Embed model {} failed: {}. "
                           "Trying fallback.", model_name, e)
            self.embed_model = SentenceTransformer("intfloat/e5-small-v2")

    def _build_bm25(self) -> None:
        """Build BM25 index from enriched text representations."""
        corpus_tokens: list[list[str]] = []
        for row in self.metadata:
            enriched = build_enriched_text(row)
            tokens = tokenize_query(enriched)
            corpus_tokens.append(tokens)

        self.bm25 = BM25Okapi(corpus_tokens)
        self._corpus_tokens = corpus_tokens
        logger.info("KnowledgeClient | BM25 index built ({} docs)", len(corpus_tokens))

    def _load_reranker(self) -> None:
        try:
            self.reranker = CrossEncoder(RERANKER_MODEL)
            logger.info("KnowledgeClient | Reranker: {}", RERANKER_MODEL)
        except Exception as e:
            logger.warning("KnowledgeClient | Reranker {} failed: {}. "
                           "Trying fallback.", RERANKER_MODEL, e)
            try:
                self.reranker = CrossEncoder(FALLBACK_RERANKER)
                logger.info("KnowledgeClient | Fallback reranker: {}", FALLBACK_RERANKER)
            except Exception:
                self.reranker = None
                logger.warning("KnowledgeClient | No reranker available – skipping rerank step")

    # ── Route A: Semantic Search ──────────────────────────────────────────────

    def _route_semantic(self, query: str, top_k: int) -> dict[int, float]:
        """Return {doc_idx: semantic_score} for top_k hits."""
        query_vec = self.embed_model.encode(
            [query], normalize_embeddings=True
        ).astype("float32")

        k = min(top_k, self.faiss_index.ntotal)
        scores, indices = self.faiss_index.search(query_vec, k)

        results: dict[int, float] = {}
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                # Normalise to [0, 1] (scores are already cosine ∈ [-1,1])
                results[int(idx)] = float((score + 1.0) / 2.0)
        return results

    # ── Route B: BM25 Keyword Search ─────────────────────────────────────────

    def _route_bm25(self, query: str, top_k: int) -> dict[int, float]:
        """Return {doc_idx: normalised_bm25_score}."""
        query_tokens = tokenize_query(query)
        raw_scores: np.ndarray = self.bm25.get_scores(query_tokens)

        # Normalise to [0, 1]
        max_score = float(raw_scores.max()) if raw_scores.max() > 0 else 1.0
        norm_scores = raw_scores / max_score

        # Top-k by BM25
        top_indices = np.argsort(norm_scores)[::-1][:top_k]
        return {int(i): float(norm_scores[i]) for i in top_indices}

    # ── Route C: Hierarchy / Metadata Search ─────────────────────────────────

    def _route_hierarchy(self, query: str) -> dict[int, float]:
        """
        Boost chunks whose title / path / parent contain query terms.
        Returns {doc_idx: hierarchy_score}.
        """
        query_tokens = set(tokenize_query(query))
        results: dict[int, float] = {}

        for idx, row in enumerate(self.metadata):
            score = 0.0
            for field, weight in [("title", 0.5), ("path", 0.3), ("parent", 0.2)]:
                field_val = row.get(field, "").lower()
                if not field_val:
                    continue
                field_tokens = set(re.split(r"\W+", field_val))
                overlap = len(query_tokens & field_tokens)
                if overlap:
                    score += weight * (overlap / max(len(query_tokens), 1))

            # Also check keywords field
            kw_field = row.get("keywords", "").lower()
            kw_tokens = set(re.split(r"[,\s]+", kw_field))
            kw_overlap = len(query_tokens & kw_tokens)
            if kw_overlap:
                score += 0.3 * (kw_overlap / max(len(query_tokens), 1))

            if score > 0:
                results[idx] = min(score, 1.0)

        return results

    # ── Score Fusion ─────────────────────────────────────────────────────────

    def _fuse_scores(
        self,
        semantic: dict[int, float],
        bm25: dict[int, float],
        hierarchy: dict[int, float],
        top_k: int,
    ) -> list[tuple[int, float]]:
        """
        Merge three score dicts using weighted sum fusion.
        Returns sorted list of (doc_idx, fused_score) descending.
        """
        all_indices = set(semantic) | set(bm25) | set(hierarchy)
        fused: dict[int, float] = {}

        for idx in all_indices:
            s = ALPHA * semantic.get(idx, 0.0)
            b = BETA  * bm25.get(idx, 0.0)
            h = GAMMA * hierarchy.get(idx, 0.0)
            fused[idx] = s + b + h

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    # ── Reranker ─────────────────────────────────────────────────────────────

    def _rerank(
        self,
        query: str,
        candidates: list[tuple[int, float]],
    ) -> list[tuple[int, float]]:
        """Rerank candidate (idx, score) pairs using CrossEncoder."""
        if self.reranker is None or not candidates:
            return candidates

        passages = [self.metadata[idx].get("text", "") for idx, _ in candidates]
        pairs = [[query, p] for p in passages]

        try:
            scores = self.reranker.predict(pairs)
        except Exception as e:
            logger.warning("Reranker predict failed: {}", e)
            return candidates

        reranked = sorted(
            zip([idx for idx, _ in candidates], scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return [(int(idx), float(score)) for idx, score in reranked]

    # ── Public retrieve ───────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict]:
        """
        Full multi-route retrieval for *query*.

        Returns a list of top_k metadata dicts, each augmented with:
          _score     : final fused + reranked score
          _route     : which routes contributed ('semantic', 'bm25', 'hierarchy')
        """
        logger.info("KnowledgeClient | Retrieving: '{}'", query[:80])

        # Run all three routes
        sem   = self._route_semantic(query, ROUTE_TOP_K)
        bm25  = self._route_bm25(query, ROUTE_TOP_K)
        hier  = self._route_hierarchy(query)

        # Fuse
        fused = self._fuse_scores(sem, bm25, hier, top_k=top_k * 3)

        # Rerank
        reranked = self._rerank(query, fused)[:top_k]

        # Build output dicts
        results: list[dict] = []
        for idx, score in reranked:
            row = dict(self.metadata[idx])
            row["_score"] = round(score, 4)
            # Indicate which routes contributed
            routes = []
            if idx in sem:   routes.append("semantic")
            if idx in bm25:  routes.append("bm25")
            if idx in hier:  routes.append("hierarchy")
            row["_routes"] = ", ".join(routes) if routes else "reranked"
            results.append(row)

        logger.info("KnowledgeClient | {} chunks returned for: '{}'",
                    len(results), query[:60])
        return results

    def get_context_string(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        max_tokens: int = 2048,
    ) -> tuple[str, list[dict]]:
        """
        Convenience: retrieve + format into a context block for the LLM.

        Returns
        -------
        context_text : formatted string
        chunks       : raw chunk dicts (for UI display)
        """
        chunks = self.retrieve(query, top_k)
        context_text = format_context_block(chunks, max_tokens)
        return context_text, chunks
