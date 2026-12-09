"""Hybrid Retriever: Okapi BM25 + Dense Vector Search + RRF Fusion + Reranker."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

from app.config import get_embeddings
from app.rag.chunker import chunk_markdown, load_knowledge_base
from app.schemas import DocumentChunk, RetrievalMode

TOKEN_RE = re.compile(r"[A-Za-z0-9_.-]+|[\u4e00-\u9fff]")


def tokenize_mixed(text: str) -> list[str]:
    """Tokenize mixed Chinese + English technical text (English words + Chinese uni/bi-grams)."""
    raw_tokens = TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    cjk_buffer: list[str] = []

    def _flush_cjk() -> None:
        if not cjk_buffer:
            return
        tokens.extend(cjk_buffer)
        for i in range(len(cjk_buffer) - 1):
            tokens.append(cjk_buffer[i] + cjk_buffer[i + 1])
        cjk_buffer.clear()

    for tok in raw_tokens:
        if len(tok) == 1 and "\u4e00" <= tok <= "\u9fff":
            cjk_buffer.append(tok)
        else:
            _flush_cjk()
            tokens.append(tok)
    _flush_cjk()
    return tokens


def _local_dense_embed(text: str, dim: int = 384) -> np.ndarray:
    """Deterministic local dense vector embedding via signed character/token hashing."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize_mixed(text)
    if not tokens:
        return vec

    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        # Weight longer/rarer tokens slightly higher
        weight = 1.5 if len(tok) >= 2 else 0.6
        vec[bucket] += sign * weight

    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


class HybridKnowledgeIndex:
    """Enterprise Hybrid Search Index supporting BM25, Dense, RRF Fusion, and Reranking."""

    def __init__(self, chunks: Sequence[DocumentChunk] | None = None, rrf_k: int = 60) -> None:
        self.rrf_k = rrf_k
        self.chunks: list[DocumentChunk] = []
        self._tokenized_docs: list[list[str]] = []
        self._doc_freqs: Counter[str] = Counter()
        self._avg_doc_len: float = 1.0
        self._dense_matrix: np.ndarray = np.zeros((0, 384), dtype=np.float32)
        self._live_embeddings = get_embeddings()

        if chunks:
            self.add_chunks(chunks)

    @classmethod
    def from_directory(cls, directory: str | Path) -> "HybridKnowledgeIndex":
        chunks = load_knowledge_base(directory)
        return cls(chunks=chunks)

    def add_markdown(self, text: str, source: str) -> list[DocumentChunk]:
        """Ingest a new Markdown document into the live index."""
        new_chunks = chunk_markdown(text, source=source)
        self.add_chunks(new_chunks)
        return new_chunks

    def add_chunks(self, new_chunks: Sequence[DocumentChunk]) -> None:
        self.chunks.extend(new_chunks)
        self._rebuild_indices()

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        if self._live_embeddings is not None:
            vectors = self._live_embeddings.embed_documents(texts)
            mat = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            return np.where(norms > 1e-12, mat / norms, mat)
        return np.vstack([_local_dense_embed(t) for t in texts])

    def _embed_query(self, query: str) -> np.ndarray:
        if self._live_embeddings is not None:
            vec = np.asarray(self._live_embeddings.embed_query(query), dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 1e-12 else vec
        return _local_dense_embed(query)

    def _rebuild_indices(self) -> None:
        if not self.chunks:
            return
        self._tokenized_docs = [tokenize_mixed(c.content) for c in self.chunks]
        self._doc_freqs = Counter()
        for doc_tokens in self._tokenized_docs:
            for term in set(doc_tokens):
                self._doc_freqs[term] += 1
        total_len = sum(len(t) for t in self._tokenized_docs)
        self._avg_doc_len = max(1.0, total_len / len(self._tokenized_docs))
        self._dense_matrix = self._embed_texts([c.content for c in self.chunks])

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n_docs = len(self.chunks)
        scores = np.zeros(n_docs, dtype=np.float32)
        if n_docs == 0:
            return scores
        q_tokens = tokenize_mixed(query)
        for idx, doc_tokens in enumerate(self._tokenized_docs):
            tf_map = Counter(doc_tokens)
            doc_len = len(doc_tokens)
            score = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = self._doc_freqs.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (doc_len / self._avg_doc_len))
                score += idf * (tf * (k1 + 1.0)) / denom
            scores[idx] = score
        return scores

    def _dense_scores(self, query: str) -> np.ndarray:
        if len(self.chunks) == 0:
            return np.zeros(0, dtype=np.float32)
        q_vec = self._embed_query(query)
        return self._dense_matrix @ q_vec

    def _rerank_score(self, query: str, idx: int, base_rrf: float, dense_sim: float) -> float:
        """Cross-score (query, candidate) using section title boost, bigram coverage, and dense similarity."""
        chunk = self.chunks[idx]
        q_tokens = set(tokenize_mixed(query))
        if not q_tokens:
            return base_rrf

        section_tokens = set(tokenize_mixed(chunk.section))
        content_tokens = set(tokenize_mixed(chunk.content))

        # Exact informative token coverage (prioritize length >= 2 tokens)
        informative_q = {t for t in q_tokens if len(t) >= 2} or q_tokens
        content_coverage = len(informative_q & content_tokens) / len(informative_q)
        section_coverage = len(informative_q & section_tokens) / len(informative_q)

        return float(
            0.40 * content_coverage
            + 0.30 * section_coverage
            + 0.20 * max(0.0, dense_sim)
            + 0.10 * min(1.0, base_rrf * 30.0)
        )

    def search(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 4,
    ) -> list[DocumentChunk]:
        """Execute retrieval in one of 4 modes for production or ablation benchmarking."""
        n_docs = len(self.chunks)
        if n_docs == 0:
            return []

        bm25 = self._bm25_scores(query)
        dense = self._dense_scores(query)

        if mode == "bm25":
            order = np.argsort(-bm25)[:top_k]
            return [
                self.chunks[i].model_copy(update={"score": round(float(bm25[i]), 4), "retrieval_channel": "bm25"})
                for i in order
            ]

        if mode == "dense":
            order = np.argsort(-dense)[:top_k]
            return [
                self.chunks[i].model_copy(update={"score": round(float(dense[i]), 4), "retrieval_channel": "dense"})
                for i in order
            ]

        # Reciprocal Rank Fusion (RRF)
        bm25_ranks = {int(doc_idx): rank + 1 for rank, doc_idx in enumerate(np.argsort(-bm25))}
        dense_ranks = {int(doc_idx): rank + 1 for rank, doc_idx in enumerate(np.argsort(-dense))}

        rrf_scores = np.zeros(n_docs, dtype=np.float32)
        for i in range(n_docs):
            rrf_scores[i] = 1.0 / (self.rrf_k + bm25_ranks[i]) + 1.0 / (self.rrf_k + dense_ranks[i])

        if mode == "hybrid":
            order = np.argsort(-rrf_scores)[:top_k]
            return [
                self.chunks[i].model_copy(update={"score": round(float(rrf_scores[i]), 4), "retrieval_channel": "hybrid_rrf"})
                for i in order
            ]

        # hybrid_rerank: take top candidate pool from RRF and cross-rerank
        candidate_pool = np.argsort(-rrf_scores)[: max(top_k * 2, 6)]
        reranked = sorted(
            (
                (int(i), self._rerank_score(query, int(i), float(rrf_scores[i]), float(dense[i])))
                for i in candidate_pool
            ),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

        return [
            self.chunks[i].model_copy(update={"score": round(score, 4), "retrieval_channel": "hybrid_rerank"})
            for i, score in reranked
        ]
