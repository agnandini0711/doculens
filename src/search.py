"""
search.py — Hybrid Search Engine combining:
  1. BM25 (exact keyword & identifier matching)
  2. Dense Transformer Embeddings (semantic meaning via BAAI/bge-small-en-v1.5)
  3. Reciprocal Rank Fusion (RRF) to merge both rankings cleanly

Why RRF?
  BM25 scores (unbounded positive numbers) and cosine similarities ([-1, 1]) live on
  different scales. RRF merges them purely by rank:
      RRF(d) = 1 / (k + rank_bm25(d)) + 1 / (k + rank_semantic(d))   [k = 60]
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from src.db import DEFAULT_DB_PATH, get_connection

_EMBED_MODEL_CACHE: dict[str, Any] = {}


def tokenize(text: str) -> list[str]:
    """Simple tokenizer that preserves invoice codes (e.g., inv-2026-104) and numbers."""
    return re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower())


def _get_embedder(model_name: str = "BAAI/bge-small-en-v1.5"):
    """Load and cache the lightweight ONNX transformer embedding model."""
    if model_name not in _EMBED_MODEL_CACHE:
        from fastembed import TextEmbedding

        # Cap ONNX threads so large PDFs never freeze a laptop CPU or blow up RAM
        _EMBED_MODEL_CACHE[model_name] = TextEmbedding(model_name=model_name, threads=2)
    return _EMBED_MODEL_CACHE[model_name]


class HybridSearchEngine:
    """In-memory BM25 + dense vector index loaded directly from SQLite chunks."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        embed_model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        self.db_path = Path(db_path)
        self.embed_model_name = embed_model_name
        self.chunks: list[dict[str, Any]] = []
        self.bm25: BM25Okapi | None = None
        self.embeddings: np.ndarray | None = None
        self.embedding_backend: str = "fastembed"
        self._tfidf = None
        self.rebuild_index()

    def rebuild_index(self) -> None:
        """Load all chunks from SQLite and build both BM25 and dense vector indexes."""
        conn = get_connection(self.db_path)
        rows = conn.execute(
            "SELECT id, doc_id, filename, doc_type, page_number, chunk_index, text FROM chunks ORDER BY id"
        ).fetchall()
        conn.close()

        self.chunks = [dict(r) for r in rows]
        if not self.chunks:
            self.bm25 = None
            self.embeddings = None
            return

        # 1. Keyword index (BM25)
        tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. Semantic index (dense normalized vectors with incremental disk cache)
        texts = [c["text"] for c in self.chunks]
        chunk_ids = [c["id"] for c in self.chunks]
        cache_path = self.db_path.with_suffix(".embeddings.npz")

        cached_map: dict[int, np.ndarray] = {}
        if cache_path.exists():
            try:
                data = np.load(str(cache_path))
                if str(data["model"]) == self.embed_model_name:
                    for cid, vec in zip(data["ids"].tolist(), data["vecs"]):
                        cached_map[int(cid)] = vec
            except Exception:
                cached_map = {}

        try:
            missing_idx = [i for i, cid in enumerate(chunk_ids) if cid not in cached_map]
            if missing_idx:
                embedder = _get_embedder(self.embed_model_name)
                missing_texts = [texts[i] for i in missing_idx]
                # Small batch_size=32 avoids padding/memory spikes on large PDFs
                new_vecs = np.array(
                    list(embedder.embed(missing_texts, batch_size=32)),
                    dtype=np.float32,
                )
                norms = np.linalg.norm(new_vecs, axis=1, keepdims=True) + 1e-12
                new_vecs = new_vecs / norms
                for pos, vec in zip(missing_idx, new_vecs):
                    cached_map[chunk_ids[pos]] = vec

            vecs = np.vstack([cached_map[cid] for cid in chunk_ids]).astype(np.float32)
            self.embeddings = vecs
            self.embedding_backend = f"fastembed ({self.embed_model_name})"

            if missing_idx:
                np.savez(
                    str(cache_path),
                    model=np.array(self.embed_model_name),
                    ids=np.array(chunk_ids, dtype=np.int64),
                    vecs=vecs,
                )
        except Exception:
            # Offline fallback using TF-IDF character+word vectors if model cannot be downloaded
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            mat = self._tfidf.fit_transform(texts).toarray().astype(np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
            self.embeddings = mat / norms
            self.embedding_backend = "tfidf-fallback"

    def _encode_query(self, query: str) -> np.ndarray:
        if self._tfidf is not None:
            vec = self._tfidf.transform([query]).toarray().astype(np.float32)[0]
        else:
            embedder = _get_embedder(self.embed_model_name)
            vec = np.array(list(embedder.embed([query]))[0], dtype=np.float32)
        return vec / (np.linalg.norm(vec) + 1e-12)

    def _bm25_scores(self, query: str) -> np.ndarray:
        assert self.bm25 is not None
        return np.array(self.bm25.get_scores(tokenize(query)), dtype=np.float32)

    def _semantic_scores(self, query: str) -> np.ndarray:
        assert self.embeddings is not None
        q_vec = self._encode_query(query)
        # Since vectors are unit-normalized, dot product == cosine similarity
        return self.embeddings @ q_vec

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        doc_type: str | None = None,
        filename: str | None = None,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the top_k most relevant chunks using:
          - mode='bm25'     : keyword search only
          - mode='semantic' : dense embedding cosine similarity only
          - mode='hybrid'   : Reciprocal Rank Fusion (BM25 + Semantic)
        """
        if not self.chunks:
            return []

        valid_indices = [
            i
            for i, c in enumerate(self.chunks)
            if (not doc_type or doc_type == "All" or c["doc_type"] == doc_type)
            and (not filename or filename == "All" or c["filename"] == filename)
        ]
        if not valid_indices:
            return []

        mode = mode.lower().strip()
        if mode == "bm25":
            raw = self._bm25_scores(query)
            scored = [(i, float(raw[i])) for i in valid_indices]
            scored.sort(key=lambda x: x[1], reverse=True)

        elif mode == "semantic":
            raw = self._semantic_scores(query)
            scored = [(i, float(raw[i])) for i in valid_indices]
            scored.sort(key=lambda x: x[1], reverse=True)

        elif mode == "hybrid":
            bm25_raw = self._bm25_scores(query)
            sem_raw = self._semantic_scores(query)

            # Rank candidate indices separately under BM25 and Semantic search
            bm25_order = sorted(valid_indices, key=lambda i: bm25_raw[i], reverse=True)
            sem_order = sorted(valid_indices, key=lambda i: sem_raw[i], reverse=True)

            bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}
            sem_rank = {idx: rank for rank, idx in enumerate(sem_order, start=1)}

            # Standard symmetric Reciprocal Rank Fusion (RRF, k=60)
            bm25_max = float(np.max(bm25_raw)) if len(bm25_raw) else 1.0
            bm25_norm = (bm25_raw / bm25_max) if bm25_max > 0 else bm25_raw
            scored = []
            for i in valid_indices:
                bm25_term = (1.0 / (rrf_k + bm25_rank[i])) if bm25_raw[i] > 0 else 0.0
                sem_term = 1.0 / (rrf_k + sem_rank[i])
                # Tiny tie-breaker (1e-4 scale) using combined normalized score when RRF ranks tie
                tie_break = 1e-4 * (float(bm25_norm[i]) + float(sem_raw[i]))
                scored.append((i, float(bm25_term + sem_term + tie_break)))
            scored.sort(key=lambda x: x[1], reverse=True)

        else:
            raise ValueError(f"Unknown search mode: {mode}. Expected bm25, semantic, or hybrid.")

        results: list[dict[str, Any]] = []
        for idx, score in scored[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                {
                    "chunk_id": chunk["id"],
                    "filename": chunk["filename"],
                    "doc_type": chunk["doc_type"],
                    "page_number": chunk["page_number"],
                    "score": round(score, 4),
                    "text": chunk["text"],
                }
            )
        return results
