"""Module G (Part 1): Passage Retriever for Plain RAG Baseline (Section 10).

Indexes PubMed title + abstract chunks from ``corpus.db`` (never Neo4j).
Uses ``sentence-transformers`` + ``faiss`` when installed, and otherwise uses a
deterministic NumPy TF-IDF cosine retriever (recording ``backend`` explicitly).
"""
from __future__ import annotations

import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class RetrievedPassage:
    pmid: str
    title: str
    abstract_text: str
    score: float


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class PassageRetriever:
    """In-memory passage retriever over PubMed abstracts."""

    def __init__(self, passages: list[dict[str, str]], prefer_dense: bool = True) -> None:
        self.passages = passages
        self.texts = [f"{p.get('title', '')}\n{p.get('abstract_text', '')}".strip() for p in passages]
        self.backend = "tfidf_cosine"
        self._dense_model: Any = None
        self._faiss_index: Any = None
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray = np.array([])
        self._tfidf_matrix: np.ndarray = np.array([])

        if prefer_dense and self._try_init_dense():
            self.backend = "sentence_transformers_faiss"
        else:
            self._init_tfidf()

    def _try_init_dense(self) -> bool:
        try:
            import faiss  # type: ignore
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError:
            return False

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        emb = model.encode(self.texts, normalize_embeddings=True, show_progress_bar=False)
        emb = np.asarray(emb, dtype=np.float32)
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        self._dense_model = model
        self._faiss_index = index
        return True

    def _init_tfidf(self) -> None:
        n_docs = len(self.texts)
        if n_docs == 0:
            return
        df: Counter[str] = Counter()
        doc_tokens: list[list[str]] = []
        for t in self.texts:
            toks = _tokenize(t)
            doc_tokens.append(toks)
            df.update(set(toks))

        self._vocab = {tok: idx for idx, tok in enumerate(sorted(df.keys()))}
        n_terms = len(self._vocab)
        self._idf = np.zeros(n_terms, dtype=np.float64)
        for tok, idx in self._vocab.items():
            self._idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0

        mat = np.zeros((n_docs, n_terms), dtype=np.float64)
        for row_idx, toks in enumerate(doc_tokens):
            if not toks:
                continue
            tf = Counter(toks)
            for tok, cnt in tf.items():
                col_idx = self._vocab[tok]
                mat[row_idx, col_idx] = (1.0 + math.log(cnt)) * self._idf[col_idx]
            norm = np.linalg.norm(mat[row_idx])
            if norm > 0:
                mat[row_idx] /= norm
        self._tfidf_matrix = mat

    def retrieve(self, query: str, top_k: int = 5) -> tuple[list[RetrievedPassage], float]:
        """Return ``(top_k_passages, retrieval_ms)``."""
        t0 = time.perf_counter()
        if not self.passages:
            return [], 0.0
        k = min(top_k, len(self.passages))

        if self.backend == "sentence_transformers_faiss":
            q_emb = self._dense_model.encode([query], normalize_embeddings=True, show_progress_bar=False)
            scores, idxs = self._faiss_index.search(np.asarray(q_emb, dtype=np.float32), k)
            out = [
                RetrievedPassage(
                    pmid=str(self.passages[int(i)]["pmid"]),
                    title=str(self.passages[int(i)].get("title", "")),
                    abstract_text=str(self.passages[int(i)].get("abstract_text", "")),
                    score=round(float(sc), 6),
                )
                for sc, i in zip(scores[0], idxs[0])
                if i >= 0
            ]
            return out, round((time.perf_counter() - t0) * 1000.0, 3)

        toks = _tokenize(query)
        q_vec = np.zeros(len(self._vocab), dtype=np.float64)
        tf = Counter(toks)
        for tok, cnt in tf.items():
            if tok in self._vocab:
                idx = self._vocab[tok]
                q_vec[idx] = (1.0 + math.log(cnt)) * self._idf[idx]
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec /= q_norm
        sims = self._tfidf_matrix @ q_vec
        top_idxs = np.argsort(-sims)[:k]
        out = [
            RetrievedPassage(
                pmid=str(self.passages[int(i)]["pmid"]),
                title=str(self.passages[int(i)].get("title", "")),
                abstract_text=str(self.passages[int(i)].get("abstract_text", "")),
                score=round(float(sims[int(i)]), 6),
            )
            for i in top_idxs
        ]
        return out, round((time.perf_counter() - t0) * 1000.0, 3)


def load_passages_from_db(db_path: str | Path = "corpus.db", split: Optional[str] = None) -> list[dict[str, str]]:
    """Load PubMed title + abstract records from SQLite ``corpus.db``."""
    p = Path(db_path)
    if not p.exists():
        raise SystemExit(f"Corpus DB not found: {p}")
    con = sqlite3.connect(p)
    try:
        if split:
            rows = con.execute(
                "SELECT pmid, title, abstract_text FROM raw_abstracts WHERE split=? ORDER BY pmid",
                (split,),
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT pmid, title, abstract_text FROM raw_abstracts ORDER BY pmid"
            ).fetchall()
        return [
            {"pmid": str(pmid), "title": title or "", "abstract_text": ab or ""}
            for pmid, title, ab in rows
            if ab
        ]
    finally:
        con.close()
