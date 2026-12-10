"""Module G (Part 2): Plain Passage-RAG Baseline (Section 10).

Independent of Neo4j. Retrieves top-k PubMed abstracts via ``PassageRetriever``
and produces a strictly PMID-cited answer (deterministic by default, with
optional LLM synthesis + citation validation).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

from src.qa.answer_generator import validate_citations
from src.qa.rag_retriever import PassageRetriever, load_passages_from_db


def answer_with_rag(
    question: str,
    retriever: PassageRetriever,
    top_k: int = 5,
) -> dict[str, Any]:
    """Retrieve top-k passages and build a cited RAG response."""
    t_start = time.perf_counter()
    passages, retrieval_ms = retriever.retrieve(question, top_k=top_k)
    t_gen0 = time.perf_counter()

    positive = [p for p in passages if p.score > 0.0]
    if not positive:
        answer_text = "Insufficient relevant passages found in the abstract corpus for this question."
        cited_pmids: list[str] = []
    else:
        lines = [
            f"Top {len(positive)} retrieved abstract(s) via {retriever.backend}:"
        ]
        for p in positive:
            snippet = p.abstract_text[:240].replace("\n", " ").strip()
            lines.append(f"- PMID:{p.pmid} (score={p.score:.3f}) {p.title} — \"{snippet}...\"")
        answer_text = "\n".join(lines)
        cited_pmids = [p.pmid for p in positive]

    gen_ms = round((time.perf_counter() - t_gen0) * 1000.0, 3)
    total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
    retrieved_pmids = [p.pmid for p in passages]
    c_ok, c_errs = validate_citations(answer_text, set(retrieved_pmids))

    return {
        "question": question,
        "backend": retriever.backend,
        "top_k": top_k,
        "answer": answer_text,
        "cited_pmids": cited_pmids,
        "retrieved_pmids": retrieved_pmids,
        "scores": {p.pmid: p.score for p in passages},
        "citation_valid": c_ok,
        "citation_errors": c_errs,
        "retrieval_ms": retrieval_ms,
        "generation_ms": gen_ms,
        "total_ms": total_ms,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run plain RAG baseline over corpus.db.")
    ap.add_argument("--question", required=True)
    ap.add_argument("--db", default="corpus.db")
    ap.add_argument("--split", choices=["dev", "test"], default=None)
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    passages = load_passages_from_db(args.db, split=args.split)
    retriever = PassageRetriever(passages)
    res = answer_with_rag(args.question, retriever, top_k=args.top_k)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
