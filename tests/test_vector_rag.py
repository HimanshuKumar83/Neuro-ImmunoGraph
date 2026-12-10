"""Tests for src/qa/rag_retriever.py and src/qa/vector_rag.py (SYNTHETIC)."""
from __future__ import annotations

from src.qa.rag_retriever import PassageRetriever
from src.qa.vector_rag import answer_with_rag


def test_passage_retriever_and_rag_citations() -> None:
    passages = [
        {
            "pmid": "SYN_R1",
            "title": "Serum NfL in Multiple Sclerosis",
            "abstract_text": "SYNTHETIC: Serum neurofilament light chain was elevated in RRMS patients.",
        },
        {
            "pmid": "SYN_R2",
            "title": "CSF IL-6 in NMOSD",
            "abstract_text": "SYNTHETIC: Cerebrospinal fluid interleukin-6 was increased in acute NMOSD.",
        },
    ]
    retriever = PassageRetriever(passages, prefer_dense=False)
    res = answer_with_rag("What is reported for serum NfL in multiple sclerosis?", retriever, top_k=2)
    assert res["citation_valid"]
    assert res["cited_pmids"][0] == "SYN_R1"
    assert res["scores"]["SYN_R1"] > res["scores"]["SYN_R2"]

    empty_res = answer_with_rag("quantum chromodynamics", retriever, top_k=2)
    assert empty_res["cited_pmids"] == []
    assert "Insufficient relevant passages" in empty_res["answer"]
