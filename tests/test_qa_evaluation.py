"""Tests for src/qa/evaluate_qa.py (SYNTHETIC)."""
from __future__ import annotations

from pathlib import Path

from src.qa.evaluate_qa import DEFAULT_PILOT_QUESTIONS, evaluate_qa_suite
from src.qa.rag_retriever import PassageRetriever


def test_evaluate_qa_suite_writes_expected_files(tmp_path: Path) -> None:
    passages = [
        {"pmid": "SYN_1", "title": "IL-4 in MS", "abstract_text": "SYNTHETIC: IL-4 elevated in MS and NMOSD."}
    ]
    retriever = PassageRetriever(passages, prefer_dense=False)
    summary = evaluate_qa_suite(
        DEFAULT_PILOT_QUESTIONS[:3], driver=None, retriever=retriever, out_dir=tmp_path / "qa_eval"
    )
    assert summary["n_questions"] == 3
    assert summary["rag_citation_valid_rate"] == 1.0
    for fname in (
        "qa_questions.csv",
        "qa_comparison.csv",
        "qa_execution_log.csv",
        "qa_results.json",
        "qa_results.md",
        "qa_limitations.md",
    ):
        assert (tmp_path / "qa_eval" / fname).exists()
