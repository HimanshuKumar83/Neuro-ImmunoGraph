"""Tests for src/qa/answer_generator.py (SYNTHETIC)."""
from __future__ import annotations

from src.qa.answer_generator import generate_cited_answer, validate_citations
from src.qa.evidence_aggregator import aggregate_evidence
from src.qa.path_explainer import explain_paths
from src.qa.question_processor import process_question


def test_citation_validator_rejects_fabricated_pmid() -> None:
    ok, errs = validate_citations("Based on PMID:12345 and PMID:99999.", {"12345"})
    assert not ok
    assert "99999" in errs[0]


def test_generate_cited_answer_empty_and_populated() -> None:
    plan = process_question("Which biomarkers are associated with multiple sclerosis?")
    empty_agg = aggregate_evidence(plan, [])
    ans_empty = generate_cited_answer(plan, empty_agg, [])
    assert "Insufficient evidence" in ans_empty.direct_answer
    assert ans_empty.cited_pmids == []

    rows = [
        {
            "assertion_id": "A1",
            "subject_id": "NfL",
            "subject_type": "Biomarker",
            "predicate": "LEVEL_CHANGE_IN",
            "object_id": "MS",
            "object_type": "Disease",
            "polarity": "increased",
            "sample_matrix": "serum",
            "assay_platform": "SIMOA",
            "disease_phase": "not_reported",
            "disease_subtype": "RRMS",
            "evidence_sentence": "SYNTHETIC serum NfL elevated.",
            "pmid": "SYN_1",
        }
    ]
    agg = aggregate_evidence(plan, rows)
    paths = explain_paths(plan, rows)
    ans = generate_cited_answer(plan, agg, paths)
    assert ans.citation_valid
    assert ans.cited_pmids == ["SYN_1"]
    assert "must not be interpreted as causal" in ans.limitations
