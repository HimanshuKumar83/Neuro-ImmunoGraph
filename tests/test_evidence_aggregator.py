"""Tests for src/qa/evidence_aggregator.py and src/qa/path_explainer.py (SYNTHETIC)."""
from __future__ import annotations

from src.qa.evidence_aggregator import aggregate_evidence
from src.qa.path_explainer import explain_paths
from src.qa.question_processor import process_question


def test_evidence_aggregator_dedup_conflict_and_corroboration() -> None:
    plan = process_question("Are there conflicting findings about IL-6 in multiple sclerosis?")
    rows = [
        {
            "assertion_id": "A1",
            "subject_id": "IL-6",
            "subject_type": "Cytokine",
            "predicate": "LEVEL_CHANGE_IN",
            "object_id": "MS",
            "object_type": "Disease",
            "polarity": "increased",
            "comparator": "healthy_controls",
            "sample_matrix": "CSF",
            "assay_platform": "ELISA",
            "disease_phase": "relapse",
            "disease_subtype": "RRMS",
            "evidence_sentence": "SYNTHETIC CSF IL-6 increased.",
            "pmid": "P1",
        },
        {
            "assertion_id": "A1",  # duplicate assertion_id should deduplicate
            "subject_id": "IL-6",
            "predicate": "LEVEL_CHANGE_IN",
            "object_id": "MS",
            "polarity": "increased",
            "pmid": "P1",
        },
        {
            "assertion_id": "A2",
            "subject_id": "IL-6",
            "subject_type": "Cytokine",
            "predicate": "LEVEL_CHANGE_IN",
            "object_id": "MS",
            "object_type": "Disease",
            "polarity": "decreased",
            "comparator": "healthy_controls",
            "sample_matrix": "CSF",
            "assay_platform": "ELISA",
            "disease_phase": "relapse",
            "disease_subtype": "RRMS",
            "evidence_sentence": "SYNTHETIC CSF IL-6 decreased.",
            "pmid": "P2",
        },
    ]
    agg = aggregate_evidence(plan, rows)
    assert len(agg["records"]) == 2
    assert len(agg["opposing"]) == 2
    assert agg["corroboration_counts"]["IL-6 -[LEVEL_CHANGE_IN]-> MS"] == {"decreased": 1, "increased": 1}

    paths = explain_paths(plan, rows)
    assert len(paths) == 2
    assert "PMID:P1" in paths[0].summary_text
