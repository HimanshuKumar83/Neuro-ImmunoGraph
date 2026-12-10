"""Tests for src/qa/question_processor.py (SYNTHETIC)."""
from __future__ import annotations

from src.qa.question_processor import process_question


def test_question_processor_intents_and_entities() -> None:
    p1 = process_question("Which biomarkers are associated with multiple sclerosis?")
    assert p1.supported
    assert p1.intent == "disease_biomarker_lookup"
    assert p1.traversal_depth == 1
    assert p1.entities[0].canonical_id == "MS"

    p2 = process_question("Which cytokines are connected to biomarkers implicated in multiple sclerosis?")
    assert p2.supported
    assert p2.intent == "disease_biomarker_cytokine"
    assert p2.traversal_depth == 2

    p3 = process_question("Which biomarkers are shared between multiple sclerosis and NMOSD?")
    assert p3.supported
    assert p3.intent == "shared_biomarker"
    assert {e.canonical_id for e in p3.entities} == {"MS", "NMOSD"}

    p4 = process_question("Are there studies reporting conflicting findings about IL-6 in multiple sclerosis?")
    assert p4.supported
    assert p4.intent == "contradictory_evidence"

    p5 = process_question("Does the relationship between IL-6 and multiple sclerosis differ between serum and CSF studies?")
    assert p5.supported
    assert p5.intent == "context_qualified_evidence"
    assert set(p5.context_filter_matrices) == {"CSF", "serum"}

    p6 = process_question("Find three-hop paths starting from multiple sclerosis.")
    assert p6.supported
    assert p6.intent == "three_hop_discovery"
    assert p6.traversal_depth == 3


def test_question_processor_empty_unknown_and_unsupported() -> None:
    assert not process_question("").supported
    assert not process_question("What is the capital of France?").supported
    p_unmatched = process_question("Which biomarkers are shared between multiple sclerosis and autoimmune encephalitis?")
    assert not p_unmatched.supported
    assert "autoimmune encephalitis" in p_unmatched.unmatched_mentions
    assert not process_question("Should I prescribe rituximab for multiple sclerosis?").supported
