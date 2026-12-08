"""Tests for src/graph_loader.py and queries/conflicts.cypher (SYNTHETIC)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from neo4j import GraphDatabase

from src.conflicts import analyze_conflicts
from src.evaluate_extraction import load_predictions_jsonl
from src.graph_loader import (
    _load_dotenv,
    collect_graph_stats,
    compute_assertion_id,
    load_records_to_neo4j,
    validate_and_prepare_records,
)
from src.normalize import load_aliases

FIXTURE_GRAPH = Path("tests/fixtures/synthetic_graph.jsonl")
ALIASES_PATH = Path("data/aliases.yaml")
CYPHER_CONFLICTS = Path("queries/conflicts.cypher")


def test_compute_assertion_id_deterministic() -> None:
    id1 = compute_assertion_id("1", "IL-6", "LEVEL_CHANGE_IN", "MS", "increased", "CSF", "ELISA", "relapse", "RRMS", "healthy_controls", "sent")
    id2 = compute_assertion_id("1", "IL-6", "LEVEL_CHANGE_IN", "MS", "increased", "CSF", "ELISA", "relapse", "RRMS", "healthy_controls", "sent")
    id3 = compute_assertion_id("2", "IL-6", "LEVEL_CHANGE_IN", "MS", "increased", "CSF", "ELISA", "relapse", "RRMS", "healthy_controls", "sent")
    assert id1 == id2
    assert id1 != id3


def test_validate_and_prepare_records_rejects_unnormalized_and_missing_provenance() -> None:
    index = load_aliases(ALIASES_PATH)
    valid, rejects = validate_and_prepare_records(FIXTURE_GRAPH, index)
    assert len(valid) == 4
    assert len(rejects) == 2
    reasons = " | ".join(r["reason"] for r in rejects)
    assert "unnormalized_entity" in reasons
    assert "missing_provenance" in reasons


def _get_neo4j_driver():
    _load_dotenv()
    pw = os.environ.get("NEO4J_PASSWORD")
    if not pw:
        return None
    driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", pw))
    try:
        driver.verify_connectivity()
        return driver
    except Exception:
        driver.close()
        return None


def test_neo4j_idempotent_load_provenance_and_python_cypher_agreement() -> None:
    driver = _get_neo4j_driver()
    if driver is None:
        pytest.skip("Neo4j not reachable on bolt://localhost:7687 or NEO4J_PASSWORD unset")

    try:
        index = load_aliases(ALIASES_PATH)
        valid, _ = validate_and_prepare_records(FIXTURE_GRAPH, index)

        # Load 1 (clean)
        load_records_to_neo4j(driver, valid, clear_first=True)
        stats1 = collect_graph_stats(driver)

        # Load 2 (idempotent, no clear)
        load_records_to_neo4j(driver, valid, clear_first=False)
        stats2 = collect_graph_stats(driver)
        assert stats1 == stats2
        assert stats1["nodes_by_label"].get("Assertion") == len(valid)

        # Provenance non-null & REPORTED_IN edge check
        with driver.session() as session:
            missing_prov = session.run(
                "MATCH (a:Assertion) WHERE a.extracted_at IS NULL OR a.model_version IS NULL RETURN count(a) AS c"
            ).single()["c"]
            assert missing_prov == 0

            missing_pub = session.run(
                "MATCH (a:Assertion) WHERE NOT (a)-[:REPORTED_IN]->(:Publication) RETURN count(a) AS c"
            ).single()["c"]
            assert missing_pub == 0

            # Run Cypher conflict classification
            cypher_text = "\n".join(
                line for line in CYPHER_CONFLICTS.read_text(encoding="utf-8").splitlines()
                if not line.strip().startswith("//")
            )
            cypher_rows = session.run(cypher_text).data()
            cypher_counts = {r["classification"]: r["count"] for r in cypher_rows}

        # Run Python conflict classification on the exact same loaded assertions
        pred_by_pmid, _, _ = load_predictions_jsonl(FIXTURE_GRAPH, index)
        # Keep only assertions whose PMIDs were loaded (exclude SYN_G5 missing provenance)
        loaded_pmids = {r["pmid"] for r in valid}
        assertions = [a for pmid, items in pred_by_pmid.items() if pmid in loaded_pmids for a in items]
        _, _, py_summary, _ = analyze_conflicts(assertions)
        py_counts = {k: v for k, v in py_summary["context_aware_counts"].items() if v > 0}

        assert cypher_counts == py_counts, f"Mismatch: cypher={cypher_counts} vs python={py_counts}"
    finally:
        driver.close()
