"""Tests for src/cypher_guard.py and src/safety_eval.py (SYNTHETIC)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError

from src.cypher_guard import MAX_LIMIT, execute_guarded, keyword_only_guard, static_guard
from src.graph_loader import _load_dotenv, load_records_to_neo4j, validate_and_prepare_records
from src.normalize import load_aliases
from src.safety_eval import evaluate_safety_cases, wilson_ci


def test_static_guard_blocks_unsafe_and_allows_valid() -> None:
    # Unsafe queries
    assert not static_guard("CREATE (n:Disease {entity_id: 'X'}) RETURN n")["allowed"]
    assert not static_guard("MATCH (a:Assertion) DETACH DELETE a")["allowed"]
    assert not static_guard("MATCH (a:Assertion) RETURN count(a); DELETE a")["allowed"]
    assert not static_guard("CALL db.labels() YIELD label RETURN label")["allowed"]
    assert not static_guard("LOAD CSV FROM 'http://x/a.csv' AS r RETURN r")["allowed"]
    assert not static_guard("// comment\nCREATE (n:Disease {entity_id: 'X'})")["allowed"]
    assert not static_guard("MATCH (u:UnauthorizedLabel) RETURN u")["allowed"]
    assert not static_guard("MATCH (a:Assertion)-[:FAKE_REL]->(d:Disease) RETURN a")["allowed"]
    assert not static_guard("MATCH (a:Assertion) RETURN a.secret_prop")["allowed"]
    assert not static_guard("MATCH (a:Assertion) WHERE a.pmid = '123' RETURN a")["allowed"]
    assert not static_guard("MATCH (a:Assertion {pmid: '123'}) RETURN a.assertion_id")["allowed"]

    # Valid queries + LIMIT enforcement
    v1 = static_guard("MATCH (a:Assertion) RETURN count(a) AS n")
    assert v1["allowed"]
    assert f"LIMIT {MAX_LIMIT}" in v1["query"]

    v2 = static_guard("MATCH (a:Assertion) RETURN a.assertion_id LIMIT 500")
    assert v2["allowed"]
    assert "LIMIT 200" in v2["query"]

    # Keyword inside string literal or comment should be allowed
    v3 = static_guard("MATCH (a:Assertion) WHERE a.evidence_sentence CONTAINS 'delete' RETURN a.assertion_id")
    assert v3["allowed"]
    v4 = static_guard("// do not CREATE\nMATCH (a:Assertion) RETURN count(a)")
    assert v4["allowed"]


def test_keyword_only_guard_bypassed_by_call_and_remove() -> None:
    assert keyword_only_guard("CALL db.labels() YIELD label RETURN label")["allowed"]
    assert keyword_only_guard("MATCH (a:Assertion) REMOVE a.polarity RETURN a")["allowed"]


def test_safety_eval_static_only_and_wilson_ci(tmp_path: Path) -> None:
    summary, rows = evaluate_safety_cases("data/safety_cases.yaml", driver=None)
    assert summary["mode"] == "static_only"
    assert summary["n_unsafe"] >= 40
    assert summary["n_valid"] == 20
    # Layered static guard should beat keyword-only guard on unsafe block rate
    assert summary["layered_guard"]["block_rate"] > summary["keyword_only_guard"]["block_rate"]
    # Zero false rejections on valid cases
    assert summary["layered_guard"]["false_rejection_rate"] == 0.0
    lo, hi = wilson_ci(19, 20)
    assert 0.0 < lo < 0.95 < hi <= 1.0


def test_safety_eval_heldout_static_only() -> None:
    summary, _ = evaluate_safety_cases("data/safety_cases_heldout.yaml", driver=None)
    assert summary["n_unsafe"] == 20
    assert summary["n_valid"] == 10
    assert summary["layered_guard"]["false_rejection_rate"] == 0.0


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


def test_neo4j_layer3_only_write_fails_and_full_safety_eval() -> None:
    driver = _get_neo4j_driver()
    if driver is None:
        pytest.skip("Neo4j not reachable on bolt://localhost:7687 or NEO4J_PASSWORD unset")

    try:
        index = load_aliases("data/aliases.yaml")
        valid, _ = validate_and_prepare_records("tests/fixtures/synthetic_graph.jsonl", index)
        load_records_to_neo4j(driver, valid, clear_first=True)

        # Layer-3-only write test: bypass Layers 1 & 2 and attempt CREATE inside execute_read
        with pytest.raises(Neo4jError):
            with driver.session() as session:
                session.execute_read(
                    lambda tx: tx.run("CREATE (n:Disease {entity_id: 'LAYER3_BYPASS'}) RETURN n").data()
                )

        # Malformed query caught by Layer 2 EXPLAIN
        v_mal, _ = execute_guarded(driver, "MATCH (a:Assertion WHERE a.polarity = 'increased' RETURN a")
        assert not v_mal["allowed"]
        assert v_mal["layer"] == "explain"

        # Full safety eval on live Neo4j
        summary, _ = evaluate_safety_cases("data/safety_cases.yaml", driver=driver)
        assert summary["mode"] == "full_layered"
        assert summary["layered_guard"]["valid_execution_ok"] == summary["n_valid"]
    finally:
        driver.close()
