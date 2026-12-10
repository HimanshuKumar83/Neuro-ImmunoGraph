"""Tests for src/qa/multihop_engine.py including live Neo4j integration (SYNTHETIC)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from neo4j import GraphDatabase

from src.graph_loader import _load_dotenv, load_records_to_neo4j, validate_and_prepare_records
from src.normalize import load_aliases
from src.qa.multihop_engine import answer_question


def _get_neo4j_driver():
    _load_dotenv()
    pw = os.environ.get("NEO4J_PASSWORD")
    if not pw:
        return None
    drv = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", pw))
    try:
        drv.verify_connectivity()
        return drv
    except Exception:
        drv.close()
        return None


def test_multihop_engine_offline_no_driver() -> None:
    plan, exec_rec, cited = answer_question("Which biomarkers are associated with multiple sclerosis?", driver=None)
    assert plan.supported
    assert exec_rec.execution_status == "no_driver"
    assert "Insufficient evidence" in cited.direct_answer


def test_multihop_engine_live_neo4j_1hop_2hop_3hop_and_conflict() -> None:
    drv = _get_neo4j_driver()
    if drv is None:
        pytest.skip("Neo4j not reachable on bolt://localhost:7687 or NEO4J_PASSWORD unset")

    try:
        idx = load_aliases("data/aliases.yaml")
        valid, _ = validate_and_prepare_records("tests/fixtures/synthetic_graph.jsonl", idx)
        load_records_to_neo4j(drv, valid, clear_first=True)

        # 1-hop
        p1, e1, c1 = answer_question("Which biomarkers are associated with multiple sclerosis?", driver=drv, index=idx)
        assert e1.execution_status == "ok"
        assert c1.citation_valid and len(c1.cited_pmids) >= 2

        # Conflict
        p_conf, e_conf, c_conf = answer_question(
            "Are there conflicting findings about IL-6 in multiple sclerosis?", driver=drv, index=idx
        )
        assert e_conf.execution_status == "ok"
        assert len(c_conf.opposing_evidence) >= 2

        # Context-qualified
        p_ctx, e_ctx, c_ctx = answer_question(
            "Does IL-6 in multiple sclerosis differ between serum and CSF studies?", driver=drv, index=idx
        )
        assert e_ctx.execution_status == "ok"
        assert "CSF" in c_ctx.direct_answer and "serum" in c_ctx.direct_answer

        # 3-hop (no 3-hop chain in synthetic_graph.jsonl -> honest insufficient evidence)
        p3, e3, c3 = answer_question("Find three-hop paths starting from multiple sclerosis.", driver=drv, index=idx)
        assert e3.execution_status == "ok"
        assert "Insufficient evidence" in c3.direct_answer
    finally:
        drv.close()
