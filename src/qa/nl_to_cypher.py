"""Module C: Schema-Constrained Natural-Language-to-Cypher Engine (Section 6).

Translates a structured ``QuestionPlan`` into a parameterized Cypher template
and executes it strictly through ``src/cypher_guard.execute_guarded``.
Records full query transparency metadata for every execution.
"""
from __future__ import annotations

import time
from typing import Any

from src.cypher_guard import execute_guarded, static_guard
from src.qa.cypher_templates import TEMPLATES
from src.qa.response_models import CypherExecutionRecord, QuestionPlan


def build_query_and_params(plan: QuestionPlan) -> tuple[str, str, dict[str, Any]]:
    """Select a parameterized Cypher template and bind parameters from ``plan``."""
    if not plan.supported or plan.intent == "unsupported":
        raise ValueError(f"Unsupported question plan: {plan.unsupported_reason}")

    diseases = [e.canonical_id for e in plan.entities if e.entity_type == "Disease" and e.canonical_id]
    analytes = [e.canonical_id for e in plan.entities if e.entity_type in ("Cytokine", "Biomarker") and e.canonical_id]
    others = [e.canonical_id for e in plan.entities if e.entity_type in ("Treatment", "CellType") and e.canonical_id]
    all_ids = [e.canonical_id for e in plan.entities if e.canonical_id]

    if plan.intent == "disease_biomarker_lookup" and diseases:
        tpl = TEMPLATES["disease_biomarker_lookup"]
        return tpl.name, tpl.cypher, {"disease_id": diseases[0]}

    if plan.intent == "disease_biomarker_cytokine" and diseases:
        tpl = TEMPLATES["disease_biomarker_cytokine"]
        return tpl.name, tpl.cypher, {"disease_id": diseases[0]}

    if plan.intent == "shared_biomarker" and len(diseases) >= 2:
        tpl = TEMPLATES["shared_biomarker"]
        return tpl.name, tpl.cypher, {"disease_a": diseases[0], "disease_b": diseases[1]}

    if plan.intent in ("cross_study_evidence", "context_qualified_evidence", "contradictory_evidence"):
        if analytes and (diseases or others):
            target = (diseases + others)[0]
            tpl = TEMPLATES["cross_study_evidence"]
            return tpl.name, tpl.cypher, {"subject_id": analytes[0], "object_id": target}
        tpl = TEMPLATES["entity_neighborhood"]
        return tpl.name, tpl.cypher, {"entity_ids": all_ids}

    if plan.intent == "three_hop_discovery" and diseases:
        tpl = TEMPLATES["three_hop_discovery"]
        return tpl.name, tpl.cypher, {"disease_id": diseases[0]}

    tpl = TEMPLATES["entity_neighborhood"]
    return tpl.name, tpl.cypher, {"entity_ids": all_ids}


def run_guarded_plan(
    plan: QuestionPlan,
    driver: Any,
    database: str = "neo4j",
    timeout_s: float = 5.0,
) -> tuple[CypherExecutionRecord, list[dict[str, Any]]]:
    """Build parameterized Cypher, validate with 3-layer guard, and execute read-only."""
    t0 = time.perf_counter()
    if not plan.supported:
        rec = CypherExecutionRecord(
            question=plan.question,
            intent=plan.intent,
            entities=plan.entities,
            template_name="none",
            cypher="",
            params={},
            guard_verdict={"allowed": False, "layer": "none", "reason": plan.unsupported_reason},
            execution_status="unsupported",
            returned_count=0,
            execution_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        return rec, []

    tpl_name, cypher, params = build_query_and_params(plan)
    if driver is None:
        v1 = static_guard(cypher)
        rec = CypherExecutionRecord(
            question=plan.question,
            intent=plan.intent,
            entities=plan.entities,
            template_name=tpl_name,
            cypher=cypher,
            params=params,
            guard_verdict=v1,
            execution_status="no_driver",
            returned_count=0,
            execution_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        return rec, []

    verdict, rows = execute_guarded(driver, cypher, params=params, database=database, timeout_s=timeout_s)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    status = "ok" if verdict["allowed"] else f"blocked_{verdict['layer']}"

    rec = CypherExecutionRecord(
        question=plan.question,
        intent=plan.intent,
        entities=plan.entities,
        template_name=tpl_name,
        cypher=verdict.get("query", cypher),
        params=params,
        guard_verdict=verdict,
        execution_status=status,
        returned_count=len(rows),
        execution_ms=elapsed_ms,
    )
    return rec, rows
