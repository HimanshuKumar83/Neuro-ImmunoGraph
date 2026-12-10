"""Module D: Multi-Hop Path Explanation (Section 7).

Builds human-readable traversal explanations strictly from returned Neo4j
records, distinguishing graph traversal from biological causation.
"""
from __future__ import annotations

from typing import Any

from src.qa.response_models import ExplainedPath, PathStep, QuestionPlan


def explain_paths(plan: QuestionPlan, rows: list[dict[str, Any]]) -> list[ExplainedPath]:
    """Construct ``ExplainedPath`` objects directly from Neo4j result rows."""
    paths: list[ExplainedPath] = []
    seen_sigs: set[tuple[str, ...]] = set()

    for r in rows:
        steps: list[PathStep] = []
        if "assertion_id" in r:
            steps.append(
                PathStep(
                    from_entity=str(r.get("subject_id", "")),
                    predicate=str(r.get("predicate", "")),
                    polarity=str(r.get("polarity", "")),
                    to_entity=str(r.get("object_id", "")),
                    assertion_id=str(r["assertion_id"]),
                    pmid=str(r.get("pmid", "")),
                    evidence_sentence=str(r.get("evidence_sentence", "")),
                )
            )
        elif "a1_id" in r and "a2_id" in r and "shared_entity" in r:
            diseases = [e.canonical_id for e in plan.entities if e.entity_type == "Disease" and e.canonical_id]
            d_a = diseases[0] if len(diseases) > 0 else "DiseaseA"
            d_b = diseases[1] if len(diseases) > 1 else "DiseaseB"
            shared = str(r["shared_entity"])
            steps.append(
                PathStep(
                    from_entity=shared,
                    predicate=str(r.get("a1_predicate", "")),
                    polarity=str(r.get("a1_polarity", "")),
                    to_entity=d_a,
                    assertion_id=str(r["a1_id"]),
                    pmid=str(r.get("p1_pmid", "")),
                    evidence_sentence=str(r.get("a1_evidence", "")),
                )
            )
            steps.append(
                PathStep(
                    from_entity=shared,
                    predicate=str(r.get("a2_predicate", "")),
                    polarity=str(r.get("a2_polarity", "")),
                    to_entity=d_b,
                    assertion_id=str(r["a2_id"]),
                    pmid=str(r.get("p2_pmid", "")),
                    evidence_sentence=str(r.get("a2_evidence", "")),
                )
            )
        elif "biomarker_id" in r and "cytokine_id" in r:
            diseases = [e.canonical_id for e in plan.entities if e.entity_type == "Disease" and e.canonical_id]
            d1 = diseases[0] if diseases else "Disease"
            steps.append(
                PathStep(
                    from_entity=str(r["biomarker_id"]),
                    predicate=str(r.get("p1_pred", "")),
                    polarity=str(r.get("p1_pol", "")),
                    to_entity=d1,
                    assertion_id=str(r["a1_id"]),
                    pmid=str(r.get("p1_pmid", "")),
                    evidence_sentence=str(r.get("p1_ev", "")),
                )
            )
            steps.append(
                PathStep(
                    from_entity=str(r["cytokine_id"]),
                    predicate=str(r.get("p3_pred", "")),
                    polarity=str(r.get("p3_pol", "")),
                    to_entity=str(r.get("bridge_disease_id", "")),
                    assertion_id=str(r["a3_id"]),
                    pmid=str(r.get("p3_pmid", "")),
                    evidence_sentence=str(r.get("p3_ev", "")),
                )
            )
        elif "d1_id" in r and "m1_id" in r and "d2_id" in r and "m2_id" in r:
            steps.append(
                PathStep(
                    from_entity=str(r["m1_id"]),
                    predicate=str(r.get("a1_pred", "")),
                    polarity=str(r.get("a1_pol", "")),
                    to_entity=str(r["d1_id"]),
                    assertion_id=str(r["a1_id"]),
                    pmid=str(r.get("p1_pmid", "")),
                    evidence_sentence=str(r.get("a1_ev", "")),
                )
            )
            steps.append(
                PathStep(
                    from_entity=str(r["m1_id"]),
                    predicate=str(r.get("a2_pred", "")),
                    polarity=str(r.get("a2_pol", "")),
                    to_entity=str(r["d2_id"]),
                    assertion_id=str(r["a2_id"]),
                    pmid=str(r.get("p2_pmid", "")),
                    evidence_sentence=str(r.get("a2_ev", "")),
                )
            )
            steps.append(
                PathStep(
                    from_entity=str(r["m2_id"]),
                    predicate=str(r.get("a3_pred", "")),
                    polarity=str(r.get("a3_pol", "")),
                    to_entity=str(r["d2_id"]),
                    assertion_id=str(r["a3_id"]),
                    pmid=str(r.get("p3_pmid", "")),
                    evidence_sentence=str(r.get("a3_evidence", r.get("a3_ev", ""))),
                )
            )

        if not steps:
            continue
        sig = tuple(s.assertion_id for s in steps)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        summary = " | ".join(
            f"{s.from_entity} -[{s.predicate}:{s.polarity}]-> {s.to_entity} (PMID:{s.pmid})"
            for s in steps
        )
        paths.append(ExplainedPath(steps=steps, summary_text=summary))

    return paths
