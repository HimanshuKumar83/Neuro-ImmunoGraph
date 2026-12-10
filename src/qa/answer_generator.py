"""Module F: Cited Answer Generation & Citation Validator (Section 9).

Generates structured, provenance-bound answers deterministically from retrieved
Neo4j records, validates every cited PMID against the retrieved set, and
handles insufficient-evidence or unsupported questions safely.
"""
from __future__ import annotations

import re
from typing import Any

from src.qa.response_models import CitedAnswer, EvidenceRecord, ExplainedPath, QuestionPlan

_PMID_RE = re.compile(r"\bPMID[:\s]*([A-Za-z0-9_]+)\b")


def validate_citations(text: str, allowed_pmids: set[str]) -> tuple[bool, list[str]]:
    """Verify every PMID referenced in ``text`` is in ``allowed_pmids``."""
    cited = set(_PMID_RE.findall(text))
    invalid = sorted(p for p in cited if p not in allowed_pmids)
    if invalid:
        return False, [f"Cited PMID(s) not in retrieved Neo4j records: {invalid}"]
    return True, []


def generate_cited_answer(
    plan: QuestionPlan,
    agg: dict[str, Any],
    paths: list[ExplainedPath],
) -> CitedAnswer:
    """Build a deterministic, fully cited ``CitedAnswer`` from aggregated graph evidence."""
    records: list[EvidenceRecord] = agg.get("records", [])
    retrieved_pmids = sorted({r.pmid for r in records if r.pmid})

    if not plan.supported or plan.intent == "unsupported":
        return CitedAnswer(
            question=plan.question,
            intent=plan.intent,
            direct_answer=f"Insufficient / unsupported query: {plan.unsupported_reason}",
            summary="No graph query was executed because the question is unsupported or lacks recognized entities.",
            limitations="Graph traversal requires canonical entities from aliases.yaml and supported read-only intents.",
        )

    if not records:
        return CitedAnswer(
            question=plan.question,
            intent=plan.intent,
            direct_answer="Insufficient evidence in the knowledge graph for this query.",
            summary=f"Executed intent '{plan.intent}' ({plan.required_traversal}), which returned 0 matching assertions.",
            limitations="Absence of graph paths reflects current corpus/extraction coverage, not absence of biological association.",
        )

    supporting: list[EvidenceRecord] = agg.get("supporting", [])
    opposing: list[EvidenceRecord] = agg.get("opposing", [])
    ctx_dep: list[EvidenceRecord] = agg.get("context_dependent", [])
    unresolved: list[EvidenceRecord] = agg.get("unresolved", [])
    corrob: dict[str, dict[str, int]] = agg.get("corroboration_counts", {})

    if plan.intent == "context_qualified_evidence":
        by_mat: dict[str, list[EvidenceRecord]] = agg.get("by_matrix", {})
        mat_parts = [f"{m}: {len(v)} assertion(s)" for m, v in sorted(by_mat.items())]
        direct = (
            f"Retrieved {len(records)} assertion(s) across {len(retrieved_pmids)} PMID(s) "
            f"grouped by sample_matrix ({'; '.join(mat_parts)})."
        )
        if len(by_mat) < 2:
            direct += " Note: fewer than two distinct sample matrices were present for comparison."
    elif plan.intent == "contradictory_evidence":
        c_counts = agg.get("conflict_summary", {}).get("context_aware_counts", {})
        direct = (
            f"Retrieved {len(records)} assertion(s) across {len(retrieved_pmids)} PMID(s). "
            f"Conflict breakdown: genuine={c_counts.get('genuine_conflict', 0)}, "
            f"context_dependent={c_counts.get('context_dependent', 0)}, "
            f"unresolved={c_counts.get('unresolved', 0)}, "
            f"concordant={c_counts.get('concordant', 0)}."
        )
    else:
        entities_str = ", ".join(e.canonical_id for e in plan.entities if e.canonical_id)
        direct = (
            f"Found {len(records)} assertion(s) across {len(retrieved_pmids)} publication(s) "
            f"for [{entities_str}] (traversal depth {plan.traversal_depth})."
        )

    ev_lines = [
        f"- PMID:{r.pmid} | {r.subject_id} -[{r.predicate}:{r.polarity}]-> {r.object_id} "
        f"[matrix={r.sample_matrix}, assay={r.assay_platform}, phase={r.disease_phase}] "
        f"\"{r.evidence_sentence}\""
        for r in records[:10]
    ]
    summary = (
        f"Graph findings ({len(records)} assertions):\n" + "\n".join(ev_lines)
    )

    valid_cites, cite_errs = validate_citations(direct + "\n" + summary, set(retrieved_pmids))

    return CitedAnswer(
        question=plan.question,
        intent=plan.intent,
        direct_answer=direct,
        summary=summary,
        paths=paths,
        supporting_evidence=supporting,
        opposing_evidence=opposing,
        context_dependent_evidence=ctx_dep,
        unresolved_evidence=unresolved,
        cited_pmids=retrieved_pmids,
        corroboration_counts=corrob,
        limitations=(
            "These graph paths represent literature-derived associations from abstracts "
            "and must not be interpreted as causal mechanisms or clinical guidance."
        ),
        citation_valid=valid_cites,
        citation_errors=cite_errs,
    )
