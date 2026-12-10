"""Module E: Evidence Aggregation & Conflict Grouping (Section 8).

Deduplicates only identical source assertions by ``assertion_id``, preserves
separate study citations, reuses ``src/conflicts.py`` for conflict analysis,
and computes transparent corroboration counts (distinct non-review PMIDs per
polarity — never described as biological truth).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.conflicts import analyze_conflicts
from src.evaluate_extraction import NormalizedAssertion
from src.qa.response_models import EvidenceRecord, QuestionPlan


def _records_from_rows(plan: QuestionPlan, rows: list[dict[str, Any]]) -> list[EvidenceRecord]:
    """Extract deduplicated ``EvidenceRecord`` objects from Neo4j query rows."""
    by_id: dict[str, EvidenceRecord] = {}

    for r in rows:
        # 1-hop / neighborhood format
        if "assertion_id" in r:
            aid = str(r["assertion_id"])
            if aid not in by_id:
                by_id[aid] = EvidenceRecord(
                    assertion_id=aid,
                    subject_id=str(r.get("subject_id", "")),
                    subject_type=str(r.get("subject_type", "")),
                    predicate=str(r.get("predicate", "")),
                    object_id=str(r.get("object_id", "")),
                    object_type=str(r.get("object_type", "")),
                    polarity=str(r.get("polarity", "")),
                    comparator=str(r.get("comparator") or "not_reported"),
                    sample_matrix=str(r.get("sample_matrix") or "not_reported"),
                    assay_platform=str(r.get("assay_platform") or "not_reported"),
                    disease_phase=str(r.get("disease_phase") or "not_reported"),
                    disease_subtype=str(r.get("disease_subtype") or "not_reported"),
                    evidence_sentence=str(r.get("evidence_sentence") or ""),
                    pmid=str(r.get("pmid", "")),
                    title=str(r.get("title") or ""),
                    journal=str(r.get("journal") or ""),
                    year=r.get("year"),
                    extracted_at=str(r.get("extracted_at") or ""),
                    model_version=str(r.get("model_version") or ""),
                )
            continue

        # shared_biomarker format (a1 and a2)
        if "a1_id" in r and "a2_id" in r and "shared_entity" in r:
            diseases = [e.canonical_id for e in plan.entities if e.entity_type == "Disease" and e.canonical_id]
            d_a = diseases[0] if len(diseases) > 0 else "DiseaseA"
            d_b = diseases[1] if len(diseases) > 1 else "DiseaseB"
            for prefix, obj in (("a1", d_a), ("a2", d_b)):
                aid = str(r[f"{prefix}_id"])
                if aid not in by_id:
                    by_id[aid] = EvidenceRecord(
                        assertion_id=aid,
                        subject_id=str(r["shared_entity"]),
                        subject_type=str(r.get("shared_type", "")),
                        predicate=str(r.get(f"{prefix}_predicate", "")),
                        object_id=obj,
                        object_type="Disease",
                        polarity=str(r.get(f"{prefix}_polarity", "")),
                        comparator=str(r.get(f"{prefix}_comparator") or "not_reported"),
                        sample_matrix=str(r.get(f"{prefix}_matrix") or "not_reported"),
                        assay_platform=str(r.get(f"{prefix}_assay") or "not_reported"),
                        disease_phase=str(r.get(f"{prefix}_phase") or "not_reported"),
                        disease_subtype=str(r.get(f"{prefix}_subtype") or "not_reported"),
                        evidence_sentence=str(r.get(f"{prefix}_evidence") or ""),
                        pmid=str(r.get(f"{prefix[:-1]}_pmid" if prefix == "a1" else "p2_pmid", "") if False else r.get("p1_pmid" if prefix == "a1" else "p2_pmid", "")),
                        title=str(r.get("p1_title" if prefix == "a1" else "p2_title") or ""),
                        journal=str(r.get("p1_journal" if prefix == "a1" else "p2_journal") or ""),
                        year=r.get("p1_year" if prefix == "a1" else "p2_year"),
                        extracted_at=str(r.get(f"{prefix}_extracted_at") or ""),
                        model_version=str(r.get(f"{prefix}_model") or ""),
                    )
            continue

        # disease_biomarker_cytokine format (a1, a3)
        if "biomarker_id" in r and "cytokine_id" in r:
            diseases = [e.canonical_id for e in plan.entities if e.entity_type == "Disease" and e.canonical_id]
            d1 = diseases[0] if diseases else "Disease"
            for aid_k, subj_k, obj_val, pred_k, pol_k, pmid_k, ev_k in (
                ("a1_id", "biomarker_id", d1, "p1_pred", "p1_pol", "p1_pmid", "p1_ev"),
                ("a3_id", "cytokine_id", str(r.get("bridge_disease_id", "")), "p3_pred", "p3_pol", "p3_pmid", "p3_ev"),
            ):
                aid = str(r[aid_k])
                if aid not in by_id:
                    by_id[aid] = EvidenceRecord(
                        assertion_id=aid,
                        subject_id=str(r[subj_k]),
                        predicate=str(r[pred_k]),
                        object_id=obj_val,
                        polarity=str(r[pol_k]),
                        evidence_sentence=str(r.get(ev_k) or ""),
                        pmid=str(r[pmid_k]),
                    )
            continue

        # three_hop_discovery format (a1, a2, a3)
        if "d1_id" in r and "m1_id" in r and "d2_id" in r and "m2_id" in r:
            for aid_k, s_k, o_k, pred_k, pol_k, ev_k, pmid_k in (
                ("a1_id", "m1_id", "d1_id", "a1_pred", "a1_pol", "a1_ev", "p1_pmid"),
                ("a2_id", "m1_id", "d2_id", "a2_pred", "a2_pol", "a2_ev", "p2_pmid"),
                ("a3_id", "m2_id", "d2_id", "a3_pred", "a3_pol", "a3_ev", "p3_pmid"),
            ):
                aid = str(r[aid_k])
                if aid not in by_id:
                    by_id[aid] = EvidenceRecord(
                        assertion_id=aid,
                        subject_id=str(r[s_k]),
                        predicate=str(r[pred_k]),
                        object_id=str(r[o_k]),
                        polarity=str(r[pol_k]),
                        evidence_sentence=str(r.get(ev_k) or ""),
                        pmid=str(r[pmid_k]),
                    )

    return list(by_id.values())


def aggregate_evidence(
    plan: QuestionPlan,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Group deduplicated evidence into supporting/opposing/context-dependent/unresolved."""
    records = _records_from_rows(plan, rows)
    if not records:
        return {
            "records": [],
            "supporting": [],
            "opposing": [],
            "context_dependent": [],
            "unresolved": [],
            "conflict_summary": {},
            "corroboration_counts": {},
            "by_matrix": {},
        }

    norm_assertions = [
        NormalizedAssertion(
            pmid=rec.pmid,
            subject_raw=rec.subject_id,
            object_raw=rec.object_id,
            subject_id=rec.subject_id,
            object_id=rec.object_id,
            subject_type=rec.subject_type or "Biomarker",
            object_type=rec.object_type or "Disease",
            predicate=rec.predicate,
            polarity=rec.polarity,
            comparator=rec.comparator,
            sample_matrix=rec.sample_matrix,
            assay_platform=rec.assay_platform,
            disease_phase=rec.disease_phase,
            disease_subtype=rec.disease_subtype,
            evidence_sentence=rec.evidence_sentence,
        )
        for rec in records
    ]
    pair_rows, _, summary, _ = analyze_conflicts(norm_assertions)

    # Track which PMID+polarity participated in conflict classes
    flagged_classes_by_pmid_pol: dict[tuple[str, str], set[str]] = defaultdict(set)
    for pr in pair_rows:
        cls = pr["classification"]
        if cls != "concordant":
            flagged_classes_by_pmid_pol[(pr["pmid_a"], pr["polarity_a"])].add(cls)
            flagged_classes_by_pmid_pol[(pr["pmid_b"], pr["polarity_b"])].add(cls)

    supporting: list[EvidenceRecord] = []
    opposing: list[EvidenceRecord] = []
    context_dependent: list[EvidenceRecord] = []
    unresolved: list[EvidenceRecord] = []

    corrob: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    by_matrix: dict[str, list[EvidenceRecord]] = defaultdict(list)

    for rec in records:
        pair_key = f"{rec.subject_id} -[{rec.predicate}]-> {rec.object_id}"
        corrob[pair_key][rec.polarity].add(rec.pmid)
        by_matrix[rec.sample_matrix].append(rec)

        classes = flagged_classes_by_pmid_pol.get((rec.pmid, rec.polarity.lower()), set())
        if "genuine_conflict" in classes or "genuine_nonconcordant" in classes:
            rec.conflict_group = "opposing"
            opposing.append(rec)
        elif "context_dependent" in classes:
            rec.conflict_group = "context_dependent"
            context_dependent.append(rec)
        elif "unresolved" in classes:
            rec.conflict_group = "unresolved"
            unresolved.append(rec)
        else:
            rec.conflict_group = "supporting"
            supporting.append(rec)

    corrob_counts = {
        k: {pol: len(pmids) for pol, pmids in sorted(v.items())}
        for k, v in sorted(corrob.items())
    }

    return {
        "records": records,
        "supporting": supporting,
        "opposing": opposing,
        "context_dependent": context_dependent,
        "unresolved": unresolved,
        "conflict_summary": summary,
        "corroboration_counts": corrob_counts,
        "by_matrix": dict(by_matrix),
    }
