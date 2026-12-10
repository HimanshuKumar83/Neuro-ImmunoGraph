"""Module A: Deterministic Natural-Language Question Processor (Section 4).

Extracts and normalizes biomedical entities using ``src/normalize.py`` and
``data/aliases.yaml``, classifies intent, determines traversal depth, and flags
empty, ambiguous, unknown-entity, or unsupported questions without guessing.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from src.normalize import AliasIndex, canonicalize_surface, load_aliases
from src.qa.response_models import ExtractedEntity, QuestionPlan, SupportedIntent

_MATRIX_CUES = {
    "CSF": re.compile(r"\b(csf|cerebrospinal fluid)\b", re.I),
    "serum": re.compile(r"\bserum\b", re.I),
    "plasma": re.compile(r"\bplasma\b", re.I),
}


def extract_entities_from_question(
    question: str, index: AliasIndex
) -> list[ExtractedEntity]:
    """Deterministically match canonical entities from ``index`` in ``question``."""
    q_canon = canonicalize_surface(question)
    if not q_canon:
        return []

    candidates: list[tuple[int, int, str, str, str]] = []
    for cid, entry in index.entries.items():
        surfaces = {canonicalize_surface(s) for s in (cid, entry.preferred_name, *entry.aliases)}
        surfaces.discard("")
        for surf in sorted(surfaces, key=len, reverse=True):
            pat = re.compile(rf"\b{re.escape(surf)}\b")
            for m in pat.finditer(q_canon):
                candidates.append((m.start(), m.end(), surf, cid, entry.entity_type))

    # Greedy longest-span non-overlapping selection
    candidates.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    selected: list[tuple[int, int, ExtractedEntity]] = []
    for start, end, surf, cid, etype in candidates:
        if any(not (end <= s or start >= e) for s, e, _ in selected):
            continue
        selected.append(
            (start, end, ExtractedEntity(surface=surf, canonical_id=cid, entity_type=etype))
        )

    selected.sort(key=lambda x: x[0])
    # Deduplicate by canonical_id preserving order of appearance
    seen: set[str] = set()
    out: list[ExtractedEntity] = []
    for _, _, ent in selected:
        if ent.canonical_id and ent.canonical_id not in seen:
            seen.add(ent.canonical_id)
            out.append(ent)
    return out


def _detect_unmatched_disease_mentions(question: str, matched: list[ExtractedEntity]) -> list[str]:
    """Detect common out-of-dictionary disease phrases (e.g. 'autoimmune encephalitis')."""
    q_low = question.lower()
    matched_surfs = {e.surface.lower() for e in matched}
    known_extra_phrases = (
        "autoimmune encephalitis",
        "behcet's disease",
        "behcet disease",
        "myasthenia gravis",
        "parkinson's disease",
        "alzheimer's disease",
    )
    unmatched: list[str] = []
    for phrase in known_extra_phrases:
        if phrase in q_low and phrase not in matched_surfs:
            unmatched.append(phrase)
    return unmatched


def process_question(
    question: str,
    aliases_path: str | Path = "data/aliases.yaml",
    index: Optional[AliasIndex] = None,
) -> QuestionPlan:
    """Parse ``question`` into a validated ``QuestionPlan``."""
    q = (question or "").strip()
    if not q:
        return QuestionPlan(
            question="",
            intent="unsupported",
            supported=False,
            unsupported_reason="Empty question.",
        )

    idx = index or load_aliases(aliases_path)
    entities = extract_entities_from_question(q, idx)
    unmatched = _detect_unmatched_disease_mentions(q, entities)
    q_low = q.lower()

    diseases = [e for e in entities if e.entity_type == "Disease"]
    analytes = [e for e in entities if e.entity_type in ("Cytokine", "Biomarker")]
    treatments = [e for e in entities if e.entity_type == "Treatment"]
    cells = [e for e in entities if e.entity_type == "CellType"]

    matrices = [m_name for m_name, pat in _MATRIX_CUES.items() if pat.search(q)]

    if not entities:
        reason = (
            f"Unrecognized or out-of-dictionary entities: {unmatched}"
            if unmatched
            else "No known entities from aliases.yaml were found in the question."
        )
        return QuestionPlan(
            question=q,
            intent="unsupported",
            entities=[],
            unmatched_mentions=unmatched,
            supported=False,
            unsupported_reason=reason,
        )

    # Check for explicit unsupported/out-of-scope causal or clinical advice questions
    if any(k in q_low for k in ("should i prescribe", "dosage", "cure ", "cause of death", "diagnose me")):
        return QuestionPlan(
            question=q,
            intent="unsupported",
            entities=entities,
            unmatched_mentions=unmatched,
            supported=False,
            unsupported_reason="Clinical/medical advice questions are outside the scope of this literature pilot.",
        )

    # 1. Shared biomarker between two diseases
    if any(k in q_low for k in ("shared", "common between", "both ")) and (len(diseases) >= 2 or (len(diseases) == 1 and unmatched)):
        if unmatched:
            return QuestionPlan(
                question=q,
                intent="shared_biomarker",
                entities=entities,
                unmatched_mentions=unmatched,
                traversal_depth=2,
                required_traversal="Disease A <- Assertion -> Biomarker/Cytokine <- Assertion -> Disease B",
                supported=False,
                unsupported_reason=f"Out-of-dictionary entity in shared query: {unmatched}",
            )
        return QuestionPlan(
            question=q,
            intent="shared_biomarker",
            entities=entities,
            traversal_depth=2,
            required_traversal=f"{diseases[0].canonical_id} <-> Biomarker/Cytokine <-> {diseases[1].canonical_id}",
        )

    # 2. Three-hop discovery
    if any(k in q_low for k in ("three-hop", "3-hop", "three hop", "indirectly connected", "chain")):
        return QuestionPlan(
            question=q,
            intent="three_hop_discovery",
            entities=entities,
            traversal_depth=3,
            required_traversal="Entity -> Assertion -> Entity2 -> Assertion -> Entity3 -> Assertion -> Entity4",
        )

    # 3. Context-qualified comparison (e.g., serum vs CSF)
    if (len(matrices) >= 2 or any(k in q_low for k in ("differ between", "sample matrix", "csf vs", "serum vs"))) and analytes and diseases:
        return QuestionPlan(
            question=q,
            intent="context_qualified_evidence",
            entities=entities,
            traversal_depth=1,
            required_traversal=f"{analytes[0].canonical_id} -> {diseases[0].canonical_id} (grouped by sample_matrix)",
            context_filter_matrices=matrices,
        )

    # 4. Contradictory / conflicting findings
    if any(k in q_low for k in ("conflict", "contradict", "disagree", "opposing", "inconsistent")):
        return QuestionPlan(
            question=q,
            intent="contradictory_evidence",
            entities=entities,
            traversal_depth=1,
            required_traversal="Comparable cross-study assertions for conflict classification",
        )

    # 5. Two-hop disease -> biomarker -> cytokine / cell / treatment
    if (
        len(diseases) >= 1
        and not analytes
        and any(k in q_low for k in ("cytokine", "connected to biomarkers", "implicated in", "related to biomarkers"))
        and ("biomarker" in q_low and "cytokine" in q_low)
    ):
        return QuestionPlan(
            question=q,
            intent="disease_biomarker_cytokine",
            entities=entities,
            traversal_depth=2,
            required_traversal=f"{diseases[0].canonical_id} <-> Biomarker <-> Cytokine",
        )

    # 6. Multi-entity neighborhood exploration (3+ entities or multiple analytes + disease)
    if len(entities) >= 3 or (len(analytes) >= 2 and len(diseases) >= 1):
        return QuestionPlan(
            question=q,
            intent="entity_neighborhood",
            entities=entities,
            traversal_depth=2,
            required_traversal="Subgraph neighborhood connecting requested entities",
        )

    # 7. Cross-study evidence for specific pair (analyte + disease/treatment/cell)
    if len(analytes) >= 1 and (len(diseases) >= 1 or len(treatments) >= 1 or len(cells) >= 1):
        target = (diseases + treatments + cells)[0]
        return QuestionPlan(
            question=q,
            intent="cross_study_evidence",
            entities=entities,
            traversal_depth=1,
            required_traversal=f"{analytes[0].canonical_id} -> {target.canonical_id}",
        )

    # 8. Disease -> biomarker/cytokine lookup
    if len(diseases) >= 1:
        return QuestionPlan(
            question=q,
            intent="disease_biomarker_lookup",
            entities=entities,
            traversal_depth=1,
            required_traversal=f"{diseases[0].canonical_id} <- Assertion -> Biomarker/Cytokine",
        )

    # 9. Single analyte/treatment/cell lookup -> neighborhood
    return QuestionPlan(
        question=q,
        intent="entity_neighborhood",
        entities=entities,
        traversal_depth=1,
        required_traversal=f"Assertions involving {entities[0].canonical_id}",
    )
