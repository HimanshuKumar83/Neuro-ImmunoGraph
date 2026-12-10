"""Pydantic data models for Phase 7 Multi-Hop Question Answering."""
from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

SupportedIntent = Literal[
    "disease_biomarker_lookup",
    "disease_biomarker_cytokine",
    "shared_biomarker",
    "cross_study_evidence",
    "contradictory_evidence",
    "context_qualified_evidence",
    "entity_neighborhood",
    "three_hop_discovery",
    "unsupported",
]


class ExtractedEntity(BaseModel):
    surface: str
    canonical_id: Optional[str] = None
    entity_type: Optional[str] = None


class QuestionPlan(BaseModel):
    question: str
    intent: SupportedIntent
    entities: list[ExtractedEntity] = Field(default_factory=list)
    unmatched_mentions: list[str] = Field(default_factory=list)
    traversal_depth: int = 1
    required_traversal: str = ""
    context_filter_matrices: list[str] = Field(default_factory=list)
    supported: bool = True
    unsupported_reason: str = ""


class CypherExecutionRecord(BaseModel):
    question: str
    intent: SupportedIntent
    entities: list[ExtractedEntity]
    template_name: str
    cypher: str
    params: dict[str, Any]
    guard_verdict: dict[str, Any]
    execution_status: str
    returned_count: int
    execution_ms: float


class EvidenceRecord(BaseModel):
    assertion_id: str
    subject_id: str
    subject_type: str = ""
    predicate: str
    object_id: str
    object_type: str = ""
    polarity: str
    comparator: str = "not_reported"
    sample_matrix: str = "not_reported"
    assay_platform: str = "not_reported"
    disease_phase: str = "not_reported"
    disease_subtype: str = "not_reported"
    evidence_sentence: str = ""
    pmid: str
    title: str = ""
    journal: str = ""
    year: Optional[int] = None
    extracted_at: str = ""
    model_version: str = ""
    conflict_group: str = "supporting"


class PathStep(BaseModel):
    from_entity: str
    predicate: str
    polarity: str
    to_entity: str
    assertion_id: str
    pmid: str
    evidence_sentence: str


class ExplainedPath(BaseModel):
    steps: list[PathStep]
    summary_text: str


class CitedAnswer(BaseModel):
    question: str
    intent: SupportedIntent
    direct_answer: str
    summary: str
    paths: list[ExplainedPath] = Field(default_factory=list)
    supporting_evidence: list[EvidenceRecord] = Field(default_factory=list)
    opposing_evidence: list[EvidenceRecord] = Field(default_factory=list)
    context_dependent_evidence: list[EvidenceRecord] = Field(default_factory=list)
    unresolved_evidence: list[EvidenceRecord] = Field(default_factory=list)
    cited_pmids: list[str] = Field(default_factory=list)
    corroboration_counts: dict[str, dict[str, int]] = Field(default_factory=dict)
    limitations: str = ""
    citation_valid: bool = True
    citation_errors: list[str] = Field(default_factory=list)
