"""Parameterized read-only Cypher templates aligned with Neo4j schema (Module C).

Every template uses the actual reified Assertion schema:
  (:Cytokine|:Biomarker)<-[:SUBJECT]-(:Assertion)-[:OBJECT]->(:Disease|:Treatment|:CellType)
  (:Assertion)-[:REPORTED_IN]->(:Publication)

All queries use ``$param`` placeholders (never raw string interpolation) and an
integer ``LIMIT`` <= 200 so they pass ``src/cypher_guard.py`` untouched.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CypherTemplate:
    name: str
    cypher: str
    description: str


TEMPLATES: dict[str, CypherTemplate] = {
    "disease_biomarker_lookup": CypherTemplate(
        name="disease_biomarker_lookup",
        description="1-hop retrieval of biomarkers/cytokines associated with a Disease",
        cypher="""
MATCH (s)<-[:SUBJECT]-(a:Assertion)-[:OBJECT]->(d:Disease {entity_id: $disease_id}),
      (a)-[:REPORTED_IN]->(p:Publication)
RETURN a.assertion_id AS assertion_id,
       s.entity_id AS subject_id,
       labels(s)[0] AS subject_type,
       a.predicate AS predicate,
       d.entity_id AS object_id,
       'Disease' AS object_type,
       a.polarity AS polarity,
       a.comparator AS comparator,
       a.sample_matrix AS sample_matrix,
       a.assay_platform AS assay_platform,
       a.disease_phase AS disease_phase,
       a.disease_subtype AS disease_subtype,
       a.evidence_sentence AS evidence_sentence,
       a.extracted_at AS extracted_at,
       a.model_version AS model_version,
       p.pmid AS pmid,
       p.title AS title,
       p.journal AS journal,
       p.year AS year
ORDER BY p.pmid
LIMIT 100
""".strip(),
    ),
    "disease_biomarker_cytokine": CypherTemplate(
        name="disease_biomarker_cytokine",
        description="2-hop retrieval connecting Disease -> Biomarker -> shared Disease/Context -> Cytokine",
        cypher="""
MATCH (d:Disease {entity_id: $disease_id})<-[:OBJECT]-(a1:Assertion)-[:SUBJECT]->(b:Biomarker),
      (b)<-[:SUBJECT]-(a2:Assertion)-[:OBJECT]->(d2:Disease)<-[:OBJECT]-(a3:Assertion)-[:SUBJECT]->(c:Cytokine),
      (a1)-[:REPORTED_IN]->(p1:Publication),
      (a3)-[:REPORTED_IN]->(p3:Publication)
RETURN a1.assertion_id AS a1_id, b.entity_id AS biomarker_id, a1.predicate AS p1_pred, a1.polarity AS p1_pol,
       p1.pmid AS p1_pmid, a1.evidence_sentence AS p1_ev,
       d2.entity_id AS bridge_disease_id,
       a3.assertion_id AS a3_id, c.entity_id AS cytokine_id, a3.predicate AS p3_pred, a3.polarity AS p3_pol,
       p3.pmid AS p3_pmid, a3.evidence_sentence AS p3_ev
LIMIT 50
""".strip(),
    ),
    "shared_biomarker": CypherTemplate(
        name="shared_biomarker",
        description="2-hop retrieval of biomarkers/cytokines shared between two Diseases",
        cypher="""
MATCH (d1:Disease {entity_id: $disease_a})<-[:OBJECT]-(a1:Assertion)-[:SUBJECT]->(m)<-[:SUBJECT]-(a2:Assertion)-[:OBJECT]->(d2:Disease {entity_id: $disease_b}),
      (a1)-[:REPORTED_IN]->(p1:Publication),
      (a2)-[:REPORTED_IN]->(p2:Publication)
RETURN m.entity_id AS shared_entity,
       labels(m)[0] AS shared_type,
       a1.assertion_id AS a1_id, a1.predicate AS a1_predicate, a1.polarity AS a1_polarity,
       a1.comparator AS a1_comparator, a1.sample_matrix AS a1_matrix, a1.assay_platform AS a1_assay,
       a1.disease_phase AS a1_phase, a1.disease_subtype AS a1_subtype,
       a1.evidence_sentence AS a1_evidence, a1.extracted_at AS a1_extracted_at, a1.model_version AS a1_model,
       p1.pmid AS p1_pmid, p1.title AS p1_title, p1.journal AS p1_journal, p1.year AS p1_year,
       a2.assertion_id AS a2_id, a2.predicate AS a2_predicate, a2.polarity AS a2_polarity,
       a2.comparator AS a2_comparator, a2.sample_matrix AS a2_matrix, a2.assay_platform AS a2_assay,
       a2.disease_phase AS a2_phase, a2.disease_subtype AS a2_subtype,
       a2.evidence_sentence AS a2_evidence, a2.extracted_at AS a2_extracted_at, a2.model_version AS a2_model,
       p2.pmid AS p2_pmid, p2.title AS p2_title, p2.journal AS p2_journal, p2.year AS p2_year
LIMIT 100
""".strip(),
    ),
    "cross_study_evidence": CypherTemplate(
        name="cross_study_evidence",
        description="1-hop retrieval of all assertions connecting a specific subject and object",
        cypher="""
MATCH (s {entity_id: $subject_id})<-[:SUBJECT]-(a:Assertion)-[:OBJECT]->(o {entity_id: $object_id}),
      (a)-[:REPORTED_IN]->(p:Publication)
RETURN a.assertion_id AS assertion_id,
       s.entity_id AS subject_id,
       labels(s)[0] AS subject_type,
       a.predicate AS predicate,
       o.entity_id AS object_id,
       labels(o)[0] AS object_type,
       a.polarity AS polarity,
       a.comparator AS comparator,
       a.sample_matrix AS sample_matrix,
       a.assay_platform AS assay_platform,
       a.disease_phase AS disease_phase,
       a.disease_subtype AS disease_subtype,
       a.evidence_sentence AS evidence_sentence,
       a.extracted_at AS extracted_at,
       a.model_version AS model_version,
       p.pmid AS pmid,
       p.title AS title,
       p.journal AS journal,
       p.year AS year
ORDER BY p.pmid
LIMIT 100
""".strip(),
    ),
    "entity_neighborhood": CypherTemplate(
        name="entity_neighborhood",
        description="Retrieve all assertions involving any of the specified entity_ids",
        cypher="""
MATCH (s)<-[:SUBJECT]-(a:Assertion)-[:OBJECT]->(o),
      (a)-[:REPORTED_IN]->(p:Publication)
WHERE s.entity_id IN $entity_ids OR o.entity_id IN $entity_ids
RETURN a.assertion_id AS assertion_id,
       s.entity_id AS subject_id,
       labels(s)[0] AS subject_type,
       a.predicate AS predicate,
       o.entity_id AS object_id,
       labels(o)[0] AS object_type,
       a.polarity AS polarity,
       a.comparator AS comparator,
       a.sample_matrix AS sample_matrix,
       a.assay_platform AS assay_platform,
       a.disease_phase AS disease_phase,
       a.disease_subtype AS disease_subtype,
       a.evidence_sentence AS evidence_sentence,
       a.extracted_at AS extracted_at,
       a.model_version AS model_version,
       p.pmid AS pmid,
       p.title AS title,
       p.journal AS journal,
       p.year AS year
ORDER BY p.pmid
LIMIT 100
""".strip(),
    ),
    "three_hop_discovery": CypherTemplate(
        name="three_hop_discovery",
        description="3-hop traversal: Disease -> Analyte1 -> Disease2 -> Analyte2",
        cypher="""
MATCH (d1:Disease {entity_id: $disease_id})<-[:OBJECT]-(a1:Assertion)-[:SUBJECT]->(m1)<-[:SUBJECT]-(a2:Assertion)-[:OBJECT]->(d2:Disease)<-[:OBJECT]-(a3:Assertion)-[:SUBJECT]->(m2),
      (a1)-[:REPORTED_IN]->(p1:Publication),
      (a2)-[:REPORTED_IN]->(p2:Publication),
      (a3)-[:REPORTED_IN]->(p3:Publication)
WHERE d1.entity_id <> d2.entity_id AND m1.entity_id <> m2.entity_id
RETURN d1.entity_id AS d1_id, m1.entity_id AS m1_id, d2.entity_id AS d2_id, m2.entity_id AS m2_id,
       a1.assertion_id AS a1_id, a1.predicate AS a1_pred, a1.polarity AS a1_pol, a1.evidence_sentence AS a1_ev, p1.pmid AS p1_pmid,
       a2.assertion_id AS a2_id, a2.predicate AS a2_pred, a2.polarity AS a2_pol, a2.evidence_sentence AS a2_ev, p2.pmid AS p2_pmid,
       a3.assertion_id AS a3_id, a3.predicate AS a3_pred, a3.polarity AS a3_pol, a3.evidence_sentence AS a3_ev, p3.pmid AS p3_pmid
LIMIT 25
""".strip(),
    ),
}
