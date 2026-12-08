// Cross-study conflict classification in pure Cypher (reproduces src/conflicts.py)
// Comparable pairs share (subject_id, predicate, object_id, comparator) with p1.pmid < p2.pmid.
MATCH (s)<-[:SUBJECT]-(a1:Assertion)-[:OBJECT]->(o),
      (a1)-[:REPORTED_IN]->(p1:Publication),
      (s)<-[:SUBJECT]-(a2:Assertion)-[:OBJECT]->(o),
      (a2)-[:REPORTED_IN]->(p2:Publication)
WHERE a1.predicate = a2.predicate
  AND toLower(a1.comparator) = toLower(a2.comparator)
  AND p1.pmid < p2.pmid
WITH a1, a2,
     toLower(a1.polarity) AS pol1,
     toLower(a2.polarity) AS pol2,
     [
       CASE
         WHEN (toLower(coalesce(a1.sample_matrix, 'not_reported')) IN ['not_reported', ''])
          AND (toLower(coalesce(a2.sample_matrix, 'not_reported')) IN ['not_reported', '']) THEN 'equal_not_reported'
         WHEN (toLower(coalesce(a1.sample_matrix, 'not_reported')) IN ['not_reported', ''])
           OR (toLower(coalesce(a2.sample_matrix, 'not_reported')) IN ['not_reported', '']) THEN 'unknown'
         WHEN toLower(a1.sample_matrix) = toLower(a2.sample_matrix) THEN 'equal_reported'
         ELSE 'differ_both_reported'
       END,
       CASE
         WHEN (toLower(coalesce(a1.assay_platform, 'not_reported')) IN ['not_reported', ''])
          AND (toLower(coalesce(a2.assay_platform, 'not_reported')) IN ['not_reported', '']) THEN 'equal_not_reported'
         WHEN (toLower(coalesce(a1.assay_platform, 'not_reported')) IN ['not_reported', ''])
           OR (toLower(coalesce(a2.assay_platform, 'not_reported')) IN ['not_reported', '']) THEN 'unknown'
         WHEN toLower(a1.assay_platform) = toLower(a2.assay_platform) THEN 'equal_reported'
         ELSE 'differ_both_reported'
       END,
       CASE
         WHEN (toLower(coalesce(a1.disease_phase, 'not_reported')) IN ['not_reported', ''])
          AND (toLower(coalesce(a2.disease_phase, 'not_reported')) IN ['not_reported', '']) THEN 'equal_not_reported'
         WHEN (toLower(coalesce(a1.disease_phase, 'not_reported')) IN ['not_reported', ''])
           OR (toLower(coalesce(a2.disease_phase, 'not_reported')) IN ['not_reported', '']) THEN 'unknown'
         WHEN toLower(a1.disease_phase) = toLower(a2.disease_phase) THEN 'equal_reported'
         ELSE 'differ_both_reported'
       END,
       CASE
         WHEN (toLower(coalesce(a1.disease_subtype, 'not_reported')) IN ['not_reported', ''])
          AND (toLower(coalesce(a2.disease_subtype, 'not_reported')) IN ['not_reported', '']) THEN 'equal_not_reported'
         WHEN (toLower(coalesce(a1.disease_subtype, 'not_reported')) IN ['not_reported', ''])
           OR (toLower(coalesce(a2.disease_subtype, 'not_reported')) IN ['not_reported', '']) THEN 'unknown'
         WHEN toLower(a1.disease_subtype) = toLower(a2.disease_subtype) THEN 'equal_reported'
         ELSE 'differ_both_reported'
       END
     ] AS q_statuses
WITH pol1, pol2, q_statuses,
     CASE
       WHEN pol1 = pol2 THEN 'concordant'
       WHEN (pol1 IN ['increased', 'decreased'] AND pol2 IN ['increased', 'decreased'])
         OR (pol1 IN ['positive', 'negative'] AND pol2 IN ['positive', 'negative']) THEN 'opposing'
       ELSE 'non_concordant'
     END AS pol_rel
WITH CASE
       WHEN pol_rel = 'concordant' THEN 'concordant'
       WHEN 'differ_both_reported' IN q_statuses THEN 'context_dependent'
       WHEN 'unknown' IN q_statuses OR 'equal_not_reported' IN q_statuses THEN 'unresolved'
       WHEN pol_rel = 'opposing' THEN 'genuine_conflict'
       ELSE 'genuine_nonconcordant'
     END AS classification
RETURN classification, count(*) AS count
ORDER BY classification;
