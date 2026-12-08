# Annotation guidelines (pilot, v0.1)

Annotate `gold_assertions.csv` from `abstracts_to_annotate.csv` (split = test). **Do this before you look
at any model output for these abstracts.** Use only what the abstract text states.

## What to annotate
- One row per **result reported by this study** (analyte, disease/treatment/cell type, predicate, polarity, comparator, context).
- **Do not** annotate background statements ("IL-6 is known to be elevated in ...") or hypotheses. Only the study's own findings.
- If an abstract reports several results (e.g. CSF up, serum unchanged), write **separate rows**.
- If it reports no extractable finding, add one row with predicate `NONE` and leave other fields empty.
- Copy the supporting sentence exactly into `evidence_sentence`.

## Fields
| Field | Rule |
|---|---|
| subject / object | Name as written in the abstract. |
| subject_type | `Cytokine` = cytokines and chemokines (IL-6, TNF-alpha, CXCL13). `Biomarker` = other measured analytes (NfL, GFAP, autoantibodies). One type per analyte. |
| predicate | `LEVEL_CHANGE_IN` (level differs in disease vs comparator), `MODULATED_BY` (level changes under treatment), `SECRETED_BY` (cytokine -> cell type), `ASSOCIATED_WITH_OUTCOME` (level associates with relapse/disability/prognosis). |
| object_type | `Disease`, `Treatment`, or `CellType`. |
| polarity | LEVEL_CHANGE_IN / MODULATED_BY: `increased`, `decreased`, `no_change` (only if the abstract says no significant difference). ASSOCIATED_WITH_OUTCOME: `positive`, `negative`, `none`. SECRETED_BY: `none`. |
| comparator | `healthy_controls`, `other_disease_controls`, `disease_phase_comparison`, `pre_vs_post_treatment`, `other`, `not_reported`. |
| sample_matrix | `CSF`, `serum`, `plasma`, `other`, `not_reported`. |
| assay_platform | `ELISA`, `multiplex`, `SIMOA`, `other`, `not_reported`. |
| disease_phase | `relapse`, `remission`, `acute`, `progressive`, `stable`, `not_reported`. |
| disease_subtype | Short text (RRMS, SPMS, PPMS, AQP4+, ...) or `not_reported`. |

## Hard rules
1. **Never guess context.** If the abstract does not state the sample matrix / assay / phase, use `not_reported`, even if the field usually uses that assay (e.g. NfL is often SIMOA; do not assume).
2. A context value applies to a result only if the text ties it to that result or to the whole study. If a study says "CSF and serum were collected" without saying which result is which, use `not_reported` for that result.
3. Do not infer causation. "Associated with" is not "causes".
4. When unsure, choose `not_reported` / `other` and write the doubt in a notes column you add yourself.
5. Keep a count of how many abstracts you were unsure about; it goes in the limitations section.
