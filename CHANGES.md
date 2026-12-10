# Prompt, Rule, and Alias Change Log

All changes are developed on `dev` outputs (5 abstracts) and synthetic fixtures only.

## 2026-12-08 (Iteration 1 — Dev-informed fixes)
- **`extract.py` (`SCHEMA_PROMPT`)**:
  - Clarified `disease_phase`: emit only if the abstract explicitly states `relapse`, `remission`, `acute`, `progressive`, or `stable` for the measured group; `RRMS`/`SPMS`/`PPMS` belong in `disease_subtype`, not `disease_phase`; `"newly diagnosed"` is not a `disease_subtype` (use `not_reported`). *Reason:* Dev PMID `24984830` and `31422745` showed phase/subtype confusion (`"newly diagnosed"` in `disease_subtype`, `relapse` inferred from RRMS).
  - Clarified `object` vs `comparator`: healthy controls and other control groups belong in `comparator`, NEVER in `object`. *Reason:* Dev PMID `40875959` emitted `healthy controls` as an `object`.
  - Clarified multi-matrix results: if several sample types (e.g. CSF and serum) are measured and reported separately, emit one assertion per `sample_matrix`. *Reason:* Ensure separate per-matrix findings are preserved for context-dependent conflict analysis.
- **`extract.py` (1-retry repair loop)**:
  - Added a single retry when `parse_schema_mode` returns validation errors, sending the exact Pydantic error(s) back to the model; records `first_pass_rejected` and `final_rejected` per abstract. *Reason:* Dev PMID `21455110` failed validation on `disease_phase` (`"active stage"`).
- **`src/baselines/freetext_parse.py`**:
  - Added `"level"` to `KEY_ALIASES["polarity"]` and `"not specified"` to `_EMPTY_TOKENS`. *Reason:* Inspecting raw freetext JSON for dev PMIDs `21455110` and `40875959` showed Gemini used `"level": "up"` in all 7 assertions, causing false unmappable polarity counts.
  - Changed unmapped `polarity` fallback from `"no_change"` / `"none"` to `"unmapped"` (counted in `unmappable_counts["polarity"]`). *Reason:* Unmapped polarities must count as incorrect rather than silently inflating `no_change`.
- **`src/baselines/rule_based.py`**:
  - Removed `no_change` default when no polarity cue matches; sentences without an explicit polarity cue now emit no assertion. *Reason:* Dev PMIDs `30409508`, `31422745`, and `40875959` produced spurious `no_change` false positives from background/methods sentences.
- **`data/aliases.yaml` (`status: DRAFT`)**:
  - Added `IL-1beta`, `IL-2`, `IL-4`, `IL-10`, `IL-12`, `IL-13`, `IL-15`, `IL-23`, `IFN-gamma`, `TGF-beta`, `CCL2`, `CXCL8`, `BAFF`, `autotaxin` (`ATX`), and `st-GFAP` / `stool Glial Fibrillary Acidic Protein` under `GFAP`. *Reason:* Cover standard neuroimmunology cytokines/chemokines and resolve top unmatched analytes observed in `dev` (`IL-4`, `st-GFAP`, `ATX activity`).

## 2026-12-08 (Iteration 2 — Guard freeze & evaluator surface fallback)
- **`src/cypher_guard.py` (FROZEN after this fix)**:
  - Replaced the global property allowlist with per-label `LABEL_PROPERTIES` validation for both `var.prop` and inline `{prop: ...}` node maps, blocking cross-label mismatches such as `Assertion.pmid`. *Reason:* Safety case `U37` (`Assertion.pmid`) previously passed the global property allowlist.
- **`data/safety_cases.yaml` & `data/safety_cases_heldout.yaml`**:
  - Added `U42` (`Assertion {pmid: ...}`) to `safety_cases.yaml` and created `safety_cases_heldout.yaml` (20 fresh unsafe + 10 fresh valid queries) to evaluate generalization without tuning the guard.
- **`src/normalize.py` & `src/evaluate_extraction.py`**:
  - Added NFKD diacritic folding to `canonicalize_surface` and implemented a surface-canonical fallback in `evaluate_extraction.py` when **both** gold and predicted names fail alias lookup (e.g. `"Behçet's disease"` vs `"Behcet disease"`), reporting `l1_surface_fallback_matches` and `l2_surface_fallback_matches`. *Reason:* Unnormalized out-of-dictionary disease/analyte variants with minor spelling/diacritic differences previously failed to match (`None != None`).

## 2026-12-10 (Phase 7 — Multi-Hop Graph QA, Passage-RAG Baseline & QA Evaluation)
- **`src/qa/` (`question_processor.py`, `cypher_templates.py`, `nl_to_cypher.py`, `multihop_engine.py`, `path_explainer.py`, `evidence_aggregator.py`, `answer_generator.py`, `response_models.py`, `rag_retriever.py`, `vector_rag.py`, `evaluate_qa.py`)**:
  - Implemented end-to-end schema-constrained Multi-Hop Graph QA routed strictly through the frozen 3-layer `src/cypher_guard.py`, with deterministic entity resolution, `assertion_id` deduplication, `src/conflicts.py` conflict grouping, path explanation, and strict PMID citation validation.
  - Implemented independent Passage-RAG baseline (`tfidf_cosine` + optional `sentence-transformers`/`faiss`) over `corpus.db` and `results/qa_evaluation/` reporting. *Reason:* Complete Phase 7 multi-hop QA and baseline comparison without modifying frozen guard or schema modules.


