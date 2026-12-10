# Final Research Readiness Report — NeuroImmunoGraph

**Audit Date:** 2026-12-09  
**Git Commit:** `0185e71` (plus Phase 8–11 artifacts)

---

## 1. Feature Status Matrix

| Feature / Component | Status | Evidence |
|---|---|---|
| PubMed Ingestion (`ingest_pubmed.py`) | `IMPLEMENTED_AND_TESTED` | 1,808 records ingested into `corpus.db` |
| Corpus Eligibility & Split (`sample_split.py`) | `IMPLEMENTED_AND_TESTED` | 1,483 eligible; 5 `dev` / 30 `test` (`seed=42`) |
| Schema & Prompt Extractor (`schema.py`, `extract.py`) | `IMPLEMENTED_BUT_NOT_EVALUATED` | Ran on 5 `dev` abstracts; `gold_assertions.csv` has 0 rows |
| Free-Text & Rule-Based Baselines | `IMPLEMENTED_BUT_NOT_EVALUATED` | Unit-tested & ran on `dev`; awaiting `test` gold |
| Entity Normalization (`normalize.py`, `aliases.yaml`) | `IMPLEMENTED_AND_TESTED` | Unit-tested; `aliases.yaml` still `status: DRAFT` |
| Extraction Evaluator (`evaluate_extraction.py`) | `IMPLEMENTED_AND_TESTED` | Unit-tested on `SYNTHETIC` fixtures; not yet run on `test` |
| Conflict Classifier (`conflicts.py`, `conflicts.cypher`) | `IMPLEMENTED_AND_TESTED` | Unit-tested on `SYNTHETIC`; real corpus not yet evaluated |
| Neo4j Graph Loader (`graph_loader.py`) | `IMPLEMENTED_AND_TESTED` | Verified idempotency & provenance on live Neo4j (`2026-12-08`) |
| 3-Layer Cypher Guard & Safety Eval (`cypher_guard.py`, `safety_eval.py`) | `IMPLEMENTED_AND_TESTED` | 42/42 dev + 20/20 held-out blocked in `full_layered` (`2026-12-08`); 40/42 + 20/20 in `static_only` (`2026-12-09`) |
| Deterministic Results Generator (`make_results.py`) | `IMPLEMENTED_AND_TESTED` | Unit-tested & generated `results/tables/`, `results/figures/`, `results/paper_evidence/` |
| Phase 7 Multi-Hop Graph QA (`src/qa/*`) | `IMPLEMENTED_AND_TESTED` | 12 unit/integration tests; 1/2/3-hop, shared-entity, conflict, context-qualified, citation validator |
| Phase 7 Passage-RAG Baseline (`src/qa/vector_rag.py`) | `IMPLEMENTED_AND_TESTED` | Executed on `corpus.db` (`tfidf_cosine` backend; `sentence-transformers`/`faiss-cpu` not installed) |

---

## 2. Ten Audit Questions Answered

1. **What is actually implemented?** All P0 and P1 modules (`ingest_pubmed.py`, `sample_split.py`, `schema.py`, `extract.py`, `normalize.py`, `evaluate_extraction.py`, `freetext_parse.py`, `rule_based.py`, `conflicts.py`, `score_conflict_review.py`, `graph_loader.py`, `queries/conflicts.cypher`, `cypher_guard.py`, `safety_eval.py`, `ledger.py`, `make_results.py`).
2. **What is verified by source code?** Controlled vocabulary rules, 1-retry repair loop, per-label Cypher property allowlist, 4-step conflict precedence, deterministic SHA-256 `assertion_id`, and strict test-split guards.
3. **What is verified by automated tests?** 29/29 tests in `tests/` (unit + `SYNTHETIC` fixtures; 2 Neo4j integration tests passed on `2026-12-08` when Neo4j was running and skipped on `2026-12-09` when Neo4j was offline), plus new `tests/test_make_results.py` (2 tests).
4. **What has been measured experimentally?**
   - PubMed corpus counts (1,808 ingested, 1,483 eligible, 5 `dev`, 30 `test`).
   - `dev` descriptive extraction statistics (5 abstracts).
   - Cypher guard safety benchmarks: `full_layered` (`2026-12-08`: 42/42 dev, 20/20 held-out blocked; 0% false rejection) and `static_only` (`2026-12-09`: 40/42 dev, 20/20 held-out blocked; 0% false rejection).
5. **What has not been evaluated?** Gold-standard extraction P/R/F1 (`RQ3`), gold qualifier coverage/over-claiming (`RQ1`), real-corpus conflict prevalence & ablation (`RQ2`), and QA comparison (`RQ5`, P2).
6. **What can safely be claimed in the paper?**
   - System architecture and deterministic conflict-classification formalism.
   - Corpus ingestion and eligibility statistics (1,808 ingested, 1,483 eligible).
   - 3-layer Cypher guard empirical block rates (100% on 42 dev + 20 held-out unsafe queries with 0% false rejection vs 64.3%/30.0% for keyword-only baseline) — scoped to this finite 92-query benchmark.
   - Software verification results (unit tests and Python/Cypher agreement on synthetic fixtures).
7. **What claims must be removed?**
   - Any extraction F1, precision, recall, or over-claiming numbers until `gold_assertions.csv` is annotated.
   - Any claim that `data/aliases.yaml` is human-frozen (currently `status: DRAFT`).
   - Any claim of real-world biological conflict prevalence, clinical validity, causal inference, or universal security guarantees.
8. **Are all result tables reproducible?** Yes—`src/make_results.py` deterministically builds `results/tables/` and `results/figures/` solely from verified files in `results/`.
9. **Can another developer reproduce the core workflow?** Yes, via `README.md`, `requirements.txt`, `config.yaml`, `docker-compose.yml`, and `results/experiment_manifest.json`.
10. **What are the remaining blockers?**
    - **Blocker 1 (Human):** Annotate the 30 `test` abstracts in `gold_assertions.csv` and freeze `data/aliases.yaml`.
    - **Blocker 2 (Execution):** Start Docker Desktop (`docker compose up -d`) to re-run Neo4j integration tests and load real extractions.
    - **Blocker 3 (Evaluation):** Run `--split test --allow-test` extraction, `evaluate_extraction.py`, `conflicts.py`, and `make_results.py`.

---

## 3. Final Commands to Reproduce Paper Results (Once Annotation Is Complete)
```powershell
docker compose up -d
.\.venv\Scripts\python.exe -m pytest tests -v
.\.venv\Scripts\python.exe extract.py --split test --allow-test --mode schema --provider gemini --model gemini-2.5-flash --out runs\extractions_test_schema_gemini.jsonl
.\.venv\Scripts\python.exe extract.py --split test --allow-test --mode freetext --provider gemini --model gemini-2.5-flash --out runs\extractions_test_freetext_gemini.jsonl
.\.venv\Scripts\python.exe -m src.baselines.freetext_parse --in runs\extractions_test_freetext_gemini.jsonl --out runs\extractions_test_freetext_gemini_parsed.jsonl
.\.venv\Scripts\python.exe -m src.baselines.rule_based --db corpus.db --split test --allow-test --out runs\extractions_test_rule_based_local.jsonl
.\.venv\Scripts\python.exe -m src.evaluate_extraction --gold gold_assertions.csv --pred runs\extractions_test_schema_gemini.jsonl --system schema_gemini --split test
.\.venv\Scripts\python.exe -m src.evaluate_extraction --gold gold_assertions.csv --pred runs\extractions_test_freetext_gemini_parsed.jsonl --system freetext_gemini --split test
.\.venv\Scripts\python.exe -m src.evaluate_extraction --gold gold_assertions.csv --pred runs\extractions_test_rule_based_local.jsonl --system rule_based --split test
.\.venv\Scripts\python.exe -m src.conflicts --gold gold_assertions.csv --db corpus.db --split test
.\.venv\Scripts\python.exe -m src.safety_eval --cases data\safety_cases.yaml
.\.venv\Scripts\python.exe -m src.safety_eval --cases data\safety_cases_heldout.yaml
.\.venv\Scripts\python.exe -m src.make_results --results-dir results
```
