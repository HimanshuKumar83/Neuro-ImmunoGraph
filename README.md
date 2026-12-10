# NeuroImmunoGraph: A Context-Qualified, Conflict-Preserving Knowledge Graph for Neuroimmunology Literature

## 1. Project Overview
**NeuroImmunoGraph** is a pilot literature-extraction and knowledge-graph framework for neuroimmunology (multiple sclerosis, NMOSD, and related biomarkers/cytokines). Instead of merging or overwriting contradictory claims across papers, it extracts assertions with four explicit context qualifiers (`sample_matrix`, `assay_platform`, `disease_phase`, `disease_subtype`), stores one provenance-linked assertion per study in Neo4j, and classifies cross-study disagreements deterministically.

> **Disclaimer:** This repository is a literature-extraction pilot with measured, caveated results. Extracted assertions represent reported associations in abstracts, not causal mechanisms or clinical guidance.

---

## 2. Research Problem
Published biomarker findings in neuroimmunology frequently appear contradictory across studies. Naive knowledge graphs collapse triples without experimental context, making it impossible to distinguish genuine biological contradiction from methodological variation (e.g., CSF vs. serum, ELISA vs. SIMOA, relapse vs. remission) or missing reporting.

---

## 3. System Architecture
```
PubMed E-utilities (ingest_pubmed.py)
  └─> SQLite corpus.db (sample_split.py -> dev=5, test=30)
        ├─> Schema LLM Extractor (extract.py --mode schema + 1-retry repair)
        ├─> Free-Text LLM Baseline (extract.py --mode freetext -> freetext_parse.py)
        └─> Rule-Based Baseline (rule_based.py)
              └─> Normalization (normalize.py + data/aliases.yaml)
                    ├─> Extraction Evaluator (evaluate_extraction.py)
                    ├─> Conflict Classifier (conflicts.py / queries/conflicts.cypher)
                    └─> Neo4j 5 Community Loader (graph_loader.py)
                          └─> 3-Layer Read-Only Guard (cypher_guard.py + safety_eval.py)
                                └─> Deterministic Results Builder (make_results.py)
```

---

## 4. Implemented Capabilities & Current Status

- **Implemented and tested:**
  - PubMed ingestion (`ingest_pubmed.py`) and seeded `dev`/`test` splitting (`sample_split.py`).
  - Controlled Pydantic schema (`schema.py`), schema-guided extraction with 1-retry repair (`extract.py`), free-text parser (`src/baselines/freetext_parse.py`), and rule-based baseline (`src/baselines/rule_based.py`).
  - Exact entity normalization with Greek-letter & diacritic folding (`src/normalize.py`) and extraction evaluator with 1-to-1 L1/L2/L3 matching, surface fallback, context over-claiming, and abstract-level bootstrap CIs (`src/evaluate_extraction.py`).
  - Pure-Python and Cypher cross-study conflict classification + qualifier-blind ablation (`src/conflicts.py`, `queries/conflicts.cypher`, `src/score_conflict_review.py`).
  - Idempotent Neo4j 5 Community graph loader (`src/graph_loader.py`, `docker-compose.yml`).
  - Frozen 3-layer read-only Cypher guard & safety benchmark (`src/cypher_guard.py`, `src/safety_eval.py`).
  - Deterministic results, tables, and 300-DPI figure generator (`src/make_results.py`, `src/ledger.py`).
- **Implemented but not fully evaluated:**
  - Gold-standard extraction accuracy (`gold_assertions.csv` currently has 0 annotated rows; `data/aliases.yaml` is `status: DRAFT`).
  - Real-corpus conflict prevalence (`RQ2`) and human conflict review (`conflict_review.csv`).
- **Planned or not implemented (Optional / Future):**
  - FastAPI web service and interactive frontend dashboard (CLI + Python APIs are provided).

### Phase 7 Multi-Hop QA & RAG Commands
```powershell
# 1. Run Multi-Hop Graph QA (requires Neo4j running via `docker compose up -d`)
.\.venv\Scripts\python.exe -m src.qa.multihop_engine --question "Which biomarkers are shared between multiple sclerosis and NMOSD?"

# 2. Run Plain Passage-RAG Baseline over corpus.db (independent of Neo4j)
.\.venv\Scripts\python.exe -m src.qa.vector_rag --question "Which biomarkers are associated with multiple sclerosis?" --db corpus.db --top-k 5

# 3. Run QA Evaluation Suite (generates results/qa_evaluation/)
.\.venv\Scripts\python.exe -m src.qa.evaluate_qa --db corpus.db --out-dir results/qa_evaluation
```

---

## 5. Technology Stack
- Python 3.11.9 (`.venv`)
- Libraries (`requirements.txt`): `requests`, `pydantic`, `pyyaml`, `pandas`, `numpy`, `scipy`, `matplotlib`, `neo4j`, `pytest`, `psutil`
- Graph database: Neo4j 5 Community (`docker-compose.yml`, no APOC/GDS plugins)
- LLM APIs: Gemini / Groq REST APIs (explicit `--model` ID recorded per run)

---

## 6. Repository Structure
```
.
├── config.yaml                  # Seed (42), bootstrap_n (1000), paths, Neo4j URI, model IDs
├── requirements.txt             # Pinned P0/P1 dependencies
├── docker-compose.yml           # Single Neo4j 5 Community container (named volume)
├── ingest_pubmed.py             # PubMed ESearch/EFetch -> corpus.db
├── sample_split.py              # One-time seeded dev(5)/test(30) split
├── schema.py                    # Pydantic Assertion & Extraction schema
├── extract.py                   # Schema/freetext LLM extractor + repair loop + test guard
├── annotation_guidelines.md     # Human annotation rules
├── CHANGES.md                   # Prompt, parser, alias, and guard change log
├── data/
│   ├── aliases.yaml             # Canonical entity dictionary (status: DRAFT)
│   ├── safety_cases.yaml        # Development Cypher safety suite (42 unsafe, 20 valid)
│   └── safety_cases_heldout.yaml# Held-out Cypher safety suite (20 unsafe, 10 valid)
├── queries/
│   └── conflicts.cypher         # Cypher conflict classification query
├── src/
│   ├── ledger.py                # Evidence ledger & environment capture
│   ├── normalize.py             # Entity surface canonicalization & alias lookup
│   ├── evaluate_extraction.py   # L1/L2/L3 evaluation & bootstrap CIs
│   ├── baselines/
│   │   ├── freetext_parse.py    # Free-text JSON mapper
│   │   └── rule_based.py        # Dictionary + regex baseline
│   ├── conflicts.py             # Pure-Python conflict classifier
│   ├── score_conflict_review.py # Manual conflict review scorer
│   ├── graph_loader.py          # Idempotent Neo4j loader
│   ├── cypher_guard.py          # Frozen 3-layer read-only Cypher guard
│   ├── safety_eval.py           # Guard benchmark runner
│   └── make_results.py          # Deterministic tables/figures/evidence packager
└── tests/                       # Pytest suite + SYNTHETIC fixtures in tests/fixtures/
```

---

## 7. Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create `.env` (gitignored; never commit secrets):
```env
NCBI_API_KEY=your_ncbi_key
GEMINI_API_KEY=your_gemini_key
NEO4J_PASSWORD=your_neo4j_password
```

---

## 8. Configuration
Edit `config.yaml` to set `seed` (default `42`), `bootstrap_n` (`1000`), `neo4j.uri` (`bolt://localhost:7687`), and model IDs. Capture environment metadata:
```powershell
.\.venv\Scripts\python.exe -m src.ledger --capture-env
```

---

## 9. PubMed Ingestion & Splitting
```powershell
.\.venv\Scripts\python.exe ingest_pubmed.py --email YOUR_EMAIL --max-records 3000 --db corpus.db
.\.venv\Scripts\python.exe sample_split.py --db corpus.db --seed 42
```

---

## 10. Extraction Commands
**Dev split (5 abstracts):**
```powershell
.\.venv\Scripts\python.exe extract.py --split dev --mode schema --provider gemini --model gemini-2.5-flash --out runs\extractions_dev_schema_gemini.jsonl
.\.venv\Scripts\python.exe extract.py --split dev --mode freetext --provider gemini --model gemini-2.5-flash --out runs\extractions_dev_freetext_gemini.jsonl
.\.venv\Scripts\python.exe -m src.baselines.freetext_parse --in runs\extractions_dev_freetext_gemini.jsonl --out runs\extractions_dev_freetext_gemini_parsed.jsonl
.\.venv\Scripts\python.exe -m src.baselines.rule_based --db corpus.db --split dev --out runs\extractions_dev_rule_based_local.jsonl
```

**Held-out test split (30 abstracts — run ONLY after `gold_assertions.csv` is complete and `data/aliases.yaml` is frozen):**
```powershell
.\.venv\Scripts\python.exe extract.py --split test --allow-test --mode schema --provider gemini --model gemini-2.5-flash --out runs\extractions_test_schema_gemini.jsonl
.\.venv\Scripts\python.exe extract.py --split test --allow-test --mode freetext --provider gemini --model gemini-2.5-flash --out runs\extractions_test_freetext_gemini.jsonl
.\.venv\Scripts\python.exe -m src.baselines.freetext_parse --in runs\extractions_test_freetext_gemini.jsonl --out runs\extractions_test_freetext_gemini_parsed.jsonl
.\.venv\Scripts\python.exe -m src.baselines.rule_based --db corpus.db --split test --allow-test --out runs\extractions_test_rule_based_local.jsonl
```

---

## 11. Normalization & Evaluation Commands
```powershell
.\.venv\Scripts\python.exe -m src.evaluate_extraction --gold gold_assertions.csv --pred runs\extractions_test_schema_gemini.jsonl --system schema_gemini --split test
.\.venv\Scripts\python.exe -m src.evaluate_extraction --gold gold_assertions.csv --pred runs\extractions_test_freetext_gemini_parsed.jsonl --system freetext_gemini --split test --compare runs\extractions_test_schema_gemini.jsonl
.\.venv\Scripts\python.exe -m src.evaluate_extraction --gold gold_assertions.csv --pred runs\extractions_test_rule_based_local.jsonl --system rule_based --split test
```

---

## 12. Conflict Classification Commands
```powershell
.\.venv\Scripts\python.exe -m src.conflicts --gold gold_assertions.csv --db corpus.db --split test
# After filling human_label in results\conflict_review.csv:
.\.venv\Scripts\python.exe -m src.score_conflict_review --in results\conflict_review.csv
```

---

## 13. Neo4j Setup & Graph Loading
```powershell
docker compose up -d
# Wait ~15-20s for Bolt readiness, then load validated extractions:
.\.venv\Scripts\python.exe -m src.graph_loader --input runs\extractions_test_schema_gemini.jsonl --db corpus.db
```

---

## 14. Cypher Safety Benchmark Commands
```powershell
.\.venv\Scripts\python.exe -m src.safety_eval --cases data\safety_cases.yaml
.\.venv\Scripts\python.exe -m src.safety_eval --cases data\safety_cases_heldout.yaml
```
*(Add `--static-only` when Neo4j is offline.)*

---

## 15. Test & Results Generation Commands
```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
.\.venv\Scripts\python.exe -m src.make_results --results-dir results
```

---

## 16. Reproducibility Information
- Fixed random seed: `42` (`config.yaml`)
- Bootstrap resamples: `1000` (abstract-level resampling)
- Exact artifact checksums and environment versions are recorded in `results/experiment_manifest.json` and `results/environment.json`.

---

## 17. Current Limitations & Future Work
- **Incomplete gold annotations:** `gold_assertions.csv` currently has 0 rows; extraction P/R/F1 and real-corpus conflict prevalence remain unmeasured until human annotation is completed.
- **Abstracts only:** Context qualifiers omitted from abstracts (e.g., assay platform or disease phase in full-text Methods) are recorded as `not_reported`.
- **Single-annotator pilot:** No inter-annotator agreement has been measured.
- **Future work (P2):** Complete human annotation, run `test` and full-corpus evaluations, and implement `vector_rag.py` + `nl2cypher.py` for contradiction-aware QA benchmarking.
