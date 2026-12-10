"""Module H: QA Evaluation Framework (Section 11).

Runs Graph QA (when Neo4j is reachable) and Plain RAG baseline on a question set,
computes automatic provenance/execution/latency metrics without fabricating human
scores, and writes ``results/qa_evaluation/`` outputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Optional

from neo4j import GraphDatabase

from src.ledger import load_config
from src.normalize import load_aliases
from src.qa.multihop_engine import _load_dotenv, answer_question
from src.qa.rag_retriever import PassageRetriever, load_passages_from_db
from src.qa.vector_rag import answer_with_rag

DEFAULT_PILOT_QUESTIONS = [
    {
        "qid": "Q01",
        "category": "one_hop",
        "question": "Which biomarkers are associated with multiple sclerosis?",
        "expected_entities": "MS",
        "expected_path": "MS <- Assertion -> Biomarker/Cytokine",
        "expected_pmids": "",
    },
    {
        "qid": "Q02",
        "category": "two_hop_shared",
        "question": "Which biomarkers are shared between multiple sclerosis and NMOSD?",
        "expected_entities": "MS|NMOSD",
        "expected_path": "MS <- Assertion -> SharedEntity <- Assertion -> NMOSD",
        "expected_pmids": "",
    },
    {
        "qid": "Q03",
        "category": "context_qualified",
        "question": "Does the relationship between autotaxin and multiple sclerosis differ between serum and CSF studies?",
        "expected_entities": "autotaxin|MS",
        "expected_path": "autotaxin -> MS (grouped by sample_matrix)",
        "expected_pmids": "",
    },
    {
        "qid": "Q04",
        "category": "contradictory",
        "question": "Are there studies reporting conflicting findings about IL-6 in multiple sclerosis?",
        "expected_entities": "IL-6|MS",
        "expected_path": "IL-6 -> MS (conflict classification)",
        "expected_pmids": "",
    },
    {
        "qid": "Q05",
        "category": "two_hop_cytokine",
        "question": "Which cytokines are connected to biomarkers associated with multiple sclerosis?",
        "expected_entities": "MS",
        "expected_path": "MS -> Biomarker -> Disease -> Cytokine",
        "expected_pmids": "",
    },
    {
        "qid": "Q06",
        "category": "three_hop",
        "question": "Find three-hop paths starting from multiple sclerosis.",
        "expected_entities": "MS",
        "expected_path": "MS -> Analyte1 -> Disease2 -> Analyte2",
        "expected_pmids": "",
    },
]


def evaluate_qa_suite(
    questions: list[dict[str, str]],
    driver: Optional[Any],
    retriever: PassageRetriever,
    aliases_path: str | Path = "data/aliases.yaml",
    out_dir: str | Path = "results/qa_evaluation",
    top_k: int = 5,
) -> dict[str, Any]:
    """Run Graph QA + RAG baseline on ``questions`` and save manual-review & metric files."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    idx = load_aliases(aliases_path)

    comparison_rows: list[dict[str, Any]] = []
    exec_log_rows: list[dict[str, Any]] = []

    graph_ok = 0
    graph_cite_valid = 0
    rag_cite_valid = 0
    graph_latencies: list[float] = []
    rag_latencies: list[float] = []

    for q in questions:
        qid = q["qid"]
        qtext = q["question"]

        plan, exec_rec, cited = answer_question(qtext, driver=driver, aliases_path=aliases_path, index=idx)
        rag_res = answer_with_rag(qtext, retriever, top_k=top_k)

        if exec_rec.execution_status == "ok":
            graph_ok += 1
        if cited.citation_valid:
            graph_cite_valid += 1
        if rag_res["citation_valid"]:
            rag_cite_valid += 1

        graph_latencies.append(exec_rec.execution_ms)
        rag_latencies.append(rag_res["total_ms"])

        comparison_rows.append(
            {
                "qid": qid,
                "category": q.get("category", ""),
                "question": qtext,
                "expected_entities": q.get("expected_entities", ""),
                "expected_path": q.get("expected_path", ""),
                "expected_pmids": q.get("expected_pmids", ""),
                "graph_intent": plan.intent,
                "graph_exec_status": exec_rec.execution_status,
                "graph_qa_pmids": "|".join(cited.cited_pmids),
                "graph_qa_answer": cited.direct_answer,
                "vector_rag_pmids": "|".join(rag_res["cited_pmids"]),
                "vector_rag_answer": rag_res["answer"][:300].replace("\n", " "),
                "graph_latency_ms": exec_rec.execution_ms,
                "rag_latency_ms": rag_res["total_ms"],
                "answer_correct": "",
                "answer_completeness": "",
                "citation_correctness": "",
                "unsupported_claims": "",
            }
        )
        exec_log_rows.append(
            {
                "qid": qid,
                "intent": plan.intent,
                "template_name": exec_rec.template_name,
                "cypher": exec_rec.cypher.replace("\n", " "),
                "params": json.dumps(exec_rec.params),
                "guard_allowed": exec_rec.guard_verdict.get("allowed"),
                "guard_layer": exec_rec.guard_verdict.get("layer"),
                "execution_status": exec_rec.execution_status,
                "returned_count": exec_rec.returned_count,
                "execution_ms": exec_rec.execution_ms,
            }
        )

    n = len(questions)
    summary = {
        "n_questions": n,
        "neo4j_connected": driver is not None,
        "rag_backend": retriever.backend,
        "graph_exec_success_rate": round(graph_ok / n, 6) if n and driver is not None else None,
        "graph_citation_valid_rate": round(graph_cite_valid / n, 6) if n else 0.0,
        "rag_citation_valid_rate": round(rag_cite_valid / n, 6) if n else 0.0,
        "graph_mean_latency_ms": round(sum(graph_latencies) / n, 3) if n else 0.0,
        "rag_mean_latency_ms": round(sum(rag_latencies) / n, 3) if n else 0.0,
        "human_accuracy_scored": False,
    }

    with open(odir / "qa_questions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["qid", "category", "question", "expected_entities", "expected_path", "expected_pmids"])
        w.writeheader()
        for q in questions:
            w.writerow({k: q.get(k, "") for k in ["qid", "category", "question", "expected_entities", "expected_path", "expected_pmids"]})

    with open(odir / "qa_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
        w.writeheader()
        w.writerows(comparison_rows)

    with open(odir / "qa_execution_log.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(exec_log_rows[0].keys()))
        w.writeheader()
        w.writerows(exec_log_rows)

    (odir / "qa_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = (
        f"# QA Evaluation Summary\n\n"
        f"- **Questions:** {n}\n"
        f"- **Neo4j Connected:** {summary['neo4j_connected']}\n"
        f"- **RAG Backend:** `{summary['rag_backend']}`\n"
        f"- **Graph Execution Success Rate:** {summary['graph_exec_success_rate']}\n"
        f"- **Graph Citation-in-Retrieved Rate:** {summary['graph_citation_valid_rate']}\n"
        f"- **RAG Citation-in-Retrieved Rate:** {summary['rag_citation_valid_rate']}\n"
        f"- **Human Accuracy Scored:** {summary['human_accuracy_scored']} "
        f"(empty review columns in `qa_comparison.csv` await manual scoring)\n"
    )
    (odir / "qa_results.md").write_text(md, encoding="utf-8")
    (odir / "qa_limitations.md").write_text(
        "# QA Evaluation Limitations\n\n"
        "- Human answer correctness/completeness columns in `qa_comparison.csv` are unpopulated.\n"
        "- `sentence-transformers` and `faiss-cpu` are not installed; RAG uses deterministic TF-IDF cosine unless dense libraries are installed.\n"
        "- When Neo4j is offline, Graph QA records `execution_status='no_driver'` rather than fabricating graph results.\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    _load_dotenv()
    ap = argparse.ArgumentParser(description="Run Phase 7 QA evaluation suite.")
    ap.add_argument("--db", default="corpus.db")
    ap.add_argument("--out-dir", default="results/qa_evaluation")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else {}
    top_k = int(cfg.get("top_k", 5))
    passages = load_passages_from_db(args.db)
    retriever = PassageRetriever(passages, prefer_dense=False)

    driver = None
    pw = os.environ.get("NEO4J_PASSWORD")
    if pw:
        try:
            neo4j_cfg = cfg.get("neo4j", {})
            drv = GraphDatabase.driver(
                neo4j_cfg.get("uri", "bolt://localhost:7687"),
                auth=(neo4j_cfg.get("user", "neo4j"), pw),
            )
            drv.verify_connectivity()
            driver = drv
        except Exception:
            driver = None

    try:
        summary = evaluate_qa_suite(
            DEFAULT_PILOT_QUESTIONS, driver=driver, retriever=retriever, out_dir=args.out_dir, top_k=top_k
        )
    finally:
        if driver is not None:
            driver.close()

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
