"""Module B: Multi-Hop Graph Question Answering Engine (Section 5).

End-to-end orchestrator:
  Question -> QuestionProcessor -> NL2Cypher (3-layer guard) -> Neo4j
  -> EvidenceAggregator -> PathExplainer -> CitedAnswerGenerator
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Optional

from neo4j import GraphDatabase

from src.ledger import load_config
from src.normalize import AliasIndex, load_aliases
from src.qa.answer_generator import generate_cited_answer
from src.qa.evidence_aggregator import aggregate_evidence
from src.qa.nl_to_cypher import run_guarded_plan
from src.qa.path_explainer import explain_paths
from src.qa.question_processor import process_question
from src.qa.response_models import CitedAnswer, CypherExecutionRecord, QuestionPlan


def _load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def answer_question(
    question: str,
    driver: Any,
    aliases_path: str | Path = "data/aliases.yaml",
    index: Optional[AliasIndex] = None,
    database: str = "neo4j",
    timeout_s: float = 5.0,
) -> tuple[QuestionPlan, CypherExecutionRecord, CitedAnswer]:
    """Run the full multi-hop QA pipeline for a single natural-language question."""
    plan = process_question(question, aliases_path=aliases_path, index=index)
    exec_rec, rows = run_guarded_plan(plan, driver=driver, database=database, timeout_s=timeout_s)
    agg = aggregate_evidence(plan, rows)
    paths = explain_paths(plan, rows)
    cited = generate_cited_answer(plan, agg, paths)
    return plan, exec_rec, cited


def main() -> None:
    _load_dotenv()
    ap = argparse.ArgumentParser(description="Run NeuroImmunoGraph Multi-Hop Graph QA.")
    ap.add_argument("--question", required=True, help="Natural language question")
    ap.add_argument("--aliases", default="data/aliases.yaml")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else {}
    neo4j_cfg = cfg.get("neo4j", {})
    pw = os.environ.get("NEO4J_PASSWORD")
    if not pw:
        raise SystemExit("NEO4J_PASSWORD environment variable is not set.")

    idx = load_aliases(args.aliases)
    drv = GraphDatabase.driver(
        neo4j_cfg.get("uri", "bolt://localhost:7687"),
        auth=(neo4j_cfg.get("user", "neo4j"), pw),
    )
    try:
        plan, exec_rec, cited = answer_question(
            args.question,
            driver=drv,
            aliases_path=args.aliases,
            index=idx,
            database=neo4j_cfg.get("database", "neo4j"),
        )
    finally:
        drv.close()

    print(
        json.dumps(
            {
                "plan": plan.model_dump(),
                "execution": exec_rec.model_dump(),
                "answer": cited.model_dump(),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
